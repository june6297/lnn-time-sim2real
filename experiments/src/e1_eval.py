"""E1 (docs/10_E1설계_사전고정.md §3-§4): replay of SF-MLP and per-decision outputs.

  1. Evaluation-path check: the existing 'sf' checkpoints, seeds 100-102, through this script's path
     (stress_eval.build_plan / run_checkpoint / summarise with the E1 model constructor) must reproduce the existing
     artifacts/eval/sf_seed<s>.pkl in every row (g_eval.compare_with_pickle, |diff| <= 1e-9).
  2. For sf_mlp seeds 100-129: the full stress_eval plan -> artifacts/eval/sf_mlp_seed<s>.pkl (same format as every
     other evaluation pickle); the clean decisions of that pass -> 'I'.
  3. Frame probabilities p_left (every frame once, fp16 features, autocast, as window_avg_eval.frame_probs) ->
     'W10' = mean over the last min(10, L) received frames of each clean window (WM-SF-MLP, the WM-SF rule) and
     'last' = the frame probability of the window's last frame (check against 'I').
  Arrays are aligned to the G-round decision index artifacts/g/index_<domain>.csv (verified, never rewritten).

Outputs (under $J_OUT for smoke tests; SF-MLP checkpoints are read from the same root):
         artifacts/e1/decisions/sf_mlp_seed<s>.npz ('<domain>_I', '<domain>_W10', '<domain>_last'),
         artifacts/e1/checks/*.json. Existing pickles, checkpoints and G outputs are read only.
Usage: python e1_eval.py <device> [comma-separated seeds]
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import torch

import jcommon as jc
import stress_eval
from data import load_manifest
from g_eval import compare_with_pickle, rows_of
from models_e1 import build_model_e1

stress_eval.build_model = build_model_e1
E1 = jc.OUT / 'e1'                 # outputs follow J_OUT (smoke tests)
GIDX = jc.ART / 'g'                # read-only inputs below are never redirected
CKPT = jc.ART / 'checkpoints'
EVAL = jc.ART / 'eval'
CHECK_SEEDS = (100, 101, 102)


@torch.inference_mode()
def frame_probs(path, feats, dev):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    st = ck['delta_t_stats']
    net = build_model_e1(ck['model_name'], input_size=int(ck['input_size']), model_config=ck['model_config'],
                         delta_t_mean=float(st['mean']), delta_t_std=float(st['std'])).to(dev)
    net.load_state_dict(ck['model_state'])
    net.eval()
    x = feats.to(dev).unsqueeze(1)
    n = x.shape[0]
    with torch.autocast('cuda'):
        lg = net(x, torch.zeros(n, 1, device=dev), torch.ones(n, dtype=torch.long, device=dev))
    return torch.softmax(lg.float(), 1)[:, 0].cpu()


def check_index(plan, seqs, rows):
    lengths = plan[3]
    recs = []
    for m in plan[5]:
        if m['cond'] != 'clean':
            continue
        s = seqs[m['si']]
        for a in range(m['stop'] - m['start']):
            recs.append(dict(domain=s['domain'], seq=s['key'], scene=s['scene'], label=int(s['label']), j=a,
                             L=int(lengths[m['start'] + a])))
    idx = pd.DataFrame(recs)
    assert len(idx) == len(rows)
    for d in ('sim', 'real'):
        part = idx[idx.domain == d].reset_index(drop=True)
        assert pd.read_csv(GIDX / f'index_{d}.csv').equals(part), f'index mismatch ({d})'


def main():
    dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else 'cuda:0')
    seeds = [int(s) for s in sys.argv[2].split(',')] if len(sys.argv) > 2 else jc.X_SEEDS
    for sub in ('decisions', 'checks'):
        (E1 / sub).mkdir(parents=True, exist_ok=True)
    seqs = stress_eval.load_sim_test() + stress_eval.load_real()
    nominal = float(load_manifest(jc.SPLIT)['train_delta_t_seconds']['mean'])
    plan = stress_eval.build_plan(seqs, nominal)
    feats, idx, _, lengths = plan[:4]
    rows, dom = rows_of(plan, seqs, 'clean')
    check_index(plan, seqs, rows)
    ic, lc = idx[rows], lengths[rows]
    pos = torch.arange(idx.shape[1]).unsqueeze(0)
    vc = (pos < lc.unsqueeze(1)).float()
    last = ic[torch.arange(len(ic)), lc - 1]

    # 1. evaluation-path check on the existing linear SF
    for s in CHECK_SEEDS:
        out = E1 / 'checks' / f'path_sf_seed{s}.json'
        if out.exists():
            continue
        p, _ = stress_eval.run_checkpoint(str(CKPT / jc.variant_dirname('sf', s) / 'best.pt'), plan, dev)
        df = stress_eval.summarise(seqs, plan, p)
        chk = compare_with_pickle(df, pd.read_pickle(EVAL / f'sf_seed{s}.pkl'))
        chk.update(seed=s)
        json.dump(chk, open(out, 'w'), indent=1)
        print('path check sf', s, chk['rows_identical'], '/', chk['rows'], file=sys.stderr, flush=True)

    # 2-3. SF-MLP
    for s in seeds:
        ck = jc.CKPT_DIR / jc.variant_dirname('sf_mlp', s) / 'best.pt'
        out_pkl = jc.EVAL_DIR / f'sf_mlp_seed{s}.pkl'
        out_npz = E1 / 'decisions' / f'sf_mlp_seed{s}.npz'
        if out_pkl.exists() and out_npz.exists():
            continue
        if not ck.exists():
            print('missing', ck, file=sys.stderr, flush=True)
            continue
        p, meta = stress_eval.run_checkpoint(str(ck), plan, dev)
        df = stress_eval.summarise(seqs, plan, p)
        df.insert(0, 'seed', s)
        df.insert(0, 'variant', 'sf_mlp')
        pf = frame_probs(ck, feats, dev)
        p_i = p[rows]
        p_w10 = ((pf[ic] * vc).sum(1) / vc.sum(1)).numpy().astype(np.float32)
        p_last = pf[last].numpy().astype(np.float32)
        arr = {}
        for d in ('sim', 'real'):
            sel = dom == d
            arr[f'{d}_I'] = p_i[sel].astype(np.float32)
            arr[f'{d}_W10'] = p_w10[sel]
            arr[f'{d}_last'] = p_last[sel]
        np.savez(out_npz, **arr)
        df.to_pickle(out_pkl)
        info = dict(seed=s, params=int(meta['parameter_counts']['total']), best_epoch=int(meta['epoch']),
                    val_macro=float(meta['val_metrics']['episode_macro_accuracy']))
        json.dump(info, open(E1 / 'checks' / f'sf_mlp_seed{s}.json', 'w'), indent=1)
        print('done sf_mlp', s, file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
