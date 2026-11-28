"""F2 (03_추가실험설계_사전고정.md §9): window-averaged single-frame model `sf_win10`.

For every single-frame checkpoint (variant 'sf', seeds 100-129) p(left) is computed once per frame; the decision of
a window is the mean p(left) over the received frames of that window (the last 10 received frames). Windows, masks
and repetition seeds are exactly those of stress_eval.build_plan, so the output pickles (artifacts/eval/
sf_win10_seed<s>.pkl) have the same format and enter the same analysis. No training.

Check: reading the window's last frame only must reproduce the decisions of the existing sf evaluation (stress_eval
pickle accuracies); the agreement is printed and stored in the pickle attrs.

Usage: python window_avg_eval.py <device>
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import torch

import jcommon as jc
from data import load_manifest
from models_j import build_model_j as build_model
from stress_eval import build_plan, load_real, load_sim_test, summarise


@torch.inference_mode()
def frame_probs(path, feats, dev):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    st = ck['delta_t_stats']
    net = build_model(ck['model_name'], input_size=int(ck['input_size']), model_config=ck['model_config'],
                      delta_t_mean=float(st['mean']), delta_t_std=float(st['std'])).to(dev)
    net.load_state_dict(ck['model_state'])
    net.eval()
    assert ck['model_name'] == 'single_frame'
    x = feats.to(dev).unsqueeze(1)
    n = x.shape[0]
    with torch.autocast('cuda'):
        lg = net(x, torch.zeros(n, 1, device=dev), torch.ones(n, dtype=torch.long, device=dev))
    return torch.softmax(lg.float(), 1)[:, 0].cpu()


def main():
    dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else 'cuda:0')
    seqs = load_sim_test() + load_real()
    nominal = float(load_manifest(jc.SPLIT)['train_delta_t_seconds']['mean'])
    plan = build_plan(seqs, nominal)
    feats, idx, _, lengths, _, _ = plan
    pos = torch.arange(idx.shape[1]).unsqueeze(0)
    valid = (pos < lengths.unsqueeze(1)).float()
    last = idx[torch.arange(len(idx)), lengths - 1]
    keys = ['domain', 'seq', 'scene', 'cond', 'level']
    for seed in jc.X_SEEDS:
        out = jc.EVAL_DIR / f'sf_win10_seed{seed}.pkl'
        ck = jc.CKPT_DIR / jc.variant_dirname('sf', seed) / 'best.pt'
        ref_f = jc.EVAL_DIR / f'sf_seed{seed}.pkl'
        if out.exists() or not ck.exists() or not ref_f.exists():
            continue
        pf = frame_probs(ck, feats, dev)
        p_win = ((pf[idx] * valid).sum(1) / valid.sum(1)).numpy()
        p_last = pf[last].numpy()
        # check against the existing sf evaluation: same per-(sequence, condition) accuracy from the last frame
        chk = summarise(seqs, plan, p_last).set_index(keys).acc
        ref = pd.read_pickle(ref_f).set_index(keys).acc
        chk, ref = chk.align(ref, join='inner')
        agree = float(np.mean(np.isclose(chk.values, ref.values, atol=1e-9)))
        maxdiff = float(np.max(np.abs(chk.values - ref.values)))
        df = summarise(seqs, plan, p_win)
        df.insert(0, 'seed', seed)
        df.insert(0, 'variant', 'sf_win10')
        df.attrs['last_frame_check'] = dict(rows=len(chk), share_identical=agree, max_abs_diff=maxdiff)
        df.to_pickle(out)
        print('sf_win10', seed, f'check: {len(chk)} rows, identical {agree:.4f}, max |diff| {maxdiff:.2e}',
              file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
