"""G round B (docs/07_보완진단설계_사전고정.md §5): single-frame model, seeds 100-129, real clean decisions.

  WM-SF  W = 1, 3, 5, 10      mean p(left) over the last min(W, L) received frames
  EMA-SF λ = 0.5, 0.7, 0.9   normalised exponentially weighted mean over the last L = min(10, received) frames,
                              q_k = sum_j λ^j p_{k-j} / sum_j λ^j ; λ = 0 and λ = 1 are computed as checks
                              (they must equal W = 1 and W = 10)
Frame probabilities come from window_avg_eval.frame_probs (the F2 path). No Δt is used.

Checks (docs/07 §3.4), stored in <G>/checks/smooth_sf_seed<s>.json:
  * the full-plan window mean (W = 10, every condition) reproduces artifacts/eval/sf_win10_seed<s>.pkl in every row
  * λ = 0 ≡ W = 1 and λ = 1 ≡ W = 10 exactly
  * WM-SF under C1 (all positions = last frame) and C2 (L = 1) reduces to the last-frame probability
Output: <G>/smooth/sf_seed<s>.npz with float32 arrays 'real_W<W>', 'real_lam<λ>' aligned to index_real.csv.

Usage: python g_smooth.py <device> [comma-separated seeds]
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import torch

import jcommon as jc
from data import load_manifest
from g_eval import CKPT, EVAL, G, compare_with_pickle, rows_of
from stress_eval import build_plan, load_real, load_sim_test, summarise
from window_avg_eval import frame_probs

WS = (1, 3, 5, 10)
LAMS = (0.0, 0.5, 0.7, 0.9, 1.0)


def weighted(pf, idx, w):
    return ((pf[idx] * w).sum(1) / w.sum(1)).numpy().astype(np.float32)


def main():
    dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else 'cuda:0')
    seeds = [int(s) for s in sys.argv[2].split(',')] if len(sys.argv) > 2 else jc.X_SEEDS
    for sub in ('smooth', 'checks'):
        (G / sub).mkdir(parents=True, exist_ok=True)
    seqs = load_sim_test() + load_real()
    nominal = float(load_manifest(jc.SPLIT)['train_delta_t_seconds']['mean'])
    plan = build_plan(seqs, nominal)
    feats, idx, _, lengths = plan[:4]
    pos = torch.arange(idx.shape[1]).unsqueeze(0)
    valid = (pos < lengths.unsqueeze(1)).float()
    rc, dom = rows_of(plan, seqs, 'clean')
    rr = rc[dom == 'real']
    ir, lr = idx[rr], lengths[rr]
    vr = (pos < lr.unsqueeze(1)).float()
    back = (lr.unsqueeze(1) - 1 - pos).clamp(min=0).float()      # frames into the past (0 = newest)
    last = ir[torch.arange(len(ir)), lr - 1]
    for seed in seeds:
        out = G / 'smooth' / f'sf_seed{seed}.npz'
        if out.exists():
            continue
        ck = CKPT / jc.variant_dirname('sf', seed) / 'best.pt'
        pf = frame_probs(ck, feats, dev)
        # full-plan W = 10 exactly as window_avg_eval -> must reproduce the existing sf_win10 pickle
        p_win = ((pf[idx] * valid).sum(1) / valid.sum(1)).numpy()
        chk = compare_with_pickle(summarise(seqs, plan, p_win), pd.read_pickle(EVAL / f'sf_win10_seed{seed}.pkl'))
        arr = {}
        for w in WS:
            arr[f'real_W{w}'] = weighted(pf, ir, vr * (back < w).float())
        for lam in LAMS:
            arr[f'real_lam{lam:g}'] = weighted(pf, ir, vr * torch.pow(torch.tensor(lam), back))
        p_last = pf[last].numpy().astype(np.float32)
        c1 = ((pf[last].unsqueeze(1) * vr).sum(1) / vr.sum(1)).numpy().astype(np.float32)
        chk.update(seed=seed,
                   W10_equals_full_plan=bool(np.array_equal(arr['real_W10'], p_win[rr].astype(np.float32))),
                   lam0_equals_W1=bool(np.array_equal(arr['real_lam0'], arr['real_W1'])),
                   lam1_equals_W10=bool(np.array_equal(arr['real_lam1'], arr['real_W10'])),
                   W1_equals_last=bool(np.array_equal(arr['real_W1'], p_last)),
                   wmsf_C1_max_abs_vs_last=float(np.max(np.abs(c1 - p_last))),
                   wmsf_C1_decisions_equal=bool(np.array_equal(c1 < 0.5, p_last < 0.5)))
        np.savez(out, **arr)
        (G / 'checks' / f'smooth_sf_seed{seed}.json').write_text(json.dumps(chk, indent=1))
        print('sf smooth', seed, 'rows identical %d/%d' % (chk['rows_identical'], chk['rows']), file=sys.stderr,
              flush=True)


if __name__ == '__main__':
    main()
