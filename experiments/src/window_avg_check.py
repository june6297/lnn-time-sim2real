"""F2 pre-registered check at the decision level: the last frame of every window, read from the per-frame
probabilities of window_avg_eval.py, against the decisions of stress_eval.run_checkpoint for the same sf
checkpoint (all 327,220 windows of all conditions). Differences can only come from fp16 rounding (autocast) with
different batch shapes, so differing decisions must lie at p(left) ≈ 0.5. Writes <results>/f2_check.csv.

Usage: python window_avg_check.py <device>
"""
import sys

import numpy as np
import pandas as pd
import torch

import jcommon as jc
from analyze_x import RES
from data import load_manifest
from stress_eval import build_plan, load_real, load_sim_test, run_checkpoint
from window_avg_eval import frame_probs

dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else 'cuda:0')
seqs = load_sim_test() + load_real()
plan = build_plan(seqs, float(load_manifest(jc.SPLIT)['train_delta_t_seconds']['mean']))
feats, idx, _, lengths, _, _ = plan
last = idx[torch.arange(len(idx)), lengths - 1].numpy()
rows = []
for seed in jc.X_SEEDS:
    ck = jc.CKPT_DIR / jc.variant_dirname('sf', seed) / 'best.pt'
    p_ref, _ = run_checkpoint(str(ck), plan, dev)
    p_new = frame_probs(ck, feats, dev).numpy()[last]
    dif = (p_ref < 0.5) != (p_new < 0.5)
    rows.append(dict(seed=seed, windows=len(dif), agreement=1 - dif.mean(), n_differ=int(dif.sum()),
                     max_abs_p_diff=float(np.abs(p_ref - p_new).max()),
                     max_dist_from_half_differing=float(np.abs(p_ref[dif] - 0.5).max()) if dif.any() else np.nan))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(RES / 'f2_check.csv', index=False)
