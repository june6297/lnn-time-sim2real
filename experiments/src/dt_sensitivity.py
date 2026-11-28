"""How much do Δt-using models react to Δt at all? (first round: post hoc; X2: pre-registered)

Usage: python dt_sensitivity.py <device>          first-round checkpoints -> results/dt_sensitivity.csv
       python dt_sensitivity.py <device> x2       X2 cells + lstm_dt/cfc, seeds 100-129 -> results/x2_dt_sensitivity.csv

All clean windows of the 128 real sequences (4,556) are fed with the true Δt and with manipulated Δt
(×3, ×10 capped at 1 s, all zero, all 1 s). Reported per checkpoint: mean |Δ p_left| and % of flipped decisions.
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

import jcommon as jc
from models_j import build_model_j as build_model

dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else 'cuda:0')
P = torch.load(jc.REAL_CACHE, weights_only=False)['sequences']
F, D, L = [], [], []
for s in P:
    f, t = s['features'].float(), np.array(s['stamps'])
    for a in range(len(t)):
        w = list(range(max(0, a - 9), a + 1))
        x = torch.zeros(10, 2560)
        x[:len(w)] = f[w]
        F.append(x)
        D.append([0.0] + [t[w[b]] - t[w[b - 1]] for b in range(1, len(w))] + [0.0] * (10 - len(w)))
        L.append(len(w))
F, D, L = torch.stack(F).to(dev), torch.tensor(D, dtype=torch.float32).to(dev), torch.tensor(L).to(dev)
valid = (torch.arange(10, device=dev)[None] < L[:, None]) & (torch.arange(10, device=dev)[None] > 0)
PROBES = {'x3': D * 3, 'x10_cap1s': torch.clamp(D * 10, max=1.0), 'all_zero': D * 0,
          'all_1s': torch.where(valid, torch.ones_like(D), torch.zeros_like(D))}
ck_list = [(f'orig_{m}', s, str(jc.ORIG_CKPT).format(m=m, s=s)) for m in ('lstm_dt', 'cfc') for s in jc.ORIG_SEEDS]
ck_list += [(v, s, str(jc.CKPT_DIR / jc.variant_dirname(v, s) / 'best.pt'))
            for v in ('lstm_dt', 'cfc', 'lstm_dt+TA', 'cfc+TA', 'lstm_dt+AA', 'cfc+AA') for s in jc.NEW_SEEDS]
X2 = len(sys.argv) > 2 and sys.argv[2] == 'x2'
if X2:
    ck_list = [(v, s, str(jc.CKPT_DIR / jc.variant_dirname(v, s) / 'best.pt'))
               for v in ['lstm_dt', 'cfc'] + jc.X2_VARIANTS for s in jc.X_SEEDS]
    ck_list = [c for c in ck_list if os.path.exists(c[2])]
rows = []
for tag, seed, path in ck_list:
    ck = torch.load(path, map_location='cpu', weights_only=False)
    st = ck['delta_t_stats']
    net = build_model(ck['model_name'], input_size=2560, model_config=ck['model_config'],
                      delta_t_mean=st['mean'], delta_t_std=st['std']).to(dev)
    net.load_state_dict(ck['model_state'])
    net.eval()
    with torch.inference_mode():
        base = torch.softmax(net(F, D, L).float(), 1)[:, 0]
        for k, dd in PROBES.items():
            q = torch.softmax(net(F, dd, L).float(), 1)[:, 0]
            rows.append(dict(variant=tag, seed=seed, probe=k, mean_abs_dp=(q - base).abs().mean().item(),
                             flip_pct=100 * ((q >= .5) != (base >= .5)).float().mean().item()))
df = pd.DataFrame(rows)
out_csv = (jc.OUT / 'x2_dt_sensitivity.csv') if (X2 and jc.OUT != jc.ART) else \
    jc.J / ('results/x2_dt_sensitivity.csv' if X2 else 'results/dt_sensitivity.csv')
df.to_csv(out_csv, index=False)
summ = df.groupby(['variant', 'probe']).agg(dp=('mean_abs_dp', 'mean'), flip=('flip_pct', 'mean'),
                                            flip_max=('flip_pct', 'max')).unstack('probe')
pd.set_option('display.width', 200)
print(summ.round(3))
