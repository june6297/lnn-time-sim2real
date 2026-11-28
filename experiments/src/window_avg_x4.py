"""F4 (03_추가실험설계_사전고정.md §9.2): window-averaged single-frame readout for the X4 / F3 adaptation units.

For encoder in (mobilenetv2, dinov2_s14) x method in (none, pseudo, fewshot_N2) x fold (42-45) x seed (110-114) the
single-frame model is loaded (none: X4 / F3 sim-only model; pseudo, N = 2: deterministic retrain saved by run_f4.sh in
artifacts/f4/models) and the held-out block is read out
  last    the window's last frame, through train_fewshot.evaluate (the code path of the X4 / F3 result files)
  win10   mean p(left) over the received frames of the window (last 10 frames, as RealWindows)
Reproduction check: per-sequence 'last' accuracies must equal the X4 / F3 result file exactly.
Writes artifacts/f4/window_units.csv (one row per unit) for analyze_f.part_f4.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

import jcommon as jc
from common import load_config
from models import build_model
from train_fewshot import evaluate, load_encoder

F4 = jc.OUT / 'f4'
ENC_DIR = {'mobilenetv2': jc.OUT / 'x4', 'dinov2_s14': jc.OUT / 'x4_dinov2_s14'}


def model_path(enc, method, fold, seed):
    if method == 'none':
        return ENC_DIR[enc] / 'models' / f'none_single_frame_seed{seed}.pt'
    return F4 / 'models' / f'{enc}_{method}_fold{fold}_seed{seed}.pt'


def ref_path(enc, method, fold, seed):
    if method == 'fewshot_N2':
        return ENC_DIR[enc] / 'fewshot' / f'single_frame_fold{fold}_n2_seed{seed}.json'
    return ENC_DIR[enc] / f'{method}_single_frame_fold{fold}_seed{seed}.json'


@torch.inference_mode()
def window_acc(model, seqs):
    out = []
    for s in seqs:
        f = s['features'].float()
        n = f.shape[0]
        pf = torch.softmax(model(f.unsqueeze(1), torch.zeros(n, 1), torch.ones(n, dtype=torch.long)).float(), 1)[:, 0]
        c = np.cumsum(np.concatenate([[0.0], pf.numpy().astype(np.float64)]))
        lo = np.maximum(0, np.arange(n) - 9)
        pw = (c[np.arange(n) + 1] - c[lo]) / (np.arange(n) + 1 - lo)
        out.append(float(((pw < 0.5).astype(int) == s['label']).mean()))
    return out


def main():
    torch.set_num_threads(8)
    cfg = load_config(str(jc.CONFIG))
    rows = []
    for enc in ENC_DIR:
        real = torch.load(jc.REAL_CACHE, map_location='cpu', weights_only=False)['sequences']
        _, real = load_encoder(enc, real)
        for method in ('none', 'pseudo', 'fewshot_N2'):
            for fold in jc.ORIG_SEEDS:
                test = [s for s in real if s['flown_seed'] == fold]
                for seed in jc.X4_SEEDS:
                    mp, rp = model_path(enc, method, fold, seed), ref_path(enc, method, fold, seed)
                    if not mp.exists() or not rp.exists():
                        print('missing', mp if not mp.exists() else rp, flush=True)
                        continue
                    st = torch.load(mp, map_location='cpu', weights_only=False)
                    dim = int(st.get('input_size', 2560))
                    m = build_model('single_frame', input_size=dim, model_config=cfg['model'],
                                    delta_t_mean=st['dt_mean'], delta_t_std=st['dt_std'])
                    m.load_state_dict(st['state'])
                    m.eval()
                    last = evaluate(m, test)
                    ref = {r['seq']: r['acc'] for r in json.load(open(rp))['rows']}
                    same = all(ref.get(r['seq']) == r['acc'] for r in last) and len(ref) == len(last)
                    win = window_acc(m, test)
                    rows.append(dict(encoder=enc, method=method, fold=fold, seed=seed, n_seq=len(test),
                                     acc_last=float(np.mean([r['acc'] for r in last])), acc_win=float(np.mean(win)),
                                     reproduced=bool(same)))
                    print(rows[-1], flush=True)
    F4.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(F4 / 'window_units.csv', index=False)


if __name__ == '__main__':
    main()
