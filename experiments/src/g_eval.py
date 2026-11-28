"""G round (docs/07_보완진단설계_사전고정.md §3): per-decision outputs for A (Δt probes) and C (past-input controls).

Arms (docs/07 §3.3), per checkpoint (sf, lstm, lstm_dt, cfc, cfc_pure, ltc, lstm_decay x seeds 100-129):
  R    the full stress_eval plan (all conditions, same order and chunk). Stored: the clean, probe_dtconst and
       probe_nomarker decisions (sim + real). summarise() of the full output is compared with the existing
       artifacts/eval pickle of the same checkpoint.
  Rp   R repeated for seeds 100-102 (determinism check; only the comparison is stored).
  I    clean windows unchanged
  C1   every valid position of the window replaced by the last frame; L and Δt kept
  C2   the last frame only, L = 1, Δt = [0]                                     (I, C1, C2: sim + real)
  T<W> W = 1, 3, 5, 10: the last min(W, L) received frames, state reset, first Δt = 0, later gaps kept
       (cfc_pure and ltc, real only)
Each arm is a separate pass through stress_eval.run_checkpoint (fp16 features, autocast, fp32 softmax) with the
stress_eval chunk size, so the inference rules are exactly those of the existing replay.

Read-only inputs: artifacts/checkpoints, artifacts/eval, feature caches. Outputs under $G_OUT (default artifacts/g):
  decisions/<variant>_seed<s>.npz   float32 p_left arrays '<domain>_<arm>' aligned to index_<domain>.csv
  checks/<variant>_seed<s>.json     reproduction of the existing pickle (R) and determinism (Rp)
  index_<domain>.csv                one row per clean decision: seq, scene, label, j, L

Usage: python g_eval.py <device> <shard> <n shards> [comma-separated variants] [comma-separated seeds]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import jcommon as jc
from data import load_manifest
from stress_eval import build_plan, load_real, load_sim_test, run_checkpoint, summarise

G = Path(os.environ['G_OUT']) if os.environ.get('G_OUT') else jc.ART / 'g'
CKPT = jc.ART / 'checkpoints'          # read-only, never redirected
EVAL = jc.ART / 'eval'                 # read-only, existing evaluations
VARIANTS = ['sf', 'lstm', 'lstm_dt', 'cfc', 'cfc_pure', 'ltc', 'lstm_decay']
TRUNC_VARIANTS = ('cfc_pure', 'ltc')
TRUNC_W = (1, 3, 5, 10)
REPEAT_SEEDS = (100, 101, 102)
KEEP = {'clean': 'R_clean', 'probe_dtconst': 'R_dtconst', 'probe_nomarker': 'R_nomarker'}
KEYS = ['domain', 'seq', 'scene', 'cond', 'level']
METRICS = ['n', 'acc', 'pcorr', 'first', 'final', 'majority', 'switch', 'left', 'postgap_acc']


def rows_of(plan, seqs, cond):
    """Plan rows of one level-0, rep-0 condition in plan order, and the domain of each row."""
    rows, dom = [], []
    for m in plan[5]:
        if m['cond'] == cond and m['level'] == 0 and m['rep'] == 0:
            rows += list(range(m['start'], m['stop']))
            dom += [seqs[m['si']]['domain']] * (m['stop'] - m['start'])
    return np.array(rows), np.array(dom)


def write_index(plan, seqs, rows):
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
        out = G / f'index_{d}.csv'
        part = idx[idx.domain == d].reset_index(drop=True)
        if out.exists():
            assert pd.read_csv(out).equals(part), 'index mismatch'
        else:
            part.to_csv(out, index=False)


def arm_inputs(idx, dt, lengths):
    """I, C1, C2 windows from clean windows (docs/07 §3.3)."""
    n, W = idx.shape
    ar = torch.arange(n)
    last = idx[ar, lengths - 1]
    valid = torch.arange(W).unsqueeze(0) < lengths.unsqueeze(1)
    c1 = torch.where(valid, last.unsqueeze(1), idx)
    c2 = torch.zeros_like(idx)
    c2[:, 0] = last
    return {'I': (idx, dt, lengths),
            'C1': (c1, dt, lengths),
            'C2': (c2, torch.zeros_like(dt), torch.ones_like(lengths))}


def trunc_inputs(idx, dt, lengths, w):
    """Last min(w, L) received frames; first Δt = 0, later gaps of the original window kept."""
    n, W = idx.shape
    ar = torch.arange(n)
    lw = torch.clamp(lengths, max=w)
    start = lengths - lw
    out_i, out_d = torch.zeros_like(idx), torch.zeros_like(dt)
    for k in range(W):
        use = k < lw
        src = torch.clamp(start + k, max=W - 1)
        out_i[:, k] = torch.where(use, idx[ar, src], torch.zeros_like(idx[:, 0]))
        if k > 0:
            out_d[:, k] = torch.where(use, dt[ar, src], torch.zeros_like(dt[:, 0]))
    return out_i, out_d, lw


def run_arm(path, feats, inputs, dev, chunk):
    i, d, l = inputs
    probes = np.array(['none'] * len(i))
    p, _ = run_checkpoint(path, (feats, i, d, l, probes, None), dev, chunk=chunk)
    return p.astype(np.float32)


def compare_with_pickle(df, ref):
    a = df.set_index(KEYS).sort_index()
    b = ref.set_index(KEYS).sort_index()
    a, b = a.align(b, join='inner', axis=0)
    same = np.ones(len(a), bool)
    for m in METRICS:
        same &= np.isclose(a[m].values.astype(float), b[m].values.astype(float), atol=1e-9, rtol=0, equal_nan=True)
    dacc = np.abs(a['acc'].values - b['acc'].values)
    real = a.index.get_level_values('domain') == 'real'
    return dict(rows=int(len(a)), rows_ref=int(len(ref)), rows_new=int(len(df)), rows_identical=int(same.sum()),
                min_diff_decisions=float(np.nansum(dacc * a['n'].values)),
                decisions_total=float(a['n'].sum()),
                real_clean_acc_new=float(a.loc[real & (a.index.get_level_values('cond') == 'clean'), 'acc'].mean()),
                real_clean_acc_ref=float(b.loc[real & (b.index.get_level_values('cond') == 'clean'), 'acc'].mean()))


def main():
    dev = torch.device(sys.argv[1])
    shard, nshard = int(sys.argv[2]), int(sys.argv[3])
    only = set(sys.argv[4].split(',')) if len(sys.argv) > 4 and sys.argv[4] else None
    seeds = [int(s) for s in sys.argv[5].split(',')] if len(sys.argv) > 5 else jc.X_SEEDS
    for sub in ('decisions', 'checks'):
        (G / sub).mkdir(parents=True, exist_ok=True)
    seqs = load_sim_test() + load_real()
    nominal = float(load_manifest(jc.SPLIT)['train_delta_t_seconds']['mean'])
    plan = build_plan(seqs, nominal)
    feats, idx, dt, lengths = plan[:4]
    rows = {c: rows_of(plan, seqs, c) for c in KEEP}
    rc, dom = rows['clean']
    for c in KEEP:
        assert np.array_equal(rows[c][1], dom)
        assert torch.equal(idx[rows[c][0]], idx[rc]) and torch.equal(lengths[rows[c][0]], lengths[rc])
    write_index(plan, seqs, rc)
    clean = (idx[rc], dt[rc], lengths[rc])
    arms = arm_inputs(*clean)
    real = dom == 'real'
    rr = torch.from_numpy(np.flatnonzero(real))
    trunc = {w: trunc_inputs(clean[0][rr], clean[1][rr], clean[2][rr], w) for w in TRUNC_W}
    print('windows', len(idx), 'clean', len(rc), 'real', int(real.sum()), file=sys.stderr, flush=True)
    jobs = [(v, s) for v in VARIANTS for s in seeds if only is None or v in only]
    for k, (v, s) in enumerate(jobs):
        if k % nshard != shard:
            continue
        out = G / 'decisions' / f'{v}_seed{s}.npz'
        if out.exists():
            continue
        path = CKPT / jc.variant_dirname(v, s) / 'best.pt'
        chunk = 4096 if v == 'ltc' else 16384
        p_full, _ = run_checkpoint(str(path), plan, dev, chunk=chunk)
        chk = compare_with_pickle(summarise(seqs, plan, p_full), pd.read_pickle(EVAL / f'{v}_seed{s}.pkl'))
        if s in REPEAT_SEEDS:
            p2, _ = run_checkpoint(str(path), plan, dev, chunk=chunk)
            chk['repeat_identical'] = bool(np.array_equal(p_full, p2))
            chk['repeat_max_abs'] = float(np.max(np.abs(p_full - p2)))
            chk['repeat_flips'] = int(np.sum((p_full < 0.5) != (p2 < 0.5)))
            chk['repeat_mean_abs'] = float(np.mean(np.abs(p_full - p2)))
            chk['repeat_n'] = int(len(p_full))
        arr = {}
        for c, name in KEEP.items():
            pc = p_full[rows[c][0]].astype(np.float32)
            for d in ('sim', 'real'):
                arr[f'{d}_{name}'] = pc[dom == d]
        for name, inp in arms.items():
            p = run_arm(str(path), feats, inp, dev, chunk)
            for d in ('sim', 'real'):
                arr[f'{d}_{name}'] = p[dom == d]
        if v in TRUNC_VARIANTS:
            for w, inp in trunc.items():
                arr[f'real_T{w}'] = run_arm(str(path), feats, inp, dev, chunk)
        np.savez(out, **arr)
        chk.update(variant=v, seed=s)
        (G / 'checks' / f'{v}_seed{s}.json').write_text(json.dumps(chk, indent=1))
        print('done', v, s, 'R rows identical %d/%d' % (chk['rows_identical'], chk['rows']),
              'repeat', chk.get('repeat_identical'), file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
