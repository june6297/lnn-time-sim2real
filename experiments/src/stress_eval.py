"""Common-input stress evaluation of checkpoints on sim test episodes and the 128 real sequences.

Runtime semantics (as in real/flight and inference.RollingWindowPolicy): only received frames enter the
window (last 10 received), delta_t is the gap between received frames (clipped at 1 s), a dropped
opportunity produces no new decision, and the first frame is always received.

Usage: python stress_eval.py <cuda device> <shard index> <n shards> [comma-separated variant filter]
Writes one pickle per checkpoint to artifacts/eval/ with rep-averaged per-sequence metrics.
"""
from __future__ import annotations

import os
import random
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import torch

import jcommon as jc
from data import FeatureStore, load_manifest
from models_j import build_model_j as build_model

WINDOW, MAX_DT = 10, 1.0
THESIS_MASKS = {'regular7': {2, 5, 8}, 'irregular7': {1, 2, 7}, 'burst3': {3, 4, 5}}
REPS = 5


def conditions():
    out = [('clean', 0, 1, 'none'), ('probe_dtconst', 0, 1, 'const'), ('probe_nomarker', 0, 1, 'nomarker')]
    out += [(f'thesis_{k}', 0, 1, 'none') for k in THESIS_MASKS]
    out += [('iid', p, REPS, 'none') for p in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)]
    out += [('burst', L, REPS, 'none') for L in (2, 4, 6, 8)]
    out += [('stride', k, REPS, 'none') for k in (2, 3, 4)]
    out += [('jitter', s, REPS, 'none') for s in (10, 25, 50)]
    return out


def apply_condition(cond, level, rep, n, opps, stamps, seq_key):
    """Return kept positions and (possibly perturbed) stamps of all positions."""
    rng = random.Random(jc.stable_seed('stress', cond, level, rep, seq_key))
    t = np.asarray(stamps, dtype=np.float64)
    if cond in ('clean', 'probe_dtconst', 'probe_nomarker'):
        kept = list(range(n))
    elif cond.startswith('thesis_'):
        drop = THESIS_MASKS[cond[7:]]
        kept = [j for j in range(n) if not (j > 0 and opps[j] < 10 and opps[j] in drop)]
    elif cond == 'iid':
        kept = [0] + [j for j in range(1, n) if rng.random() >= level]
    elif cond == 'burst':
        L = min(level, n - 1)
        s = rng.randint(1, n - L)
        kept = [j for j in range(n) if not (s <= j < s + L)]
    elif cond == 'stride':
        o = rng.randrange(min(level, n))
        kept = list(range(o, n, level))
    elif cond == 'jitter':
        kept = list(range(n))
        t = t + np.array([rng.gauss(0.0, level / 1000.0) for _ in range(n)])
        for j in range(1, n):  # keep strictly increasing (>= 5 ms)
            t[j] = max(t[j], t[j - 1] + 0.005)
    else:
        raise ValueError(cond)
    return kept, t


def load_sim_test():
    from data import load_episodes
    eps = load_episodes(jc.LABELS_CSV, jc.TIMESTAMP_FORMAT)
    man = load_manifest(jc.SPLIT)
    store = FeatureStore(jc.CLEAN_CACHE, 2560)
    seqs = []
    for e in man['splits']['test']:
        fr = eps[int(e)].frames
        t0 = fr[0].timestamp
        seqs.append(dict(key=f'sim_{e}', domain='sim', label=0 if eps[int(e)].label == 'left' else 1,
                         opps=list(range(len(fr))), stamps=[(f.timestamp - t0).total_seconds() for f in fr],
                         features=store.get_many([f.filename for f in fr]).to(torch.float16), scene=eps[int(e)].label))
    return seqs


def load_real():
    payload = torch.load(jc.REAL_CACHE, map_location='cpu', weights_only=False)
    seqs = []
    for s in payload['sequences']:
        seqs.append(dict(key=s['trial'], domain='real', label=s['label'], opps=s['opps'], stamps=s['stamps'],
                         features=s['features'], scene=s['scene'], flown_seed=s['flown_seed'],
                         flown_model=s['flown_model'], flown_sched=s['flown_sched'], logged=s['logged']))
    return seqs


def checkpoint_list():
    out = []
    for m in jc.BASE_MODELS:
        for s in jc.ORIG_SEEDS:
            out.append((f'orig_{m}', s, str(jc.ORIG_CKPT).format(m=m, s=s)))
    for v in jc.VARIANTS:
        for s in jc.X_SEEDS:  # missing checkpoints are skipped by main()
            out.append((v, s, str(jc.CKPT_DIR / jc.variant_dirname(v, s) / 'best.pt')))
    return out


def build_plan(seqs, nominal):
    """All windows for all (sequence, condition, level, rep). Returns index arrays and row metadata."""
    offsets, total = [], 0
    for s in seqs:
        offsets.append(total)
        total += len(s['opps'])
    idx_rows, dt_rows, len_rows, probe_rows, meta = [], [], [], [], []
    for si, s in enumerate(seqs):
        n = len(s['opps'])
        for cond, level, reps, probe in conditions():
            for rep in range(reps):
                kept, t = apply_condition(cond, level, rep, n, s['opps'], s['stamps'], s['key'])
                gaps = [0.0] + [t[kept[a]] - t[kept[a - 1]] for a in range(1, len(kept))]
                true_gaps = [0.0] + [s['stamps'][kept[a]] - s['stamps'][kept[a - 1]] for a in range(1, len(kept))]
                start = len(idx_rows)
                for a in range(len(kept)):
                    w = kept[max(0, a - WINDOW + 1):a + 1]
                    d = [0.0] + [min(t[w[b]] - t[w[b - 1]], MAX_DT) for b in range(1, len(w))]
                    idx_rows.append([offsets[si] + j for j in w] + [0] * (WINDOW - len(w)))
                    dt_rows.append(d + [0.0] * (WINDOW - len(w)))
                    len_rows.append(len(w))
                    probe_rows.append(probe)
                meta.append(dict(si=si, cond=cond, level=level, rep=rep, start=start, stop=len(idx_rows),
                                 kept=kept, postgap=[g > 1.5 * nominal for g in true_gaps]))
    feats = torch.cat([s['features'] for s in seqs])
    return (feats, torch.tensor(idx_rows), torch.tensor(dt_rows, dtype=torch.float32),
            torch.tensor(len_rows), np.array(probe_rows), meta)


def transform_dt(dt, lengths, mode, nominal):
    if mode == 'none':
        return dt
    pos = torch.arange(WINDOW).unsqueeze(0)
    valid = pos < lengths.unsqueeze(1)
    if mode == 'const':
        return torch.where(valid & (pos > 0), torch.full_like(dt, nominal), torch.zeros_like(dt))
    if mode == 'nomarker':
        out = dt.clone()
        out[:, 0] = nominal
        return out
    raise ValueError(mode)


@torch.inference_mode()
def run_checkpoint(path, plan, dev, chunk=16384):
    feats, idx, dt, lengths, probes, meta = plan
    ck = torch.load(path, map_location='cpu', weights_only=False)
    st = ck['delta_t_stats']
    nominal = float(ck.get('nominal_dt', st['mean']))
    net = build_model(ck['model_name'], input_size=int(ck['input_size']), model_config=ck['model_config'],
                      delta_t_mean=float(st['mean']), delta_t_std=float(st['std'])).to(dev)
    net.load_state_dict(ck['model_state'])
    net.eval()
    own_mode = ck.get('dt_mode', 'real')
    d_all = dt.clone()
    for mode in ('const', 'nomarker'):
        sel = torch.from_numpy(probes == mode)
        d_all[sel] = transform_dt(dt[sel], lengths[sel], mode, nominal)
    if own_mode == 'const':
        d_all = transform_dt(d_all, lengths, 'const', nominal)
    feats_dev = feats.to(dev)
    p_left = torch.empty(len(idx))
    for a in range(0, len(idx), chunk):
        b = min(a + chunk, len(idx))
        x = feats_dev[idx[a:b].to(dev)]
        with torch.autocast('cuda'):
            lg = net(x, d_all[a:b].to(dev), lengths[a:b].to(dev))
        p_left[a:b] = torch.softmax(lg.float(), 1)[:, 0].cpu()
    return p_left.numpy(), ck


def summarise(seqs, plan, p_left):
    meta = plan[5]
    rows = []
    for m in meta:
        s = seqs[m['si']]
        p = p_left[m['start']:m['stop']]
        pred = (p < 0.5).astype(int)  # 0=left, 1=right ; ties -> left as in flight code (p_left >= p_right)
        correct = (pred == s['label']).astype(float)
        pc = p if s['label'] == 0 else 1 - p
        pg = np.array(m['postgap'])
        k = len(correct)
        acc = correct.mean()
        rows.append(dict(domain=s['domain'], seq=s['key'], scene=s['scene'], cond=m['cond'], level=m['level'],
                         rep=m['rep'], n=k, acc=acc, pcorr=pc.mean(), first=correct[0], final=correct[-1],
                         majority=1.0 if acc > 0.5 else (0.5 if acc == 0.5 else 0.0),
                         switch=float(np.mean(pred[1:] != pred[:-1])) if k > 1 else 0.0,
                         left=float(np.mean(pred == 0)),
                         postgap_acc=float(correct[pg].mean()) if pg.any() else np.nan))
    df = pd.DataFrame(rows)
    keys = ['domain', 'seq', 'scene', 'cond', 'level']
    return df.drop(columns='rep').groupby(keys, as_index=False).mean(numeric_only=True)


def main():
    dev = torch.device(sys.argv[1])
    shard, nshard = int(sys.argv[2]), int(sys.argv[3])
    only = set(sys.argv[4].split(',')) if len(sys.argv) > 4 else None
    seqs = load_sim_test() + load_real()
    nominal = float(load_manifest(jc.SPLIT)['train_delta_t_seconds']['mean'])
    plan = build_plan(seqs, nominal)
    print('windows', len(plan[1]), 'groups', len(plan[5]), file=sys.stderr, flush=True)
    for i, (tag, seed, path) in enumerate(checkpoint_list()):
        if i % nshard != shard or (only is not None and tag not in only):
            continue
        out = jc.EVAL_DIR / f'{tag.replace("+", "_")}_seed{seed}.pkl'
        if out.exists() or not os.path.exists(path):
            continue
        p_left, ck = run_checkpoint(path, plan, dev, chunk=4096 if 'ltc' in tag else 16384)
        df = summarise(seqs, plan, p_left)
        df.insert(0, 'seed', seed)
        df.insert(0, 'variant', tag)
        # reproduction check for flown checkpoints: replay of own flights with the flown mask vs logged decisions
        if tag.startswith('orig_'):
            m_name = tag[5:]
            hit = tot = 0
            for g in plan[5]:
                s = seqs[g['si']]
                if s['domain'] != 'real' or s['flown_model'] != m_name or s['flown_seed'] != seed:
                    continue
                if g['cond'] != ('clean' if s['flown_sched'] == 'clean10' else f"thesis_{s['flown_sched']}"):
                    continue
                pr = (p_left[g['start']:g['stop']] < 0.5).astype(int)
                for a, j in enumerate(g['kept']):
                    lg = s['logged'].get(s['opps'][j])
                    if lg is not None:
                        tot += 1
                        hit += int(('left' if pr[a] == 0 else 'right') == lg)
            df.attrs['reproduction'] = (hit, tot)
            print(tag, seed, 'reproduction', hit, tot, file=sys.stderr, flush=True)
        df.to_pickle(out)
        print('done', tag, seed, file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
