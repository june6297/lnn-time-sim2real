"""CPU evaluation of a trained model on real sequences under a subset of the stress conditions, with exactly the
masks of stress_eval.py (same apply_condition, same seeds: stable_seed('stress', cond, level, rep, trial))."""
from __future__ import annotations

import numpy as np
import torch

from stress_eval import MAX_DT, REPS, WINDOW, apply_condition

X5_CONDS = [('clean', 0, 1), ('iid', 0.5, REPS), ('stride', 3, REPS), ('burst', 6, REPS), ('jitter', 50, REPS)]


@torch.inference_mode()
def eval_conditions(model, seqs, conds=X5_CONDS, chunk=2048):
    """Returns rows (seq, scene, cond, level, acc) with acc averaged over repetitions."""
    model.eval()
    idx, dts, lens, groups = [], [], [], []
    feats, offs, tot = [], [], 0
    for s in seqs:
        offs.append(tot)
        feats.append(s['features'].float())
        tot += len(s['opps'])
    F = torch.cat(feats)
    for si, s in enumerate(seqs):
        n = len(s['opps'])
        for cond, level, reps in conds:
            for rep in range(reps):
                kept, t = apply_condition(cond, level, rep, n, s['opps'], s['stamps'], s['trial'])
                a0 = len(idx)
                for a in range(len(kept)):
                    w = kept[max(0, a - WINDOW + 1):a + 1]
                    idx.append([offs[si] + j for j in w] + [0] * (WINDOW - len(w)))
                    dts.append([0.0] + [min(t[w[b]] - t[w[b - 1]], MAX_DT) for b in range(1, len(w))]
                               + [0.0] * (WINDOW - len(w)))
                    lens.append(len(w))
                groups.append((si, cond, level, a0, len(idx)))
    idx, dts, lens = torch.tensor(idx), torch.tensor(dts, dtype=torch.float32), torch.tensor(lens)
    p = torch.empty(len(idx))
    for a in range(0, len(idx), chunk):
        b = min(a + chunk, len(idx))
        p[a:b] = torch.softmax(model(F[idx[a:b]], dts[a:b], lens[a:b]).float(), 1)[:, 0]
    p = p.numpy()
    acc = {}
    for si, cond, level, a0, a1 in groups:
        c = ((p[a0:a1] < 0.5).astype(int) == seqs[si]['label']).mean()
        acc.setdefault((si, cond, level), []).append(c)
    return [dict(seq=seqs[si]['trial'], scene=seqs[si]['scene'], cond=cond, level=level, acc=float(np.mean(v)))
            for (si, cond, level), v in acc.items()]
