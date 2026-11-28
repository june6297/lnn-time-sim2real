"""X3 positive control: a task in which Δt is necessary ("same frames, different time").

Each window takes the received frames at stride k (k uniform over {1,2,3,4} among strides that still give
>= 3 frames, last 10 kept) from a sim episode. Class 0 = normal speed: reported Δt = k x nominal interval.
Class 1 = 2x speed: the same frames with reported Δt = 0.5 x k x nominal. Frames are drawn independently of
the class, so an image-only model is at 50 % by construction; Δt alone confounds stride and speed (slow k=1 and
fast k=2 report the same Δt, as do slow k=2 and fast k=4; about 75 %); only a model that estimates the stride from
the image change and combines it with Δt can exceed that.
The reported Δt is idealised (no jitter) on purpose: with the true timestamps the sum of k frame intervals has
relative jitter ~1/sqrt(k), which leaks the stride into Δt alone (smoke test before any run: Δt-only 88 %).

Usage:
  python posctrl.py train --arch cfc --seed 100      -> <OUT>/posctrl/cfc_seed100.json (+ .pt)
  python posctrl.py ceiling                          -> <OUT>/posctrl/dt_only_ceiling.json
Probes at test time: 'dtconst' (Δt -> [0, nominal, ...], the RQ1 probe) and 'unscaled' (the 0.5 factor removed,
so every window looks like normal speed).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

os.environ.setdefault('TQDM_DISABLE', '1')
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import jcommon as jc
from common import load_config, set_reproducible_seed
from data import FeatureStore, collate_windows, load_episodes, load_manifest
from engine import run_epoch
from models_j import build_model_j

STRIDES = (1, 2, 3, 4)
WINDOW, MIN_FRAMES, MAX_DT, SPEEDUP = 10, 3, 1.0, 0.5
EVAL_REPS = 4
ARCHS = ('single_frame', 'lstm', 'lstm_dt', 'cfc', 'cfc_pure', 'ltc', 'lstm_decay', 'dt_only')
OUTD = jc.OUT / 'posctrl'


def feasible(end):
    return [k for k in STRIDES if end >= (MIN_FRAMES - 1) * k]


class PosCtrl(Dataset):
    """mode='train': stride and class are redrawn on every access (seeded); otherwise a fixed set of draws."""

    def __init__(self, episodes, ids, store, *, train, seed=0, reps=EVAL_REPS, nominal=0.1084):
        self.episodes, self.store, self.train, self.nominal = episodes, store, train, nominal
        base = [(int(e), j) for e in ids for j in range(len(episodes[int(e)].frames)) if feasible(j)]
        if train:
            self.items = base
            self.rng = random.Random(jc.stable_seed('posctrl-train', seed))
        else:
            self.items = []
            for e, j in base:
                for r in range(reps):
                    rr = random.Random(jc.stable_seed('posctrl-eval', e, j, r))
                    self.items.append((e, j, rr.choice(feasible(j)), rr.randrange(2)))

    def __len__(self):
        return len(self.items)

    def window(self, e, j, k, c, probe='none'):
        idx = list(range(j, -1, -k))[:WINDOW][::-1]
        gaps = [k * self.nominal] * (len(idx) - 1)
        scale = SPEEDUP if (c == 1 and probe != 'unscaled') else 1.0
        d = [0.0] + [g * scale for g in gaps]
        if probe == 'dtconst':
            d = [0.0] + [self.nominal] * len(gaps)
        return idx, d

    def __getitem__(self, i):
        if self.train:
            e, j = self.items[i]
            k, c = self.rng.choice(feasible(j)), self.rng.randrange(2)
        else:
            e, j, k, c = self.items[i]
        idx, d = self.window(e, j, k, c)
        fr = self.episodes[e].frames
        return dict(features=self.store.get_many([fr[a].filename for a in idx]),
                    delta_t=torch.tensor(d, dtype=torch.float32), label=c, episode_id=e, end_frame_idx=j,
                    original_length=len(idx), dropped_count=0)


class Probed(Dataset):
    def __init__(self, ds, probe):
        self.ds, self.probe = ds, probe

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        e, j, k, c = self.ds.items[i]
        idx, d = self.ds.window(e, j, k, c, self.probe)
        fr = self.ds.episodes[e].frames
        return dict(features=self.ds.store.get_many([fr[a].filename for a in idx]),
                    delta_t=torch.tensor(d, dtype=torch.float32), label=c, episode_id=e, end_frame_idx=j,
                    original_length=len(idx), dropped_count=0)


@torch.inference_mode()
def predict(model, ds, bs=512):
    model.eval()
    out = []
    for b in DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate_windows):
        out.append(torch.softmax(model(b['features'], b['delta_t'], b['lengths']).float(), 1)[:, 1])
    return torch.cat(out).numpy()


def setup():
    cfg = load_config(str(jc.CONFIG))
    episodes = load_episodes(jc.LABELS_CSV, jc.TIMESTAMP_FORMAT)
    man = load_manifest(jc.SPLIT)
    store = FeatureStore(jc.CLEAN_CACHE, 2560)
    return cfg, episodes, man, store


def train(arch, seed, epochs=None, device='cpu'):
    OUTD.mkdir(parents=True, exist_ok=True)
    out = OUTD / f'{arch}_seed{seed}.json'
    if out.exists():
        print('exists, skip', out)
        return
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg, episodes, man, store = setup()
    tr = cfg['training']
    epochs = epochs or int(tr['epochs'])
    st = man['train_delta_t_seconds']
    nominal = float(st['mean'])
    set_reproducible_seed(seed, True)
    trn = PosCtrl(episodes, man['splits']['train'], store, train=True, seed=seed, nominal=nominal)
    val = PosCtrl(episodes, man['splits']['val'], store, train=False, nominal=nominal)
    tst = PosCtrl(episodes, man['splits']['test'], store, train=False, nominal=nominal)
    gen = torch.Generator().manual_seed(seed)
    tl = DataLoader(trn, batch_size=int(tr['batch_size']), shuffle=True, collate_fn=collate_windows, generator=gen)
    vl = DataLoader(val, batch_size=int(tr['batch_size']), shuffle=False, collate_fn=collate_windows)
    dev = torch.device(device)
    if dev.type != 'cpu':  # deterministic CUDA kernels; used for LTC only (see train_j.py --device)
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
    model = build_model_j(arch, input_size=2560, model_config=cfg['model'], delta_t_mean=nominal,
                          delta_t_std=float(st['std'])).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tr['learning_rate']), weight_decay=float(tr['weight_decay']))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(tr['eta_min']))
    crit = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cpu', enabled=False)
    best, best_state, t0 = (-1.0, float('inf'), 0), None, time.time()
    for ep in range(1, epochs + 1):
        run_epoch(model, tl, crit, dev, optimizer=opt, scaler=scaler,
                  gradient_clip=float(tr['gradient_clip']))
        vm = run_epoch(model, vl, crit, dev)
        sch.step()
        if vm['accuracy'] > best[0] or (vm['accuracy'] == best[0] and vm['loss'] < best[1]):
            best = (vm['accuracy'], vm['loss'], ep)
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if dev.type != 'cpu':
        best_state = {k: v.cpu() for k, v in best_state.items()}
        model.cpu()
    model.load_state_dict(best_state)
    y = np.array([it[3] for it in tst.items])
    k = np.array([it[2] for it in tst.items])
    p = predict(model, tst)
    res = dict(arch=arch, seed=seed, best_epoch=best[2], val_acc=best[0], seconds=time.time() - t0,
               n_test=len(y), params=sum(q.numel() for q in model.parameters()))
    pred = (p >= 0.5).astype(int)
    res['test_acc'] = float((pred == y).mean())
    res['test_acc_by_stride'] = {int(s): float((pred[k == s] == y[k == s]).mean()) for s in STRIDES if (k == s).any()}
    res['test_acc_by_class'] = {int(c): float((pred[y == c] == c).mean()) for c in (0, 1)}
    for probe in ('dtconst', 'unscaled'):
        q = predict(model, Probed(tst, probe))
        qp = (q >= 0.5).astype(int)
        res[f'probe_{probe}_acc'] = float((qp == y).mean())
        res[f'probe_{probe}_flip'] = float((qp != pred).mean())
        res[f'probe_{probe}_mean_abs_dp'] = float(np.abs(q - p).mean())
    torch.save(dict(arch=arch, seed=seed, model_state=best_state, nominal_dt=nominal, delta_t_stats=st,
                    model_config=cfg['model']), OUTD / f'{arch}_seed{seed}.pt')
    json.dump(res, open(out, 'w'), indent=1)
    print(arch, seed, 'test %.3f' % res['test_acc'], 'dtconst %.3f' % res['probe_dtconst_acc'],
          f"{res['seconds']:.0f}s")


def ceiling():
    """Empirical Δt-only ceiling: gradient boosting on summary statistics of the Δt sequence (no image)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    OUTD.mkdir(parents=True, exist_ok=True)
    cfg, episodes, man, store = setup()
    nominal = float(man['train_delta_t_seconds']['mean'])

    def table(split, reps):
        ds = PosCtrl(episodes, man['splits'][split], store, train=False, reps=reps, nominal=nominal)
        X, y = [], []
        for e, j, k, c in ds.items:
            _, d = ds.window(e, j, k, c)
            g = np.array(d[1:])
            X.append([len(g), g.mean(), g.std(), g.min(), g.max(), np.median(g)])
            y.append(c)
        return np.array(X), np.array(y)

    # training draws use a different stream than the evaluation draws (reps beyond EVAL_REPS)
    Xtr, ytr = table('train', 16)
    Xte, yte = table('test', EVAL_REPS)
    clf = HistGradientBoostingClassifier(random_state=0, max_iter=300).fit(Xtr, ytr)
    acc = float((clf.predict(Xte) == yte).mean())
    json.dump(dict(dt_only_ceiling_hgb=acc, image_only_ceiling=0.5, n_train=len(ytr), n_test=len(yte)),
              open(OUTD / 'dt_only_ceiling.json', 'w'), indent=1)
    print('Δt-only ceiling (HGB on Δt summary):', round(acc, 4))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train', 'ceiling'])
    ap.add_argument('--arch', choices=ARCHS)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    if a.cmd == 'train':
        train(a.arch, a.seed, a.epochs, a.device)
    else:
        ceiling()
