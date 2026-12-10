"""EXPLORATORY (post hoc, added after the results of the pre-specified analyses): sim + N labelled real sequences.

Leave-one-flight-block-out: the 128 real sequences form 4 blocks by flown seed (42..45, ~one session each).
Training = sim train windows + windows of N real sequences drawn (balanced L/R, nested in N for a seed) from the
other three blocks, replicated so that real windows are about one third of an epoch. Model selection on the sim
validation split as before (no real data used for selection). Test = the 32 held-out sequences, clean.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault('TQDM_DISABLE', '1')
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

import jcommon as jc
from common import load_config, set_reproducible_seed
from data import FeatureStore, collate_windows, load_episodes, load_manifest
from engine import run_epoch
from models import build_model
from train_j import JWindows

OUT = jc.ART / 'fewshot'
OUT.mkdir(exist_ok=True)


def load_encoder(encoder, real):
    """Sim feature store and real sequences (features replaced in place) for an encoder. 'mobilenetv2' is the
    thesis cache (unchanged behaviour); other encoders use the X5 caches sim_<enc>.pt / real_<enc>.pt (F3)."""
    if encoder == 'mobilenetv2':
        return FeatureStore(jc.CLEAN_CACHE, 2560), real
    fdir = jc.XFEAT_DIR if (jc.XFEAT_DIR / f'sim_{encoder}.pt').exists() else jc.FEAT_DIR
    store = FeatureStore(fdir / f'sim_{encoder}.pt')
    rf = torch.load(fdir / f'real_{encoder}.pt', map_location='cpu', weights_only=False)
    off = 0
    for s, n in zip(real, rf['lengths']):
        assert n == len(s['opps'])
        s['features'] = rf['features'][off:off + n]
        off += n
    assert off == rf['features'].shape[0]
    return store, real


class RealWindows(Dataset):
    def __init__(self, seqs, reps=1):
        self.items = []
        for si, s in enumerate(seqs):
            t = np.asarray(s['stamps'], dtype=np.float64)
            for a in range(len(t)):
                self.items.append((si, a))
        self.seqs, self.base = seqs, len(self.items)
        self.items = self.items * reps

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        si, a = self.items[i]
        s = self.seqs[si]
        t = s['stamps']
        w = list(range(max(0, a - 9), a + 1))
        d = [0.0] + [min(t[w[b]] - t[w[b - 1]], 1.0) for b in range(1, len(w))]
        return dict(features=s['features'][w].float(), delta_t=torch.tensor(d, dtype=torch.float32), label=s['label'],
                    episode_id=100000 + si, end_frame_idx=a, original_length=len(w), dropped_count=0)


@torch.inference_mode()
def evaluate(model, seqs):
    model.eval()
    rows = []
    for s in seqs:
        ds = RealWindows([s])
        b = collate_windows([ds[i] for i in range(len(ds))])
        p = torch.softmax(model(b['features'], b['delta_t'], b['lengths']).float(), 1)[:, 0].numpy()
        c = ((p < 0.5).astype(int) == s['label']).astype(float)
        rows.append(dict(seq=s['trial'], scene=s['scene'], acc=c.mean(), first=c[0], majority=float(c.mean() > 0.5)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', required=True, choices=jc.BASE_MODELS)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--n_real', type=int, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out_dir', default=None, help='default artifacts/fewshot (E5); X4 uses <OUT>/x4/fewshot')
    ap.add_argument('--encoder', default='mobilenetv2', help='F3: dinov2_s14 (X5 features)')
    ap.add_argument('--save_model', default=None, help='F4: also save the selected model state to this path')
    a = ap.parse_args()
    od = OUT if a.out_dir is None else Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    out = od / f'{a.arch}_fold{a.fold}_n{a.n_real}_seed{a.seed}.json'
    if out.exists():
        return
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = load_config(str(jc.CONFIG))
    tr = cfg['training']
    set_reproducible_seed(a.seed, True)
    episodes = load_episodes(jc.LABELS_CSV, jc.TIMESTAMP_FORMAT)
    man = load_manifest(jc.SPLIT)
    real = torch.load(jc.REAL_CACHE, map_location='cpu', weights_only=False)['sequences']
    store, real = load_encoder(a.encoder, real)
    dim = store.features.shape[1]
    st = man['train_delta_t_seconds']
    test = [s for s in real if s['flown_seed'] == a.fold]
    pool = [s for s in real if s['flown_seed'] != a.fold]
    r = random.Random(jc.stable_seed('fewshot', a.fold, a.seed))
    L = [s for s in pool if s['scene'] == 'L']
    R = [s for s in pool if s['scene'] == 'R']
    r.shuffle(L)
    r.shuffle(R)
    chosen = L[:a.n_real // 2] + R[:a.n_real // 2]
    if a.n_real % 2:  # X4 adds N = 1: the extra sequence comes from a side drawn after the shuffles, so even N
        side = L if r.random() < 0.5 else R  # keep exactly the E5 selection
        chosen.append(side[a.n_real // 2])
    sim_train = JWindows(episodes, man['splits']['train'], store, nominal=float(st['mean']), seed=a.seed)
    parts = [sim_train]
    if chosen:
        base = len(RealWindows(chosen))
        reps = max(1, round(0.5 * len(sim_train) / base))
        parts.append(RealWindows(chosen, reps))
    train = ConcatDataset(parts)
    val = JWindows(episodes, man['splits']['val'], store, nominal=float(st['mean']))
    gen = torch.Generator().manual_seed(a.seed)
    tl = DataLoader(train, batch_size=int(tr['batch_size']), shuffle=True, collate_fn=collate_windows, generator=gen)
    vl = DataLoader(val, batch_size=int(tr['batch_size']), shuffle=False, collate_fn=collate_windows)
    model = build_model(a.arch, input_size=dim, model_config=cfg['model'], delta_t_mean=float(st['mean']),
                        delta_t_std=float(st['std']))
    opt = torch.optim.AdamW(model.parameters(), lr=float(tr['learning_rate']), weight_decay=float(tr['weight_decay']))
    epochs = int(os.environ.get("FS_EPOCHS", tr["epochs"]))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(tr['eta_min']))
    crit = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cpu', enabled=False)
    best, best_state = (-1.0, float('inf')), None
    for epoch in range(epochs):
        run_epoch(model, tl, crit, torch.device('cpu'), optimizer=opt, scaler=scaler,
                  gradient_clip=float(tr['gradient_clip']))
        vm = run_epoch(model, vl, crit, torch.device('cpu'))
        sch.step()
        if vm['episode_macro_accuracy'] > best[0] or (vm['episode_macro_accuracy'] == best[0] and vm['loss'] < best[1]):
            best = (vm['episode_macro_accuracy'], vm['loss'])
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    if a.save_model:
        Path(a.save_model).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state=best_state, input_size=dim, dt_mean=float(st['mean']), dt_std=float(st['std']),
                        arch=a.arch, encoder=a.encoder, fold=a.fold, n_real=a.n_real, seed=a.seed), a.save_model)
    rows = evaluate(model, test)
    json.dump(dict(arch=a.arch, encoder=a.encoder, fold=a.fold, n_real=a.n_real, seed=a.seed, chosen=[s['trial'] for s in chosen],
                   val=best[0], rows=rows), open(out, 'w'))
    print(a.arch, a.fold, a.n_real, a.seed, 'acc %.3f' % np.mean([x['acc'] for x in rows]))


if __name__ == '__main__':
    main()
