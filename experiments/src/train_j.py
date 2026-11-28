"""Train one journal variant (see jcommon.VARIANTS) with the thesis v2 settings on the fixed split.

Differences from v2/src/train.py are only the optional variant transforms:
  dt_mode='const'  : delta_t -> [0, nominal, nominal, ...] in training and validation (and later in testing)
  temporal_aug     : 50% of training windows drop past frames iid with rate U(0.1, 0.5); the window is
                     the last 10 kept frames (runtime semantics) and delta_t is the true time gap
  appearance_aug   : each training window uses the clean features or one of K episode-consistent
                     augmented copies, chosen uniformly
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

os.environ.setdefault('TQDM_DISABLE', '1')
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import jcommon as jc
from common import load_config, set_reproducible_seed, sha256_file
from data import FeatureStore, collate_windows, load_episodes, load_manifest, validate_manifest, LABEL_MAP
from engine import run_epoch
from models import parameter_counts
from models_j import build_model_j as build_model

WINDOW = 10
MAX_DT = 1.0


class JWindows(Dataset):
    def __init__(self, episodes, ids, store, *, nominal, dt_mode='real', ta=False, aug=None, seed=0):
        self.episodes, self.store, self.nominal, self.dt_mode, self.ta = episodes, store, nominal, dt_mode, ta
        self.aug = aug  # (features[K,N,D], name->row) or None
        self.rng = random.Random(jc.stable_seed('train-aug', seed))
        self.windows = [(e, j) for e in ids for j in range(len(episodes[e].frames))]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        e, end = self.windows[i]
        frames = self.episodes[e].frames
        if self.ta and self.rng.random() < 0.5:
            r = self.rng.uniform(0.1, 0.5)
            kept = [j for j in range(end) if self.rng.random() >= r] + [end]
        else:
            kept = list(range(end + 1))
        kept = kept[-WINDOW:]
        names = [frames[j].filename for j in kept]
        k = self.rng.randrange(self.aug[0].shape[0] + 1) if self.aug is not None else 0
        if k == 0:
            feats = self.store.get_many(names)
        else:
            feats = self.aug[0][k - 1][[self.aug[1][n] for n in names]].to(torch.float32)
        if self.dt_mode == 'const':
            dts = [0.0] + [self.nominal] * (len(kept) - 1)
        else:
            dts = [0.0] + [min((frames[kept[a]].timestamp - frames[kept[a - 1]].timestamp).total_seconds(), MAX_DT)
                           for a in range(1, len(kept))]
        return dict(features=feats, delta_t=torch.tensor(dts, dtype=torch.float32),
                    label=LABEL_MAP[self.episodes[e].label], episode_id=e, end_frame_idx=frames[end].frame_idx,
                    original_length=len(kept), dropped_count=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True, choices=list(jc.VARIANTS))
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--device', default='cpu', help='cpu (default, as the first round) or cuda:N; used for LTC only, '
                    'whose many (batch x 128 x 128) element-wise ODE steps are memory-bound on a fully loaded CPU')
    args = ap.parse_args()
    if args.device != 'cpu':  # deterministic CUDA kernels (cuBLAS needs the workspace setting before initialisation)
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    arch, dt_mode, ta, aa = jc.VARIANTS[args.variant]
    out_dir = jc.CKPT_DIR / jc.variant_dirname(args.variant, args.seed)
    if (out_dir / 'best.pt').exists():
        print('exists, skip', out_dir)
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(str(jc.CONFIG))
    tr = cfg['training']
    epochs = args.epochs or int(tr['epochs'])
    set_reproducible_seed(args.seed, True)
    device = torch.device(args.device)
    episodes = load_episodes(jc.LABELS_CSV, jc.TIMESTAMP_FORMAT)
    manifest = load_manifest(jc.SPLIT)
    validate_manifest(manifest, jc.LABELS_CSV, episodes)
    store = FeatureStore(jc.CLEAN_CACHE, 2560)
    dt_stats = manifest['train_delta_t_seconds']
    nominal = float(dt_stats['mean'])
    aug = None
    if aa:
        payload = torch.load(jc.AUG_CACHE, map_location='cpu', weights_only=False)
        aug = (payload['features'], {n: i for i, n in enumerate(payload['filenames'])})
    train_ds = JWindows(episodes, manifest['splits']['train'], store, nominal=nominal, dt_mode=dt_mode,
                        ta=ta, aug=aug, seed=args.seed)
    val_ds = JWindows(episodes, manifest['splits']['val'], store, nominal=nominal, dt_mode=dt_mode)
    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=int(tr['batch_size']), shuffle=True, num_workers=0,
                              collate_fn=collate_windows, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=int(tr['batch_size']), shuffle=False, num_workers=0,
                            collate_fn=collate_windows)
    model = build_model(arch, input_size=2560, model_config=cfg['model'],
                        delta_t_mean=nominal, delta_t_std=float(dt_stats['std'])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tr['learning_rate']), weight_decay=float(tr['weight_decay']))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(tr['eta_min']))
    crit = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cpu', enabled=False)
    best = (-1.0, float('inf'), 0)
    t0 = time.time()
    log = open(out_dir / 'metrics.jsonl', 'w')
    for epoch in range(1, epochs + 1):
        trm = run_epoch(model, train_loader, crit, device, optimizer=opt, scaler=scaler,
                        gradient_clip=float(tr['gradient_clip']), description='train')
        vm = run_epoch(model, val_loader, crit, device, description='val')
        sched.step()
        log.write(json.dumps(dict(epoch=epoch, train=trm, val=vm)) + '\n')
        log.flush()
        acc = vm['episode_macro_accuracy']
        if acc > best[0] or (acc == best[0] and vm['loss'] < best[1]):
            best = (acc, vm['loss'], epoch)
            torch.save(dict(schema_version=2, run_id=out_dir.name, model_name=arch, variant=args.variant,
                            dt_mode=dt_mode, temporal_aug=ta, appearance_aug=aa, model_state=model.state_dict() if device.type == 'cpu' else
                            {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            epoch=epoch, val_metrics=vm, input_size=2560, model_config=cfg['model'],
                            delta_t_stats=dt_stats, nominal_dt=nominal, parameter_counts=parameter_counts(model),
                            training_seed=args.seed, split_seed=int(manifest['seed']),
                            split_manifest_sha256=sha256_file(jc.SPLIT)), out_dir / 'best.pt.tmp')
            os.replace(out_dir / 'best.pt.tmp', out_dir / 'best.pt.partial')
    os.replace(out_dir / 'best.pt.partial', out_dir / 'best.pt')
    json.dump(dict(variant=args.variant, seed=args.seed, best_epoch=best[2], best_val_macro=best[0],
                   best_val_loss=best[1], seconds=time.time() - t0), open(out_dir / 'summary.json', 'w'))
    print(args.variant, args.seed, 'best epoch', best[2], 'val', round(best[0], 4), f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
