"""X4 label-free appearance adaptation (leave-one-flight-block-out, inductive: the held-out block's frames are
never used for adaptation). Unlabelled pool = decision frames of the other three flight blocks.

  base   --arch --seed           trains two fold-independent sim-only models and evaluates every fold:
           none   raw sim features                                    (reference, = few-shot N = 0)
           adabn  the 'none' model on real features re-encoded with BN statistics of the fold's pool
                  (extract_adabn.py must have run)
           fstd   per-domain standardisation: sim standardised with sim-train statistics for training,
                  real standardised with the fold's pool statistics for testing
  coral  --arch --fold --seed    CORAL (Sun et al. 2016): sim features re-coloured to the pool covariance,
                                 (x - mu_s) Cs^-1/2 Ct^1/2 + mu_t with C + (tr C / d) I shrinkage; trained per fold
  pseudo --arch --fold --seed    one round of sequence-level self-training: the 'none' model scores every pool
                                 sequence by its mean p(left) over all decisions; using the known balanced design
                                 (half L, half R scenes) the top 25 % are labelled L and the bottom 25 % R (class-
                                 balanced selection, as in CBST; a plain majority vote collapsed to one class in the
                                 smoke test), added with the pseudo-labels, replicated to one third of an epoch as
                                 in few-shot mixing; retrained from scratch

  adabn_sym --arch --seed        post hoc (2026-11-19) symmetric AdaBN: trained on sim features re-encoded with BN
                                 statistics of the sim training frames (sim_adabn.pt), tested on the fold's
                                 real_adabn features; the pre-registered 'adabn' keeps the ImageNet statistics on the
                                 sim side (asymmetric, see extract_adabn.py)

  none   --arch --seed           F3 (03_…사전고정.md §9): only the sim-only reference of 'base' (no adabn / fstd), used
                                 with --encoder dinov2_s14; F3 outputs go to <OUT>/x4_<encoder>/ instead of <OUT>/x4/

Model selection always on the sim validation split (no real labels anywhere). Outputs <OUT>/x4/<method>_<arch>_
fold<f>_seed<s>.json with per-sequence rows of the 32 held-out sequences (acc, first, majority).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('TQDM_DISABLE', '1')
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

import jcommon as jc
from common import load_config, set_reproducible_seed
from data import FeatureStore, collate_windows, load_episodes, load_manifest
from engine import run_epoch
from models import build_model
from train_fewshot import RealWindows, evaluate, load_encoder
from train_j import JWindows

OUTD = jc.OUT / 'x4'
MODELS = OUTD / 'models'


ENCODER = 'mobilenetv2'


def set_encoder(encoder):
    global ENCODER, OUTD, MODELS
    ENCODER = encoder
    if encoder != 'mobilenetv2':
        OUTD = jc.OUT / f'x4_{encoder}'
        MODELS = OUTD / 'models'


def load_all():
    cfg = load_config(str(jc.CONFIG))
    episodes = load_episodes(jc.LABELS_CSV, jc.TIMESTAMP_FORMAT)
    man = load_manifest(jc.SPLIT)
    real = torch.load(jc.REAL_CACHE, map_location='cpu', weights_only=False)['sequences']
    store, real = load_encoder(ENCODER, real)
    for s in real:
        s['features'] = s['features'].float()
    return cfg, episodes, man, store, real


def sim_train_matrix(episodes, man, store):
    names = [f.filename for e in man['splits']['train'] for f in episodes[int(e)].frames]
    return store.get_many(names).double()


def fit(arch, seed, cfg, episodes, man, store, real_train=None):
    tr = cfg['training']
    st = man['train_delta_t_seconds']
    set_reproducible_seed(seed, True)
    sim_train = JWindows(episodes, man['splits']['train'], store, nominal=float(st['mean']), seed=seed)
    parts = [sim_train]
    if real_train:
        base = len(RealWindows(real_train))
        parts.append(RealWindows(real_train, max(1, round(0.5 * len(sim_train) / base))))
    train = ConcatDataset(parts) if len(parts) > 1 else sim_train
    val = JWindows(episodes, man['splits']['val'], store, nominal=float(st['mean']))
    gen = torch.Generator().manual_seed(seed)
    tl = DataLoader(train, batch_size=int(tr['batch_size']), shuffle=True, collate_fn=collate_windows, generator=gen)
    vl = DataLoader(val, batch_size=int(tr['batch_size']), shuffle=False, collate_fn=collate_windows)
    model = build_model(arch, input_size=store.features.shape[1], model_config=cfg['model'],
                        delta_t_mean=float(st['mean']), delta_t_std=float(st['std']))
    opt = torch.optim.AdamW(model.parameters(), lr=float(tr['learning_rate']), weight_decay=float(tr['weight_decay']))
    epochs = int(os.environ.get('FS_EPOCHS', tr['epochs']))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(tr['eta_min']))
    crit = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cpu', enabled=False)
    best, best_state = (-1.0, float('inf')), None
    for _ in range(epochs):
        run_epoch(model, tl, crit, torch.device('cpu'), optimizer=opt, scaler=scaler,
                  gradient_clip=float(tr['gradient_clip']))
        vm = run_epoch(model, vl, crit, torch.device('cpu'))
        sch.step()
        if vm['episode_macro_accuracy'] > best[0] or (vm['episode_macro_accuracy'] == best[0] and vm['loss'] < best[1]):
            best = (vm['episode_macro_accuracy'], vm['loss'])
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best[0]


def with_features(seqs, feats):
    out, off = [], 0
    for s in seqs:
        n = len(s['opps'])
        out.append({**s, 'features': feats[off:off + n].float()})
        off += n
    return out


def split_fold(real, fold):
    return [s for s in real if s['flown_seed'] == fold], [s for s in real if s['flown_seed'] != fold]


def moments(X, floor_frac=0.1):
    mu, sd = X.mean(0), X.std(0)
    return mu, torch.clamp(sd, min=floor_frac * float(sd.median()))


def save(method, arch, fold, seed, rows, **extra):
    OUTD.mkdir(parents=True, exist_ok=True)
    json.dump(dict(method=method, arch=arch, encoder=ENCODER, fold=fold, seed=seed, rows=rows, **extra),
              open(OUTD / f'{method}_{arch}_fold{fold}_seed{seed}.json', 'w'))
    print(method, arch, fold, seed, 'held-out acc %.3f' % np.mean([r['acc'] for r in rows]), flush=True)


def cmd_base(arch, seed):
    cfg, episodes, man, store, real = load_all()
    MODELS.mkdir(parents=True, exist_ok=True)
    # none (+ adabn evaluation of the same model)
    path = MODELS / f'none_{arch}_seed{seed}.pt'
    if path.exists():
        st = torch.load(path, weights_only=False)
        model = build_model(arch, input_size=2560, model_config=cfg['model'],
                            delta_t_mean=st['dt_mean'], delta_t_std=st['dt_std'])
        model.load_state_dict(st['state'])
        val = st['val']
    else:
        model, val = fit(arch, seed, cfg, episodes, man, store)
        torch.save(dict(state=model.state_dict(), val=val, dt_mean=float(man['train_delta_t_seconds']['mean']),
                        dt_std=float(man['train_delta_t_seconds']['std'])), path)
    for fold in jc.ORIG_SEEDS:
        test, _ = split_fold(real, fold)
        save('none', arch, fold, seed, evaluate(model, test), val=val)
        ab = torch.load(jc.XFEAT_DIR / f'real_adabn_fold{fold}.pt', weights_only=False)
        test_ab, _ = split_fold(with_features(real, ab['features']), fold)
        save('adabn', arch, fold, seed, evaluate(model, test_ab), val=val)
    # fstd: standardised sim for training (fold-independent), fold-specific real statistics for testing
    Xs = sim_train_matrix(episodes, man, store)
    mu_s, sd_s = moments(Xs)
    st_store = FeatureStore(jc.CLEAN_CACHE, 2560)
    st_store.features = ((st_store.features.double() - mu_s) / sd_s).float()
    model, val = fit(arch, seed, cfg, episodes, man, st_store)
    for fold in jc.ORIG_SEEDS:
        test, pool = split_fold(real, fold)
        mu_r, sd_r = moments(torch.cat([s['features'] for s in pool]).double())
        test_std = [{**s, 'features': ((s['features'].double() - mu_r) / sd_r).float()} for s in test]
        save('fstd', arch, fold, seed, evaluate(model, test_std), val=val)


def cmd_none(arch, seed):
    cfg, episodes, man, store, real = load_all()
    MODELS.mkdir(parents=True, exist_ok=True)
    path = MODELS / f'none_{arch}_seed{seed}.pt'
    model, val = fit(arch, seed, cfg, episodes, man, store)
    for fold in jc.ORIG_SEEDS:
        test, _ = split_fold(real, fold)
        save('none', arch, fold, seed, evaluate(model, test), val=val)
    torch.save(dict(state=model.state_dict(), val=val, dt_mean=float(man['train_delta_t_seconds']['mean']),
                    dt_std=float(man['train_delta_t_seconds']['std']), input_size=store.features.shape[1]),
               str(path) + '.tmp')
    os.replace(str(path) + '.tmp', path)  # pseudo jobs wait for this file


def cmd_adabn_sym(arch, seed):
    cfg, episodes, man, store, real = load_all()
    model, val = fit(arch, seed, cfg, episodes, man, FeatureStore(jc.XFEAT_DIR / 'sim_adabn.pt', 2560))
    for fold in jc.ORIG_SEEDS:
        ab = torch.load(jc.XFEAT_DIR / f'real_adabn_fold{fold}.pt', weights_only=False)
        test_ab, _ = split_fold(with_features(real, ab['features']), fold)
        save('adabn_sym', arch, fold, seed, evaluate(model, test_ab), val=val)


def sqrtm_psd(C, inverse=False):
    w, V = torch.linalg.eigh(C)
    w = torch.clamp(w, min=1e-12)
    return (V * (w ** (-0.5 if inverse else 0.5))) @ V.T


def cmd_coral(arch, fold, seed):
    cfg, episodes, man, store, real = load_all()
    test, pool = split_fold(real, fold)
    Xs = sim_train_matrix(episodes, man, store)
    Xt = torch.cat([s['features'] for s in pool]).double()
    d = Xs.shape[1]

    def reg_cov(X):
        C = torch.cov(X.T)
        return C + (torch.trace(C) / d) * torch.eye(d, dtype=C.dtype)

    A = sqrtm_psd(reg_cov(Xs), inverse=True) @ sqrtm_psd(reg_cov(Xt))
    mu_s, mu_t = Xs.mean(0), Xt.mean(0)
    cs = FeatureStore(jc.CLEAN_CACHE, 2560)
    cs.features = ((cs.features.double() - mu_s) @ A + mu_t).float()
    model, val = fit(arch, seed, cfg, episodes, man, cs)
    save('coral', arch, fold, seed, evaluate(model, test), val=val)


@torch.inference_mode()
def seq_left_scores(model, seqs):
    model.eval()
    out = []
    for s in seqs:
        ds = RealWindows([s])
        b = collate_windows([ds[i] for i in range(len(ds))])
        out.append(float(torch.softmax(model(b['features'], b['delta_t'], b['lengths']).float(), 1)[:, 0].mean()))
    return np.array(out)


def cmd_pseudo(arch, fold, seed, save_model=None):
    cfg, episodes, man, store, real = load_all()
    test, pool = split_fold(real, fold)
    st = torch.load(MODELS / f'none_{arch}_seed{seed}.pt', weights_only=False)
    m0 = build_model(arch, input_size=store.features.shape[1], model_config=cfg['model'], delta_t_mean=st['dt_mean'],
                     delta_t_std=st['dt_std'])
    m0.load_state_dict(st['state'])
    score = seq_left_scores(m0, pool)
    order = np.argsort(-score, kind='stable')
    q = int(round(0.25 * len(pool)))
    labels = {int(i): 0 for i in order[:q]} | {int(i): 1 for i in order[-q:]}
    pseudo = [{**pool[i], 'label': c} for i, c in labels.items()]
    pl_acc = float(np.mean([c == pool[i]['label'] for i, c in labels.items()]))
    model, val = fit(arch, seed, cfg, episodes, man, store, real_train=pseudo)
    if save_model:  # F4: keep the retrained model (outputs then go to --out_root, not the X4 / F3 folders)
        os.makedirs(os.path.dirname(save_model), exist_ok=True)
        torch.save(dict(state=model.state_dict(), input_size=store.features.shape[1], dt_mean=st['dt_mean'],
                        dt_std=st['dt_std'], arch=arch, encoder=ENCODER, fold=fold, seed=seed), save_model)
    save('pseudo', arch, fold, seed, evaluate(model, test), val=val, n_pseudo=len(pseudo),
         n_pseudo_left=sum(p['label'] == 0 for p in pseudo), pseudo_label_acc=pl_acc)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['base', 'coral', 'pseudo', 'adabn_sym', 'none'])
    ap.add_argument('--arch', required=True, choices=jc.BASE_MODELS)
    ap.add_argument('--fold', type=int)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--encoder', default='mobilenetv2', help="F3: dinov2_s14 with 'none' and 'pseudo' only")
    ap.add_argument('--out_root', default=None, help='F4: write the result JSON here instead of the X4 / F3 folder')
    ap.add_argument('--save_model', default=None, help='F4 (pseudo only): save the retrained model to this path')
    a = ap.parse_args()
    if a.encoder != 'mobilenetv2' and a.cmd not in ('none', 'pseudo'):
        ap.error('other encoders: none / pseudo only')
    set_encoder(a.encoder)
    if a.out_root:
        OUTD = Path(a.out_root)  # models of the sim-only reference are still read from MODELS
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if a.cmd == 'base':
        cmd_base(a.arch, a.seed)
    elif a.cmd == 'none':
        cmd_none(a.arch, a.seed)
    elif a.cmd == 'adabn_sym':
        cmd_adabn_sym(a.arch, a.seed)
    elif a.cmd == 'coral':
        cmd_coral(a.arch, a.fold, a.seed)
    else:
        cmd_pseudo(a.arch, a.fold, a.seed, a.save_model)
