"""Same training as the baseline variants but on other frozen encoders; evaluates clean sim-test and real-image
accuracy in-process (sequence-macro).

E6 (first round, post hoc): ResNet-18/50, seeds 100-104 -> artifacts/encoder/*.json (default arguments).
X5 (second round, pre-registered): --x5 adds the four real-image stress conditions of xeval.X5_CONDS and writes
<OUT>/x5/*.json; encoders resnet18, resnet50, dinov2_s14, dinov2_b14, clip_b16 (features from extract_fm.py).
"""
import argparse
import json
import os

os.environ.setdefault('TQDM_DISABLE', '1')
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import jcommon as jc
from xeval import eval_conditions
from common import load_config, set_reproducible_seed
from data import FeatureStore, collate_windows, load_episodes, load_manifest
from engine import run_epoch
from models import build_model
from train_j import JWindows
from train_fewshot import evaluate

OUT = jc.ART / 'encoder'
OUT.mkdir(exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--encoder', required=True)
    ap.add_argument('--arch', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--x5', action='store_true')
    a = ap.parse_args()
    od = (jc.OUT / 'x5') if a.x5 else OUT
    od.mkdir(parents=True, exist_ok=True)
    out = od / f'{a.encoder}_{a.arch}_seed{a.seed}.json'
    if out.exists():
        return
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = load_config(str(jc.CONFIG))
    tr = cfg['training']
    set_reproducible_seed(a.seed, True)
    episodes = load_episodes(jc.LABELS_CSV, jc.TIMESTAMP_FORMAT)
    man = load_manifest(jc.SPLIT)
    fdir = jc.XFEAT_DIR if (jc.XFEAT_DIR / f'sim_{a.encoder}.pt').exists() else jc.FEAT_DIR
    store = FeatureStore(fdir / f'sim_{a.encoder}.pt')
    dim = store.features.shape[1]
    st = man['train_delta_t_seconds']
    nominal = float(st['mean'])
    trn = JWindows(episodes, man['splits']['train'], store, nominal=nominal, seed=a.seed)
    val = JWindows(episodes, man['splits']['val'], store, nominal=nominal)
    gen = torch.Generator().manual_seed(a.seed)
    tl = DataLoader(trn, batch_size=int(tr['batch_size']), shuffle=True, collate_fn=collate_windows, generator=gen)
    vl = DataLoader(val, batch_size=int(tr['batch_size']), shuffle=False, collate_fn=collate_windows)
    model = build_model(a.arch, input_size=dim, model_config=cfg['model'], delta_t_mean=nominal,
                        delta_t_std=float(st['std']))
    opt = torch.optim.AdamW(model.parameters(), lr=float(tr['learning_rate']), weight_decay=float(tr['weight_decay']))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(os.environ.get('FS_EPOCHS', tr['epochs'])),
                                                     eta_min=float(tr['eta_min']))
    crit = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cpu', enabled=False)
    best, best_state = (-1.0, float('inf')), None
    for _ in range(int(os.environ.get('FS_EPOCHS', tr['epochs']))):
        run_epoch(model, tl, crit, torch.device('cpu'), optimizer=opt, scaler=scaler,
                  gradient_clip=float(tr['gradient_clip']))
        vm = run_epoch(model, vl, crit, torch.device('cpu'))
        sch.step()
        if vm['episode_macro_accuracy'] > best[0] or (vm['episode_macro_accuracy'] == best[0] and vm['loss'] < best[1]):
            best = (vm['episode_macro_accuracy'], vm['loss'])
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    # real sequences with this encoder's features
    real = torch.load(jc.REAL_CACHE, weights_only=False)['sequences']
    rf = torch.load(fdir / f'real_{a.encoder}.pt', weights_only=False)
    off = 0
    for s, n in zip(real, rf['lengths']):
        s['features'] = rf['features'][off:off + n]
        off += n
    real_rows = evaluate(model, real)
    # sim test episodes, clean, same metric definition
    sim_seqs = []
    for e in man['splits']['test']:
        fr = episodes[int(e)].frames
        t0 = fr[0].timestamp
        sim_seqs.append(dict(trial=f'sim_{e}', scene=episodes[int(e)].label, label=0 if episodes[int(e)].label == 'left' else 1,
                             stamps=[(f.timestamp - t0).total_seconds() for f in fr],
                             features=store.get_many([f.filename for f in fr])))
    sim_rows = evaluate(model, sim_seqs)
    res = dict(encoder=a.encoder, arch=a.arch, seed=a.seed, val=best[0], feature_dim=dim,
               real_acc=float(np.mean([r['acc'] for r in real_rows])),
               sim_acc=float(np.mean([r['acc'] for r in sim_rows])), real_rows=real_rows)
    if a.x5:
        res['stress_rows'] = eval_conditions(model, real)
    json.dump(res, open(out, 'w'))
    print(a.encoder, a.arch, a.seed, 'sim %.3f real %.3f' % (np.mean([r['acc'] for r in sim_rows]),
                                                          np.mean([r['acc'] for r in real_rows])))


if __name__ == '__main__':
    main()
