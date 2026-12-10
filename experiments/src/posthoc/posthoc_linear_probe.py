"""Post hoc diagnostic (not pre-specified): per-frame linear probes for each encoder.
sim->real: logistic regression trained on sim TRAIN frames, tested on real decision frames (transfer).
real->real: leave-one-flight-block-out CV on real frames (is the L/R information linearly present in real features?)."""
import sys, json
import numpy as np, torch
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import jcommon as jc
from data import FeatureStore, load_episodes, load_manifest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
real = torch.load(jc.REAL_CACHE, map_location='cpu', weights_only=False)['sequences']
y_real = np.concatenate([[s['label']] * len(s['opps']) for s in real])
blk = np.concatenate([[s['flown_seed']] * len(s['opps']) for s in real])
episodes = load_episodes(jc.LABELS_CSV, jc.TIMESTAMP_FORMAT); man = load_manifest(jc.SPLIT)
LAB = {'left': 0, 'right': 1}
tr_names = [f.filename for e in man['splits']['train'] for f in episodes[int(e)].frames]
y_sim = np.array([LAB[episodes[int(e)].label] for e in man['splits']['train'] for f in episodes[int(e)].frames])
def probe(Xs, Xr):
    sc = StandardScaler().fit(Xs)
    clf = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(Xs), y_sim)
    s2r = (clf.predict(sc.transform(Xr)) == y_real).mean()
    accs = []
    for b in np.unique(blk):
        tr, te = blk != b, blk == b
        sc2 = StandardScaler().fit(Xr[tr])
        c2 = LogisticRegression(C=0.1, max_iter=3000).fit(sc2.transform(Xr[tr]), y_real[tr])
        accs.append((c2.predict(sc2.transform(Xr[te])) == y_real[te]).mean())
    return s2r, float(np.mean(accs))
out = {}
for enc in ['mobilenetv2', 'resnet18', 'resnet50', 'dinov2_s14', 'dinov2_b14', 'clip_b16']:
    if enc == 'mobilenetv2':
        Xs = FeatureStore(jc.CLEAN_CACHE, None).get_many(tr_names).numpy()
        Xr = torch.cat([s['features'].float() for s in real]).numpy()
    else:
        d = jc.XFEAT_DIR if (jc.XFEAT_DIR / f'sim_{enc}.pt').exists() else jc.FEAT_DIR
        Xs = FeatureStore(d / f'sim_{enc}.pt', None).get_many(tr_names).numpy()
        Xr = torch.load(d / f'real_{enc}.pt', weights_only=False)['features'].float().numpy()
    s2r, r2r = probe(Xs, Xr)
    out[enc] = dict(sim_to_real=float(s2r), real_cv=r2r, dim=int(Xs.shape[1]))
    print(f'{enc:12s} dim {Xs.shape[1]:5d}  sim->real {100*s2r:5.1f}%   real->real (leave-one-block-out) {100*r2r:5.1f}%', flush=True)
dst = jc.J / 'results' / 'posthoc' / 'posthoc_linear_probe.json'
dst.parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(dst, 'w'), indent=1)
