"""Post hoc (not pre-specified): does averaging the single-frame model's p(left) over the same 10-frame window
reproduce the real-image gain of the leaky-integrator cells? Real decision windows as in train_fewshot.RealWindows."""
import sys, json
import numpy as np, torch
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import jcommon as jc
from data import collate_windows
from models_j import build_model_j
from train_fewshot import RealWindows
torch.set_num_threads(4)
real = torch.load(jc.REAL_CACHE, map_location='cpu', weights_only=False)['sequences']
for s in real:
    s['features'] = s['features'].float()
batches = []
for s in real:
    ds = RealWindows([s]); batches.append((s, collate_windows([ds[i] for i in range(len(ds))])))

def load(v, seed):
    ck = torch.load(jc.CKPT_DIR / f'{v}_seed{seed}' / 'best.pt', map_location='cpu', weights_only=False)
    m = build_model_j(ck['model_name'], input_size=ck['input_size'], model_config=ck['model_config'],
                      delta_t_mean=float(ck['delta_t_stats']['mean']), delta_t_std=float(ck['delta_t_stats']['std']))
    m.load_state_dict(ck['model_state']); return m.eval()

out = {}
with torch.inference_mode():
    for v in ['sf', 'cfc', 'cfc_pure', 'ltc', 'lstm_dt']:
        accs = {'last': [], 'mean10': []}
        for seed in jc.X_SEEDS:
            m = load(v, seed)
            a_last, a_mean = [], []
            for s, b in batches:
                p = torch.softmax(m(b['features'], b['delta_t'], b['lengths']).float(), 1)[:, 0].numpy()
                a_last.append(((p < 0.5).astype(int) == s['label']).mean())
                if v == 'sf':
                    B, T, D = b['features'].shape
                    f = b['features'].reshape(B * T, 1, D)
                    pf = torch.softmax(m(f, torch.zeros(B * T, 1), torch.ones(B * T, dtype=torch.long)).float(), 1)[:, 0]
                    pf = pf.reshape(B, T)
                    mask = (torch.arange(T)[None, :] < b['lengths'][:, None]).float()
                    # windows are left-aligned by collate (valid frames first); mean over valid frames
                    pm = ((pf * mask).sum(1) / mask.sum(1)).numpy()
                    a_mean.append(((pm < 0.5).astype(int) == s['label']).mean())
            accs['last'].append(float(np.mean(a_last)))
            if a_mean:
                accs['mean10'].append(float(np.mean(a_mean)))
        out[v] = accs
        msg = f"{v:9s} last-window model: {100*np.mean(accs['last']):.1f} ± {100*np.std(accs['last']):.1f}"
        if accs['mean10']:
            msg += f" | single-frame p averaged over the window: {100*np.mean(accs['mean10']):.1f} ± {100*np.std(accs['mean10']):.1f}"
        print(msg, flush=True)
dst = jc.J / 'results' / 'posthoc' / 'posthoc_window_avg.json'
dst.parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(dst, 'w'))
