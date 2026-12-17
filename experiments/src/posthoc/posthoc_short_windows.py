"""Post hoc (not pre-specified) checks for the final manuscript.

windows  accuracy on the real decisions with a full ten-frame window (L = 10) and on those with a shorter one (L < 10,
         the first nine decisions of each sequence) for SF, WM-SF, CfC-pure and LTC, from the stored decisions of the
         diagnostic round; differences with the hierarchical bootstrap of analyze_x (seeds per arm, sequences paired).
ops      element-wise multiplications and divisions of each policy head per decision with a full ten-frame window,
         which torch.utils.flop_counter does not count (g_cost.py); counted on the dispatched operators.

Output: results/posthoc/posthoc_short_windows.json
Run:    PYTHONPATH=../.pylib python posthoc/posthoc_short_windows.py   (from experiments/src, CPU only)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze_g as G  # noqa: E402
import analyze_x as AX  # noqa: E402
import jcommon as jc  # noqa: E402
from models_j import build_model_j  # noqa: E402

MODELS = ['sf', 'sf_win10', 'cfc_pure', 'ltc']
PAIRS = [('cfc_pure', 'ltc'), ('cfc_pure', 'sf_win10'), ('ltc', 'sf_win10'), ('cfc_pure', 'sf'), ('ltc', 'sf')]


def windows():
    AX.RNG = np.random.default_rng(20261217)
    dom = G.Dom('real')
    out = {}
    for name, mask in [('all', np.ones(len(dom.L), bool)), ('full', dom.L == 10), ('short', dom.L < 10)]:
        M = {v: pd.DataFrame(G.acc_mat(dom, lambda s, v=v: G.getp(v, s, 'real_I'), mask)) for v in MODELS}
        r = dict(n_decisions=int(mask.sum()), n_sequences=len(set(dom.sid[mask])), acc={}, diff={})
        for v in MODELS:
            b = AX.boot_means(M[v].values)
            r['acc'][v] = [100 * float(x) for x in (M[v].values.mean(), *np.percentile(b, [2.5, 97.5]))]
        for a, c in PAIRS:
            est, d = AX.boot_diff_dist(M[a], M[c])
            r['diff'][f'{a} - {c}'] = [100 * float(x) for x in (est, *np.percentile(d, [2.5, 97.5]))]
        out[name] = r
    return out


class ElementOps(TorchDispatchMode):
    """Number of output elements of the dispatched element-wise operators, by operator."""
    KEEP = ('mul', 'div', 'add', 'sub', 'sigmoid', 'tanh', 'exp', 'softplus', 'neg', 'abs', 'sum', 'reciprocal')

    def __init__(self):
        super().__init__()
        self.n = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        res = func(*args, **(kwargs or {}))
        op = func.overloadpacket.__name__.rstrip('_')
        if op in self.KEEP and isinstance(res, torch.Tensor):
            size = args[0].numel() if op == 'sum' else res.numel()
            self.n[op] = self.n.get(op, 0) + size
        return res


def ops(T=10):
    out = {}
    for v in ['sf', 'lstm', 'lstm_dt', 'cfc', 'cfc_pure', 'ltc', 'lstm_decay']:
        ck = torch.load(jc.ART / 'checkpoints' / jc.variant_dirname(v, 100) / 'best.pt', map_location='cpu',
                        weights_only=False)
        st = ck['delta_t_stats']
        net = build_model_j(ck['model_name'], input_size=int(ck['input_size']), model_config=ck['model_config'],
                            delta_t_mean=float(st['mean']), delta_t_std=float(st['std']))
        net.load_state_dict(ck['model_state'])
        net.eval()
        feats = torch.randn(1, T, int(ck['input_size']))
        dt = torch.full((1, T), float(st['mean']))
        dt[:, 0] = 0.0
        with torch.no_grad(), ElementOps() as m:
            net(feats, dt, torch.tensor([T]))
        out[v] = dict(mul_div=m.n.get('mul', 0) + m.n.get('div', 0), by_operator=m.n)
    return out


if __name__ == '__main__':
    res = dict(windows=windows(), elementwise_per_decision=ops())
    dest = jc.J / 'results' / 'posthoc' / 'posthoc_short_windows.json'
    dest.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
