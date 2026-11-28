"""X6: how many recorded real sequences does replay screening need? (analysis of existing evaluations only)

For the 16 flown checkpoints (stress-eval pickles orig_*), each draw takes a common L/R-balanced subset S of k
real sequences; a checkpoint's replay score is its clean decision accuracy on S without its own flights. Per
draw: Spearman rho(score, real success over its 8 flights) across the 16 checkpoints, and whether the top replay
checkpoint is among the real top-4 (success >= the 4th highest value; ties included, chance level computed the
same way). k = 2, 4, 8, 16, 32, 64, 128 (2,000 draws each; 128 = all, one draw). Scenario 'one session': S = all
sequences recorded on one date.

Usage: python replay_budget.py [n_draws]   -> <results>/x6_budget.csv, x6_sessions.csv
"""
import glob
import sys

import numpy as np
import pandas as pd
import torch
from scipy import stats

import jcommon as jc

KS = [2, 4, 8, 16, 32, 64, 128]
RES = (jc.OUT if jc.OUT != jc.ART else jc.J / 'results')


def load():
    rows = []
    for f in glob.glob(str(jc.EVAL_DIR / 'orig_*.pkl')) or glob.glob(str(jc.ART / 'eval/orig_*.pkl')):
        d = pd.read_pickle(f)
        d = d[(d.domain == 'real') & (d.cond == 'clean')]
        rows.append(d[['variant', 'seed', 'seq', 'scene', 'acc']])
    acc = pd.concat(rows)
    acc['ckpt'] = acc.variant.str[5:] + '_' + acc.seed.astype(str)
    A = acc.pivot_table(index='ckpt', columns='seq', values='acc')
    px = pd.read_csv(jc.J / 'results/rq4_proxy.csv')
    px['ckpt'] = px.model + '_' + px.seed.astype(str)
    px = px.set_index('ckpt').loc[A.index]
    own = pd.DataFrame(False, index=A.index, columns=A.columns)
    for c in A.index:
        m, s = c.rsplit('_', 1)
        own.loc[c, [q for q in A.columns if q.endswith(f'__seed{s}__{m}')]] = True
    meta = {s['trial']: s for s in torch.load(jc.REAL_CACHE, weights_only=False)['sequences']}
    return A, own, px, meta


def draw_stats(A, own, y, cols, top_thr):
    M = A[cols].where(~own[cols])
    score = M.mean(1)
    if score.isna().any() or score.nunique() < 2:
        return np.nan, np.nan
    rho = stats.spearmanr(score, y)[0]
    best = score[score == score.max()].index
    return rho, float(np.mean(y[best] >= top_thr))


def main():
    n_draws = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    A, own, px, meta = load()
    y = px.real_success
    top_thr = np.sort(y.values)[-4]
    chance_top4 = float(np.mean(y.values >= top_thr))
    rho_simcl = stats.spearmanr(px.sim_cl_success, y)[0]
    L = [c for c in A.columns if meta[c]['scene'] == 'L']
    R = [c for c in A.columns if meta[c]['scene'] == 'R']
    rng = np.random.default_rng(20261119)
    out = []
    for k in KS:
        nd = 1 if k >= len(A.columns) else n_draws
        res = []
        for _ in range(nd):
            cols = list(rng.choice(L, k // 2, replace=False)) + list(rng.choice(R, k // 2, replace=False))
            res.append(draw_stats(A, own, y, cols, top_thr))
        r = np.array(res, float)
        ok = ~np.isnan(r[:, 0])
        out.append(dict(k=k, draws=int(ok.sum()), rho_median=np.median(r[ok, 0]),
                        rho_p2_5=np.percentile(r[ok, 0], 2.5), rho_p97_5=np.percentile(r[ok, 0], 97.5),
                        share_rho_gt_simcl=float(np.mean(r[ok, 0] > rho_simcl)), p_top1_in_top4=float(np.mean(r[ok, 1])),
                        chance_top4=chance_top4, rho_sim_closed_loop=rho_simcl))
    t = pd.DataFrame(out)
    RES.mkdir(parents=True, exist_ok=True)
    t.to_csv(RES / 'x6_budget.csv', index=False)
    ses = []
    for date in sorted({meta[c]['date'] for c in A.columns}):
        cols = [c for c in A.columns if meta[c]['date'] == date]
        rho, top = draw_stats(A, own, y, cols, top_thr)
        ses.append(dict(date=date, n_seq=len(cols), n_L=sum(meta[c]['scene'] == 'L' for c in cols), rho=rho,
                        top1_in_top4=top))
    pd.DataFrame(ses).to_csv(RES / 'x6_sessions.csv', index=False)
    print(t.round(3).to_string(index=False))
    print(pd.DataFrame(ses).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
