"""E1 analysis (docs/10_E1설계_사전고정.md §4-§6). Read-only on every input.

  python analyze_e1.py check   §4 checks -> results/e1_check.csv, artifacts/e1/checks_passed.json
  python analyze_e1.py main    §5 -> results/e1_contrasts.csv, e1_desc.csv, report_e1.md (refuses unless all checks passed)

Statistics follow the G round (docs/07 §9): analyze_x.boot_diff_dist / boot_means / summarise_dist / signflip_p,
analyze.perm_p and analyze.holm, decisions -> sequence mean -> sequence-equal -> seed mean. Both module RNGs
(analyze_x.RNG, analyze.RNG) are reset to default_rng(20261201) at the start of every block.
Inputs: G-round decisions and index (artifacts/g), E1 decisions (artifacts/e1), evaluation pickles (artifacts/eval).
Environment: E1_REPEAT_CKPT = path of an independently retrained sf_mlp seed-100 checkpoint (determinism check).
"""
from __future__ import annotations

import json
import os
import sys
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

import analyze as A0
import analyze_x as AX
import jcommon as jc
from analyze import holm
from analyze_g import TIE, Dom, acc_mat, ci, dec, judge, smooth

E1 = jc.ART / 'e1'
RES = jc.J / 'results'
SEEDS = list(range(100, 130))
RNG_SEED = 20261201
N_PARAMS = 164034
NAME = {'sf': 'SF', 'sf_mlp': 'SF-MLP', 'sf_win10': 'WM-SF', 'sf_mlp_win10': 'WM-SF-MLP', 'cfc_pure': 'CfC-pure',
        'ltc': 'LTC', 'cfc_pure_C2': 'CfC-pure C2', 'ltc_C2': 'LTC C2'}


def reset_rng():
    AX.RNG = np.random.default_rng(RNG_SEED)
    A0.RNG = np.random.default_rng(RNG_SEED)


@lru_cache(maxsize=None)
def e1dec(s):
    with np.load(E1 / 'decisions' / f'sf_mlp_seed{s}.npz') as f:
        return {k: f[k] for k in f.files}


def getter(model, dn):
    """p_left over the clean decisions of domain dn, per seed."""
    if model == 'sf_mlp':
        return lambda s: e1dec(s)[f'{dn}_I']
    if model == 'sf_mlp_win10':
        return lambda s: e1dec(s)[f'{dn}_W10']
    if model == 'sf_win10':
        assert dn == 'real'
        return lambda s: smooth(s)['real_W10']
    if model.endswith('_C2'):
        return lambda s, v=model[:-3]: dec(v, s)[f'{dn}_C2']
    return lambda s, v=model: dec(v, s)[f'{dn}_I']


def frame(dom, M):
    return pd.DataFrame(M, columns=dom.seqs, index=SEEDS)


# ---------------------------------------------------------------- §4 checks
def run_checks():
    rows = []

    def add(check, unit, value, criterion, ok):
        rows.append(dict(check=check, unit=unit, value=value, criterion=criterion, passed=bool(ok)))

    for s in (100, 101, 102):
        f = E1 / 'checks' / f'path_sf_seed{s}.json'
        c = json.load(open(f)) if f.exists() else dict(rows=0, rows_identical=-1)
        add('evaluation path reproduces sf pickle', f'sf seed {s}', f"{c['rows_identical']}/{c['rows']}",
            'all rows identical (|diff| <= 1e-9)', c['rows'] > 0 and c['rows_identical'] == c['rows'])
    rep = os.environ.get('E1_REPEAT_CKPT')
    a_path = jc.ART / 'checkpoints' / 'sf_mlp_seed100' / 'best.pt'
    if rep and os.path.exists(rep) and a_path.exists():
        a = torch.load(a_path, map_location='cpu', weights_only=False)
        b = torch.load(rep, map_location='cpu', weights_only=False)
        same = a['epoch'] == b['epoch'] and all(torch.equal(a['model_state'][k], b['model_state'][k]) for k in a['model_state'])
        add('training determinism', 'sf_mlp seed 100 retrained', f"epoch {a['epoch']} vs {b['epoch']}",
            'bitwise identical weights', same)
    else:
        add('training determinism', 'sf_mlp seed 100 retrained', 'not available', 'bitwise identical weights', False)
    for s in SEEDS:
        ck = jc.ART / 'checkpoints' / f'sf_mlp_seed{s}' / 'best.pt'
        pk = jc.ART / 'eval' / f'sf_mlp_seed{s}.pkl'
        npz = E1 / 'decisions' / f'sf_mlp_seed{s}.npz'
        if not (ck.exists() and pk.exists() and npz.exists()):
            add('outputs present', f'seed {s}', 'missing', 'checkpoint, pickle and decisions', False)
            continue
        info = json.load(open(E1 / 'checks' / f'sf_mlp_seed{s}.json'))
        add('parameter count', f'seed {s}', info['params'], N_PARAMS, info['params'] == N_PARAMS)
        df = pd.read_pickle(pk)
        d = e1dec(s)
        for dn in ('real', 'sim'):
            dom = Dom(dn)
            pi, pl = d[f'{dn}_I'], d[f'{dn}_last']
            split = (pi < 0.5) != (pl < 0.5)
            tie = split & (np.abs(pi - 0.5) <= TIE) & (np.abs(pl - 0.5) <= TIE)
            add('I vs frame-probability path', f'seed {s} {dn}', f'{int(split.sum())} split ({int(tie.sum())} ties)',
                'no split decision except numeric ties', int(split.sum()) == int(tie.sum()))
            q = pd.Series(dom.seq_mean(dom.correct(pi).astype(float)), index=dom.seqs)
            r = df[(df.domain == dn) & (df.cond == 'clean')].set_index('seq').acc.reindex(dom.seqs)
            add('per-sequence clean accuracy vs pickle', f'seed {s} {dn}', float(np.max(np.abs(q.values - r.values))),
                '<= 1e-9', np.allclose(q.values, r.values, atol=1e-9, rtol=0))
    out = pd.DataFrame(rows)
    out.to_csv(RES / 'e1_check.csv', index=False)
    ok = bool(out.passed.all())
    json.dump(dict(all_passed=ok, n=len(out), failed=int((~out.passed).sum())), open(E1 / 'checks_passed.json', 'w'))
    print(out[~out.passed].to_string() if not ok else 'all checks passed', f'({len(out)} checks)')
    return ok


# ---------------------------------------------------------------- §5 analysis
def contrast(dom, a, b, mask, kind):
    """kind 'indep' (different checkpoints: boot_diff_dist + perm_p) or 'paired' (boot_means + signflip_p)."""
    XA = acc_mat(dom, getter(a, dom.name), mask)
    XB = acc_mat(dom, getter(b, dom.name), mask)
    if kind == 'indep':
        est, d = AX.boot_diff_dist(frame(dom, XA), frame(dom, XB))
        p = A0.perm_p(XA.mean(1), XB.mean(1))
    else:
        D = XA - XB
        est, d = D.mean(), AX.boot_means(D)
        p = AX.signflip_p(D.mean(1))
    r = AX.summarise_dist(est, d, deltas=(0.02, 0.03, 0.05))
    r = {k: (100 * v if k.startswith(('diff', 'ci')) else v) for k, v in r.items()}
    r.update(domain=dom.name, contrast=f'{NAME[a]} − {NAME[b]}', acc_a=100 * XA.mean(), acc_b=100 * XB.mean(),
             decisions='L ≥ 2' if mask is not None else 'all', n_decisions=int(len(dom.L) if mask is None else mask.sum()),
             test='perm_p' if kind == 'indep' else 'signflip_p', p=p)
    return r


def part_contrasts():
    dom = Dom('real')
    m2 = dom.L >= 2
    reset_rng()
    fam = [contrast(dom, 'sf_mlp', 'sf', None, 'indep'),
           contrast(dom, 'cfc_pure_C2', 'sf_mlp', m2, 'indep'),
           contrast(dom, 'cfc_pure', 'sf_mlp', None, 'indep')]
    for tag, r, q in zip(('E1-a', 'E1-b', 'E1-c'), fam, holm([r['p'] for r in fam])):
        r.update(id=tag, designated=True, p_holm=q)
        r['judgement'] = judge(r)
    ref = []
    for a, b, mask, kind in (('ltc', 'sf_mlp', None, 'indep'), ('ltc_C2', 'sf_mlp', m2, 'indep'),
                             ('sf_win10', 'sf_mlp', None, 'indep'), ('sf_mlp_win10', 'sf_mlp', None, 'paired'),
                             ('sf_mlp_win10', 'cfc_pure', None, 'indep'), ('sf_mlp_win10', 'ltc', None, 'indep'),
                             ('sf_mlp_win10', 'sf_win10', None, 'indep')):
        reset_rng()
        r = contrast(dom, a, b, mask, kind)
        r.update(id='ref', designated=False, p_holm=np.nan, judgement='')
        ref.append(r)
    return pd.DataFrame(fam + ref)


def part_desc():
    out = []
    for dn in ('real', 'sim'):
        dom = Dom(dn)
        m2 = dom.L >= 2
        models = ['sf', 'sf_mlp', 'sf_win10', 'sf_mlp_win10', 'cfc_pure', 'ltc'] if dn == 'real' else \
            ['sf', 'sf_mlp', 'sf_mlp_win10', 'cfc_pure', 'ltc']
        for v in models:
            reset_rng()
            g = getter(v, dn)
            M = acc_mat(dom, g)
            bm = AX.boot_means(M)
            sw, aw, sL, sR = [], [], [], []
            for s in SEEDS:
                p = g(s)
                q = dom.seq_mean(dom.correct(p).astype(float))
                sw.append(dom.switch((p < 0.5).astype(int))[0].mean())
                aw.append(np.mean(q == 0))
                sL.append(q[dom.seq_scene == 'L'].mean())
                sR.append(q[dom.seq_scene == 'R'].mean())
            out.append(dict(domain=dn, model=NAME[v], acc=100 * M.mean(), acc_lo=100 * ci(bm)[0], acc_hi=100 * ci(bm)[1],
                            seed_sd=100 * M.mean(1).std(ddof=1), seed_min=100 * M.mean(1).min(),
                            seed_max=100 * M.mean(1).max(), acc_L2=100 * acc_mat(dom, g, m2).mean(),
                            acc_scene_L=100 * np.mean(sL), acc_scene_R=100 * np.mean(sR),
                            switch_pct=100 * np.mean(sw), all_wrong_pct=100 * np.mean(aw)))
    info = [json.load(open(E1 / 'checks' / f'sf_mlp_seed{s}.json')) for s in SEEDS]
    ep = np.array([i['best_epoch'] for i in info])
    return pd.DataFrame(out), dict(best_epoch_median=float(np.median(ep)), best_epoch_min=int(ep.min()),
                                   best_epoch_max=int(ep.max()),
                                   val_macro_mean=float(np.mean([i['val_macro'] for i in info])))


def f1(x):
    return f'{x:.1f}'


def report(c, d, tr):
    L = ['# E1 report (docs/10_E1설계_사전고정.md)', '',
         f'SF-MLP, seeds 100–129. Best epoch median {tr["best_epoch_median"]:.0f} '
         f'(range {tr["best_epoch_min"]}–{tr["best_epoch_max"]}), validation episode macro accuracy mean '
         f'{100 * tr["val_macro_mean"]:.2f}%.', '', '## Descriptives (clean)', '',
         '| domain | model | acc [95% CI] | seed SD | acc (L ≥ 2) | L | R | switch % | all-wrong % |',
         '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for _, r in d.iterrows():
        L.append(f'| {r.domain} | {r.model} | {f1(r.acc)} [{f1(r.acc_lo)}, {f1(r.acc_hi)}] | {f1(r.seed_sd)} | '
                 f'{f1(r.acc_L2)} | {f1(r.acc_scene_L)} | {f1(r.acc_scene_R)} | {r.switch_pct:.2f} | {r.all_wrong_pct:.2f} |')
    L += ['', '## Contrasts (real clean)', '',
          '| id | contrast | decisions | diff pp [95% CI] | 90% CI | ±2/±3/±5 | p | Holm p | judgement |',
          '|---|---|---|---|---|---|---|---|---|']
    for _, r in c.iterrows():
        eq = '/'.join('Y' if r[f'equiv_{k}pp'] else 'N' for k in (2, 3, 5))
        L.append(f'| {r.id} | {r.contrast} | {r.decisions} | {r["diff"]:+.2f} [{r.ci95_lo:+.2f}, {r.ci95_hi:+.2f}] | '
                 f'[{r.ci90_lo:+.2f}, {r.ci90_hi:+.2f}] | {eq} | {r.p:.4f} | '
                 f'{"" if pd.isna(r.p_holm) else f"{r.p_holm:.4f}"} | {r.judgement} |')
    return '\n'.join(L) + '\n'


def main():
    if not json.load(open(E1 / 'checks_passed.json'))['all_passed']:
        sys.exit('checks have not all passed; see results/e1_check.csv')
    c = part_contrasts()
    d, tr = part_desc()
    c.to_csv(RES / 'e1_contrasts.csv', index=False)
    d.to_csv(RES / 'e1_desc.csv', index=False)
    (RES / 'report_e1.md').write_text(report(c, d, tr))
    print((RES / 'report_e1.md').read_text())


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'check':
        sys.exit(0 if run_checks() else 1)
    elif len(sys.argv) > 1 and sys.argv[1] == 'main':
        main()
    else:
        sys.exit(__doc__)
