"""Second-round (03_추가실험설계_사전고정.md) analysis: X1-X6 tables, pre-registered tests and report.

Writes <results>/x1_equivalence.csv, x1_degradation.csv, x2_cells.csv, x2_contrasts.csv, x2_sensitivity.csv,
x3_posctrl.csv, x4_adapt.csv, x4_tests.csv, x5_encoders.csv, x5_tests.csv and report_x.md. Parts whose inputs are
missing are skipped (so it can run on partial results). Read-only on every input.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

import jcommon as jc
from analyze import FAMILIES, holm, perm_p

RES = jc.J / 'results' if jc.OUT == jc.ART else jc.OUT
RES.mkdir(parents=True, exist_ok=True)
B = 10000
RNG = np.random.default_rng(20261119)
DELTAS = (0.02, 0.03, 0.05)
DELTA = 0.03
X4D = jc.OUT / 'x4'


# ---------------------------------------------------------------- helpers
def boot_means(X):
    """Hierarchical bootstrap (rows = seeds, columns = sequences) of the grand mean; returns B means."""
    X = np.asarray(X, float)
    ns, nq = X.shape
    ws = RNG.multinomial(ns, [1 / ns] * ns, size=B)
    wq = RNG.multinomial(nq, [1 / nq] * nq, size=B)
    return ((ws @ np.nan_to_num(X)) * wq).sum(1) / (ns * nq)


def boot_diff_dist(XA, XB):
    """As analyze.boot_diff (seeds resampled per arm, sequences paired) but returns the distribution."""
    XA, XB = XA.align(XB, axis=1, join='inner')
    XA, XB = np.asarray(XA, float), np.asarray(XB, float)
    nq = XA.shape[1]
    wq = RNG.multinomial(nq, [1 / nq] * nq, size=B)
    out = []
    for X in (XA, XB):
        ns = X.shape[0]
        ws = RNG.multinomial(ns, [1 / ns] * ns, size=B)
        out.append(((ws @ X) * wq).sum(1) / (ns * nq))
    return XA.mean() - XB.mean(), out[0] - out[1]


def summarise_dist(est, d, deltas=DELTAS):
    r = dict(diff=est, ci95_lo=np.percentile(d, 2.5), ci95_hi=np.percentile(d, 97.5),
             ci90_lo=np.percentile(d, 5), ci90_hi=np.percentile(d, 95))
    for dl in deltas:
        r[f'equiv_{int(dl * 100)}pp'] = bool(r['ci90_lo'] > -dl and r['ci90_hi'] < dl)
    return r


def unit_boot(v, n=B):
    v = np.asarray(v, float)
    return np.array([RNG.choice(v, len(v)).mean() for _ in range(n)])


def signflip_p(d, n=20000):
    d = np.asarray(d, float)
    obs = abs(d.mean())
    s = RNG.choice([-1, 1], size=(n, len(d)))
    return (np.sum(np.abs((s * d).mean(1)) >= obs - 1e-12) + 1) / (n + 1)


def pct(x):
    return f'{100 * x:.1f}'


def md_table(df, cols, fmt=None):
    fmt = fmt or {}
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            f = fmt.get(c)
            cells.append(f(v) if f and pd.notna(v) else (f'{v:.3f}' if isinstance(v, float) else str(v)))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return lines


# ---------------------------------------------------------------- stress-eval pickles (X1, X2, X5 baseline)
def load_eval(variants, seeds):
    dfs = []
    for v in variants:
        for s in seeds:
            f = jc.EVAL_DIR / f'{v.replace("+", "_")}_seed{s}.pkl'
            if f.exists():
                dfs.append(pd.read_pickle(f))
    return pd.concat(dfs, ignore_index=True) if dfs else None


def mat(df, v, dom, cond, level, metric='acc'):
    d = df[(df.variant == v) & (df.domain == dom) & (df.cond == cond) & (df.level == level)]
    return d.pivot_table(index='seed', columns='seq', values=metric)


def audc(df, v, dom, fam):
    base = mat(df, v, dom, 'clean', 0)
    return sum(base - mat(df, v, dom, fam, lv) for lv in FAMILIES[fam]) / len(FAMILIES[fam])


def contrasts(df, pairs, getter, family, endpoint):
    rows = []
    for a, b in pairs:
        XA, XB = getter(a), getter(b)
        if XA.empty or XB.empty:
            continue
        est, d = boot_diff_dist(XA, XB)
        r = dict(family=family, endpoint=endpoint, contrast=f'{a} - {b}', n_a=len(XA), n_b=len(XB),
                 **summarise_dist(est, d), p=perm_p(XA.mean(1), XB.mean(1)))
        rows.append(r)
    if rows:
        for r, q in zip(rows, holm([r['p'] for r in rows])):
            r['p_holm'] = q
    return rows


def part_x1(rep):
    df = load_eval(jc.X1_VARIANTS, jc.X_SEEDS)
    if df is None:
        return
    seeds = df.groupby('variant').seed.nunique()
    rep.append('## X1. 30 seeds and equivalence (δ = 3%p; 90% CI inside ±δ → equivalent)\n')
    rep.append('Seeds per variant: ' + ', '.join(f'{v} {seeds.get(v, 0)}' for v in jc.X1_VARIANTS) + '\n')
    rows = contrasts(df, [('lstm_dt', 'lstm'), ('cfc', 'lstm_dt'), ('lstm_dt', 'lstm_dtc'), ('cfc', 'cfc_dtc'),
                          ('lstm_dtc', 'lstm')], lambda v: mat(df, v, 'real', 'clean', 0), 'X1-F1', 'real clean acc')
    for fam in FAMILIES:
        rows += contrasts(df, [('lstm_dt', 'lstm_dtc'), ('cfc', 'cfc_dtc'), ('cfc', 'lstm'), ('lstm_dt', 'lstm'),
                               ('cfc', 'lstm_dt')], lambda v, fam=fam: audc(df, v, 'real', fam), f'X1-{fam}',
                          f'real AUDC {fam}')
    t = pd.DataFrame(rows)
    t.to_csv(RES / 'x1_equivalence.csv', index=False)
    f = {c: (lambda x: f'{100 * x:+.1f}') for c in ('diff', 'ci90_lo', 'ci90_hi', 'ci95_lo', 'ci95_hi')}
    f.update(p=lambda x: f'{x:.4f}', p_holm=lambda x: f'{x:.4f}')
    rep += md_table(t, ['family', 'contrast', 'n_a', 'n_b', 'diff', 'ci95_lo', 'ci95_hi', 'ci90_lo', 'ci90_hi',
                        'equiv_2pp', 'equiv_3pp', 'equiv_5pp', 'p', 'p_holm'], f)
    # H1-2: degradation of each variant within 0 ± δ (one-sample, hierarchical bootstrap)
    deg = []
    for v in jc.X1_VARIANTS:
        for fam in FAMILIES:
            X = audc(df, v, 'real', fam)
            if X.empty:
                continue
            bm = boot_means(X.values)
            deg.append(dict(variant=v, family=fam, audc=X.values.mean(), **summarise_dist(X.values.mean(), bm)))
            for lv in FAMILIES[fam]:
                Y = mat(df, v, 'real', 'clean', 0) - mat(df, v, 'real', fam, lv)
                deg.append(dict(variant=v, family=f'{fam}={lv}', audc=Y.values.mean(),
                                **summarise_dist(Y.values.mean(), boot_means(Y.values))))
    d = pd.DataFrame(deg).drop(columns='diff')
    d.to_csv(RES / 'x1_degradation.csv', index=False)
    worst = d.loc[d.groupby('variant').audc.apply(lambda s: s.abs().idxmax())]
    rep.append('\nH1-2 degradation (accuracy drop, %p): share of (variant × level) cells with 90% CI inside ±3%p = '
               f"{d.equiv_3pp.mean():.3f}; largest |drop| per variant:\n")
    rep += md_table(worst, ['variant', 'family', 'audc', 'ci90_lo', 'ci90_hi', 'equiv_3pp'],
                    {c: (lambda x: f'{100 * x:+.1f}') for c in ('audc', 'ci90_lo', 'ci90_hi')})
    rep.append('')


def part_x2(rep):
    vs = ['lstm_dt', 'cfc'] + jc.X2_VARIANTS
    df = load_eval(vs, jc.X_SEEDS)
    if df is None or not set(jc.X2_VARIANTS) & set(df.variant):
        return
    rows = []
    for v in vs:
        if v not in set(df.variant):
            continue
        r = dict(variant=v, n_seeds=df[df.variant == v].seed.nunique())
        for dom in ('sim', 'real'):
            X = mat(df, v, dom, 'clean', 0)
            bm = boot_means(X.values)
            r[f'{dom}_acc'], r[f'{dom}_lo'], r[f'{dom}_hi'] = X.values.mean(), *np.percentile(bm, [2.5, 97.5])
        for fam in FAMILIES:
            r[f'real_audc_{fam}'] = audc(df, v, 'real', fam).values.mean()
        for pr in ('probe_dtconst', 'probe_nomarker'):
            r[f'real_{pr}_drop'] = (mat(df, v, 'real', 'clean', 0) - mat(df, v, 'real', pr, 0)).values.mean()
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(RES / 'x2_cells.csv', index=False)
    rep.append('## X2. Recurrent cells in which Δt acts structurally (seeds 100–129)\n')
    rep += md_table(t, ['variant', 'n_seeds', 'sim_acc', 'real_acc', 'real_lo', 'real_hi', 'real_audc_iid',
                        'real_audc_burst', 'real_audc_stride', 'real_audc_jitter', 'real_probe_dtconst_drop'],
                    {c: pct for c in t.columns if c not in ('variant', 'n_seeds')})
    pairs = [(n, b) for n in jc.X2_VARIANTS for b in ('cfc', 'lstm_dt')]
    cr = contrasts(df, pairs, lambda v: mat(df, v, 'real', 'clean', 0), 'X2', 'real clean acc')
    for fam in FAMILIES:
        cr += contrasts(df, pairs, lambda v, fam=fam: audc(df, v, 'real', fam), f'X2-{fam}', f'real AUDC {fam}')
    c = pd.DataFrame(cr)
    c.to_csv(RES / 'x2_contrasts.csv', index=False)
    rep.append('\nH2-2 equivalence of the new cells with CfC / LSTM+Δt (%p):\n')
    f = {k: (lambda x: f'{100 * x:+.1f}') for k in ('diff', 'ci90_lo', 'ci90_hi')}
    f.update(p_holm=lambda x: f'{x:.4f}')
    rep += md_table(c, ['family', 'contrast', 'diff', 'ci90_lo', 'ci90_hi', 'equiv_3pp', 'p_holm'], f)
    sens_f = jc.J / 'results/x2_dt_sensitivity.csv' if jc.OUT == jc.ART else jc.OUT / 'x2_dt_sensitivity.csv'
    if sens_f.exists():
        s = pd.read_csv(sens_f)
        s1 = s[s.probe == 'all_1s'].set_index(['variant', 'seed']).flip_pct
        out = []
        for n in jc.X2_VARIANTS:
            if n not in s1.index.get_level_values(0):
                continue
            a, b = s1[n].values, s1['cfc'].values
            out.append(dict(contrast=f'{n} - cfc', flip_new=a.mean(), flip_cfc=b.mean(), diff=a.mean() - b.mean(),
                            p=perm_p(a, b)))
        h = pd.DataFrame(out)
        if len(h):
            h['p_holm'] = holm(h.p.values)
        # H2-3: Δt sensitivity vs jitter degradation across Δt-using checkpoints
        jit = []
        for v in vs:
            if v not in set(df.variant):
                continue
            A = audc(df, v, 'real', 'jitter').mean(1)
            for seed, val in A.items():
                if (v, seed) in s1.index:
                    jit.append((s1[(v, seed)], val))
        jit = np.array(jit)
        rho = stats.spearmanr(jit[:, 0], jit[:, 1]) if len(jit) > 3 else (np.nan, np.nan)
        bs = [stats.spearmanr(*jit[RNG.integers(0, len(jit), len(jit))].T)[0] for _ in range(2000)] if len(jit) > 3 else [np.nan]
        h.to_csv(RES / 'x2_sensitivity.csv', index=False)
        rep.append('\nH2-1 Δt sensitivity (% decisions flipped when every Δt = 1 s, real clean windows):\n')
        rep += md_table(h, ['contrast', 'flip_new', 'flip_cfc', 'diff', 'p', 'p_holm'],
                        {'flip_new': lambda x: f'{x:.1f}', 'flip_cfc': lambda x: f'{x:.1f}', 'diff': lambda x: f'{x:+.1f}',
                         'p': lambda x: f'{x:.4f}', 'p_holm': lambda x: f'{x:.4f}'})
        rep.append(f'\nH2-3 Spearman ρ(Δt sensitivity, jitter AUDC) over {len(jit)} Δt-using checkpoints = '
                   f'{rho[0]:+.2f} [{np.nanpercentile(bs, 2.5):+.2f}, {np.nanpercentile(bs, 97.5):+.2f}], p = {rho[1]:.4f}\n')


def part_x3(rep):
    files = glob.glob(str(jc.OUT / 'posctrl/*_seed*.json'))
    if not files:
        return
    d = pd.DataFrame([json.load(open(f)) for f in files])
    ceil_f = jc.OUT / 'posctrl/dt_only_ceiling.json'
    hgb = json.load(open(ceil_f))['dt_only_ceiling_hgb'] if ceil_f.exists() else np.nan
    dt_only = d[d.arch == 'dt_only'].test_acc.mean() if (d.arch == 'dt_only').any() else np.nan
    ceiling = np.nanmax([hgb, dt_only])
    rows = []
    for arch, g in d.groupby('arch'):
        bm = unit_boot(g.test_acc.values)
        drop = (g.test_acc - g.probe_dtconst_acc).values
        bd = unit_boot(drop)
        r = dict(arch=arch, n_seeds=len(g), test_acc=g.test_acc.mean(), lo=np.percentile(bm, 2.5),
                 hi=np.percentile(bm, 97.5), ci90_lo=np.percentile(bm, 5), ci90_hi=np.percentile(bm, 95),
                 probe_dtconst_acc=g.probe_dtconst_acc.mean(), probe_unscaled_acc=g.probe_unscaled_acc.mean(),
                 probe_dtconst_flip=g.probe_dtconst_flip.mean(), probe_drop=drop.mean(),
                 p_exceeds_ceiling=float(np.mean(bm <= ceiling)), p_drop_gt_10pp=float(np.mean(bd <= 0.10)),
                 chance_equiv_3pp=bool(np.percentile(bm, 5) > 0.47 and np.percentile(bm, 95) < 0.53))
        for k in (1, 2, 3, 4):
            r[f'acc_k{k}'] = np.mean([x.get(str(k), np.nan) for x in g.test_acc_by_stride])
        rows.append(r)
    t = pd.DataFrame(rows)
    order = ['single_frame', 'lstm', 'dt_only', 'lstm_dt', 'cfc', 'cfc_pure', 'ltc', 'lstm_decay']
    t['o'] = t.arch.map({a: i for i, a in enumerate(order)})
    t = t.sort_values('o').drop(columns='o')
    dtm = t.arch.isin(['lstm_dt', 'cfc', 'cfc_pure', 'ltc', 'lstm_decay'])
    t.loc[dtm, 'p_exceeds_ceiling_holm'] = holm(t.loc[dtm, 'p_exceeds_ceiling'].values)
    t['ceiling_dt_only'] = ceiling
    t.to_csv(RES / 'x3_posctrl.csv', index=False)
    rep.append('## X3. Positive control: same frames, normal vs 2× speed\n')
    rep.append(f'Ceilings: image-only 50.0%; Δt-only {pct(ceiling)}% (max of gradient boosting on Δt summaries '
               f'{pct(hgb)}% and the Δt-only LSTM {pct(dt_only)}%).\n')
    f = {c: pct for c in ('test_acc', 'lo', 'hi', 'probe_dtconst_acc', 'probe_unscaled_acc', 'probe_drop',
                          'acc_k1', 'acc_k2', 'acc_k3', 'acc_k4')}
    f.update({c: (lambda x: f'{x:.4f}') for c in ('p_exceeds_ceiling', 'p_exceeds_ceiling_holm', 'p_drop_gt_10pp')})
    f['probe_dtconst_flip'] = pct
    rep += md_table(t, ['arch', 'n_seeds', 'test_acc', 'lo', 'hi', 'acc_k1', 'acc_k2', 'acc_k3', 'acc_k4',
                        'probe_dtconst_acc', 'probe_unscaled_acc', 'probe_drop', 'p_exceeds_ceiling',
                        'p_exceeds_ceiling_holm', 'p_drop_gt_10pp', 'chance_equiv_3pp'], f)
    rep.append('\n(p_exceeds_ceiling: one-sided bootstrap share of seed-mean resamples ≤ Δt-only ceiling; '
               'p_drop_gt_10pp: share ≤ 10%p for the Δt-const probe drop.)\n')


def part_x4(rep):
    files = glob.glob(str(X4D / '*_fold*_seed*.json')) + glob.glob(str(X4D / 'fewshot/*.json'))
    if not files:
        return
    rows = []
    for f in files:
        d = json.load(open(f))
        method = d.get('method') or f"fewshot_N{d['n_real']}"
        rows.append(dict(method=method, arch=d['arch'], fold=d['fold'], seed=d['seed'],
                         acc=np.mean([r['acc'] for r in d['rows']]), first=np.mean([r['first'] for r in d['rows']]),
                         majority=np.mean([r['majority'] for r in d['rows']]),
                         pseudo_label_acc=d.get('pseudo_label_acc', np.nan)))
    u = pd.DataFrame(rows)
    u = u[u.seed.isin(jc.X4_SEEDS)]
    n0 = u[u.method == 'none'].copy()
    n0['method'] = 'fewshot_N0'
    u = pd.concat([u, n0], ignore_index=True)
    summ = []
    for (m, a), g in u.groupby(['method', 'arch']):
        bm = unit_boot(g.acc.values)
        summ.append(dict(method=m, arch=a, units=len(g), acc=g.acc.mean(), lo=np.percentile(bm, 2.5),
                         hi=np.percentile(bm, 97.5), first=g['first'].mean(), majority=g.majority.mean(),
                         pseudo_label_acc=g.pseudo_label_acc.mean()))
    s = pd.DataFrame(summ)
    s.to_csv(RES / 'x4_adapt.csv', index=False)
    key = ['arch', 'fold', 'seed']
    piv = u.pivot_table(index=key, columns='method', values='acc')
    tests = []
    for a in jc.BASE_MODELS:
        P = piv.xs(a, level='arch') if a in piv.index.get_level_values('arch') else None
        if P is None:
            continue
        for m in ('fstd', 'coral', 'adabn', 'adabn_sym', 'pseudo'):
            for ref, side in (('none', 'gain over N=0'), ('fewshot_N4', 'vs N=4')):
                if m in P and ref in P:
                    dd = (P[m] - P[ref]).dropna().values
                    bd = unit_boot(dd)
                    tests.append(dict(hypothesis='H4-1', arch=a, contrast=f'{m} - {ref}', what=side, diff=dd.mean(),
                                      lo=np.percentile(bd, 2.5), hi=np.percentile(bd, 97.5), p=signflip_p(dd)))
        if {'fewshot_N0', 'fewshot_N4', 'fewshot_N96'} <= set(P):
            Q = P[['fewshot_N0', 'fewshot_N4', 'fewshot_N96']].dropna()
            idx = np.arange(len(Q))
            fr = []
            for _ in range(B):
                q = Q.iloc[RNG.choice(idx, len(idx))].mean()
                fr.append((q.fewshot_N4 - q.fewshot_N0) / (q.fewshot_N96 - q.fewshot_N0))
            q = Q.mean()
            tests.append(dict(hypothesis='H4-3', arch=a, contrast='(N4 - N0) / (N96 - N0)', what='gap closed',
                              diff=(q.fewshot_N4 - q.fewshot_N0) / (q.fewshot_N96 - q.fewshot_N0),
                              lo=np.percentile(fr, 2.5), hi=np.percentile(fr, 97.5), p=float(np.mean(np.array(fr) <= 0.5))))
    for m in sorted(set(u.method)):
        P = piv[m].unstack('arch') if m in piv else None
        if P is None:
            continue
        for i, a in enumerate(jc.BASE_MODELS):
            for b in jc.BASE_MODELS[i + 1:]:
                if a in P and b in P:
                    dd = (P[a] - P[b]).dropna().values
                    bd = unit_boot(dd)
                    tests.append(dict(hypothesis='H4-2', arch=f'{a} - {b}', contrast=m, what='model difference',
                                      diff=dd.mean(), lo=np.percentile(bd, 2.5), hi=np.percentile(bd, 97.5),
                                      ci90_lo=np.percentile(bd, 5), ci90_hi=np.percentile(bd, 95),
                                      equiv_3pp=bool(np.percentile(bd, 5) > -DELTA and np.percentile(bd, 95) < DELTA),
                                      p=signflip_p(dd)))
    t = pd.DataFrame(tests)
    if len(t):
        for h in ('H4-1',):
            sel = t.hypothesis == h
            t.loc[sel, 'p_holm'] = holm(t.loc[sel, 'p'].values)
    t.to_csv(RES / 'x4_tests.csv', index=False)
    rep.append('## X4. Label-free adaptation and few-shot confirmation (held-out flight block, seeds 110–114)\n')
    order = ['none', 'fstd', 'coral', 'adabn', 'adabn_sym', 'pseudo'] + [f'fewshot_N{n}' for n in (1, 2, 4, 8, 96)]
    w = s.pivot_table(index='method', columns='arch', values='acc').reindex([o for o in order if o in set(s.method)])
    rep.append('| method | ' + ' | '.join(w.columns) + ' |\n|' + '---|' * (len(w.columns) + 1))
    rep += ['| ' + m + ' | ' + ' | '.join(pct(x) for x in r) + ' |' for m, r in w.iterrows()]
    if len(t):
        f = {c: (lambda x: f'{100 * x:+.1f}') for c in ('diff', 'lo', 'hi')}
        f.update(p=lambda x: f'{x:.4f}', p_holm=lambda x: f'{x:.4f}')
        h1 = t[t.hypothesis != 'H4-2']
        rep.append('\nH4-1 / H4-3 (paired by fold × seed; H4-3 is a fraction, p = share ≤ 0.5):\n')
        rep += md_table(h1, ['hypothesis', 'arch', 'contrast', 'diff', 'lo', 'hi', 'p'] + (['p_holm'] if 'p_holm' in h1 else []), f)
        h2 = t[t.hypothesis == 'H4-2']
        rep.append(f'\nH4-2: share of model pairs equivalent within ±3%p per method: ' +
                   ', '.join(f'{m} {g.equiv_3pp.mean():.2f}' for m, g in h2.groupby('contrast')) + '\n')


def part_x5(rep):
    files = glob.glob(str(jc.OUT / 'x5/*.json'))
    if not files:
        return
    rows, srows = [], []
    for f in files:
        d = json.load(open(f))
        if d['seed'] not in jc.NEW_SEEDS:
            continue
        rows.append(dict(encoder=d['encoder'], arch=d['arch'], seed=d['seed'], sim_acc=d['sim_acc'], real_acc=d['real_acc']))
        for r in d.get('stress_rows', []):
            srows.append(dict(encoder=d['encoder'], arch=d['arch'], seed=d['seed'], **r))
    e = pd.DataFrame(rows)
    st = pd.DataFrame(srows)
    # MobileNetV2 reference from the stress-eval pickles of the baseline variants (seeds 100-109)
    base = load_eval(['sf', 'lstm', 'lstm_dt', 'cfc'], jc.NEW_SEEDS)
    vmap = {'sf': 'single_frame', 'lstm': 'lstm', 'lstm_dt': 'lstm_dt', 'cfc': 'cfc'}
    if base is not None:
        b = base[base.cond.isin(['clean', 'iid', 'stride', 'burst', 'jitter'])].copy()
        b['arch'] = b.variant.map(vmap)
        for (a, s), g in b.groupby(['arch', 'seed']):
            rows.append(dict(encoder='mobilenetv2', arch=a, seed=s,
                             sim_acc=g[(g.domain == 'sim') & (g.cond == 'clean')].acc.mean(),
                             real_acc=g[(g.domain == 'real') & (g.cond == 'clean')].acc.mean()))
        keep = b[(b.domain == 'real') & (((b.cond == 'clean')) | ((b.cond == 'iid') & (b.level == 0.5)) |
                                        ((b.cond == 'stride') & (b.level == 3)) | ((b.cond == 'burst') & (b.level == 6)) |
                                        ((b.cond == 'jitter') & (b.level == 50)))]
        for _, r in keep.iterrows():
            srows.append(dict(encoder='mobilenetv2', arch=r.arch, seed=r.seed, seq=r.seq, scene=r.scene, cond=r.cond,
                              level=r.level, acc=r.acc))
        e, st = pd.DataFrame(rows), pd.DataFrame(srows)
    tab = []
    for (enc, a), g in e.groupby(['encoder', 'arch']):
        r = dict(encoder=enc, arch=a, n_seeds=len(g), sim_acc=g.sim_acc.mean(), real_acc=g.real_acc.mean(),
                 gap=g.sim_acc.mean() - g.real_acc.mean())
        S = st[(st.encoder == enc) & (st.arch == a)]
        if len(S):
            clean = S[S.cond == 'clean'].pivot_table(index='seed', columns='seq', values='acc')
            for cond in ('iid', 'stride', 'burst', 'jitter'):
                Y = clean - S[S.cond == cond].pivot_table(index='seed', columns='seq', values='acc')
                bm = boot_means(Y.values)
                r[f'drop_{cond}'] = Y.values.mean()
                r[f'drop_{cond}_hi95'] = np.percentile(bm, 97.5)
            bm = boot_means(clean.values)
            r['real_lo'], r['real_hi'] = np.percentile(bm, [2.5, 97.5])
        tab.append(r)
    t = pd.DataFrame(tab)
    t.to_csv(RES / 'x5_encoders.csv', index=False)
    tests = []
    if 'mobilenetv2' in set(st.encoder):
        for enc in sorted(set(st.encoder) - {'mobilenetv2'}):
            for a in jc.BASE_MODELS:
                XA = st[(st.encoder == enc) & (st.arch == a) & (st.cond == 'clean')].pivot_table(index='seed', columns='seq', values='acc')
                XB = st[(st.encoder == 'mobilenetv2') & (st.arch == a) & (st.cond == 'clean')].pivot_table(index='seed', columns='seq', values='acc')
                if XA.empty or XB.empty:
                    continue
                est, dd = boot_diff_dist(XA, XB)
                tests.append(dict(encoder=enc, arch=a, diff_vs_mobilenetv2=est, lo=np.percentile(dd, 2.5),
                                  hi=np.percentile(dd, 97.5), p=perm_p(XA.mean(1), XB.mean(1))))
    tt = pd.DataFrame(tests)
    if len(tt):
        tt['p_holm'] = holm(tt.p.values)
    tt.to_csv(RES / 'x5_tests.csv', index=False)
    rep.append('## X5. Encoders (real-image accuracy; drops in %p under iid 0.5 / 3.3 Hz / burst 6 / jitter 50 ms)\n')
    cols = ['encoder', 'arch', 'n_seeds', 'sim_acc', 'real_acc', 'gap'] + \
           [c for c in ('drop_iid', 'drop_stride', 'drop_burst', 'drop_jitter') if c in t]
    rep += md_table(t, cols, {c: pct for c in cols[3:]})
    if len(tt):
        rep.append('\nH5-1 real accuracy vs MobileNetV2 (%p):\n')
        f = {c: (lambda x: f'{100 * x:+.1f}') for c in ('diff_vs_mobilenetv2', 'lo', 'hi')}
        f.update(p=lambda x: f'{x:.4f}', p_holm=lambda x: f'{x:.4f}')
        rep += md_table(tt, ['encoder', 'arch', 'diff_vs_mobilenetv2', 'lo', 'hi', 'p', 'p_holm'], f)
    if 'drop_iid_hi95' in t:
        his = t[[c for c in t.columns if c.endswith('_hi95')]].values
        rep.append(f'\nH5-2: share of encoder × model × condition cells whose upper 95% bound of the drop is below 3%p = '
                   f'{np.mean(his < DELTA):.3f}\n')


def part_x6(rep):
    f = RES / 'x6_budget.csv'
    if not f.exists():
        return
    t = pd.read_csv(f)
    rep.append('## X6. Replay screening budget (16 flown checkpoints)\n')
    rep += md_table(t, ['k', 'draws', 'rho_median', 'rho_p2_5', 'rho_p97_5', 'share_rho_gt_simcl', 'p_top1_in_top4',
                        'chance_top4'], {c: (lambda x: f'{x:.2f}') for c in ('rho_median', 'rho_p2_5', 'rho_p97_5',
                                                                            'share_rho_gt_simcl', 'p_top1_in_top4',
                                                                            'chance_top4')})
    sf = RES / 'x6_sessions.csv'
    if sf.exists():
        s = pd.read_csv(sf)
        rep.append('\nOne recording session only:\n')
        rep += md_table(s, ['date', 'n_seq', 'n_L', 'rho', 'top1_in_top4'], {'rho': lambda x: f'{x:+.2f}'})
    rep.append('')


def main():
    rep = ['# Second round (X1–X6): results (auto-generated by analyze_x.py)\n']
    for part in (part_x1, part_x2, part_x3, part_x4, part_x5, part_x6):
        n = len(rep)
        try:
            part(rep)
        except Exception as ex:  # keep the other parts when one has incomplete inputs
            rep = rep[:n] + [f'\n**{part.__name__} failed: {type(ex).__name__}: {ex}**\n']
    (RES / 'report_x.md').write_text('\n'.join(rep) + '\n', encoding='utf-8')
    print('\n'.join(rep))


if __name__ == '__main__':
    main()
