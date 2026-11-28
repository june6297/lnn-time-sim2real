"""Follow-up round F1-F4 (03_추가실험설계_사전고정.md §9, §9.2): tables, pre-registered tests and report.

F1  constant-Δt training of CfC-pure / LTC          (stress-eval pickles, seeds 100-129)
F2  window-averaged single-frame model sf_win10     (pickles written by window_avg_eval.py)
F3  DINOv2-S features with the X4 protocol          (<OUT>/x4_dinov2_s14, compared with <OUT>/x4 MobileNetV2)
F4  window-mean single-frame on the X4 / F3 units   (<OUT>/f4/window_units.csv from window_avg_x4.py)

Statistics as X1/X2 (hierarchical bootstrap, sequences paired, permutation p) for F1/F2 and as X4 (fold x seed
units, sign-flip p) for F3; helpers are those of analyze_x.py. Writes <results>/f1_cells.csv, f1_contrasts.csv,
f2_contrasts.csv, f2_degradation.csv, f3_adapt.csv, f3_tests.csv and report_f.md. Read-only on every input.
"""
from __future__ import annotations

import glob
import json

import numpy as np
import pandas as pd

import jcommon as jc
import analyze_x as AX
from analyze import FAMILIES, holm

RES = AX.RES
pct = AX.pct
F3_ENC = 'dinov2_s14'
F3_METHODS = ['none', 'pseudo', 'fewshot_N2', 'fewshot_N4', 'fewshot_N96']
CELL_VARIANTS = ['sf', 'sf_win10', 'lstm_dt', 'cfc', 'cfc_dtc', 'cfc_pure', 'cfc_pure_dtc', 'ltc', 'ltc_dtc']
PP = lambda x: f'{100 * x:+.1f}'  # noqa: E731


def cell_table(df, variants):
    rows = []
    for v in variants:
        if v not in set(df.variant):
            continue
        r = dict(variant=v, n_seeds=df[df.variant == v].seed.nunique())
        for dom in ('sim', 'real'):
            X = AX.mat(df, v, dom, 'clean', 0)
            bm = AX.boot_means(X.values)
            r[f'{dom}_acc'], r[f'{dom}_lo'], r[f'{dom}_hi'] = X.values.mean(), *np.percentile(bm, [2.5, 97.5])
        seed_means = AX.mat(df, v, 'real', 'clean', 0).mean(1)
        r['real_seed_sd'] = seed_means.std(ddof=1)
        for fam in FAMILIES:
            r[f'real_audc_{fam}'] = AX.audc(df, v, 'real', fam).values.mean()
        rows.append(r)
    return pd.DataFrame(rows)


def contrast_block(df, pairs, fam_label):
    real = lambda v: AX.mat(df, v, 'real', 'clean', 0)  # noqa: E731
    rows = AX.contrasts(df, pairs, real, fam_label, 'real clean acc')
    for fam in FAMILIES:
        rows += AX.contrasts(df, pairs, lambda v, fam=fam: AX.audc(df, v, 'real', fam), f'{fam_label}-{fam}',
                             f'real AUDC {fam}')
    return rows


def verdict_rows(t, sup_contrasts=(), eq_contrasts=()):
    out = []
    for _, r in t[t.endpoint == 'real clean acc'].iterrows():
        kind = 'superiority' if r.contrast in sup_contrasts else 'equivalence' if r.contrast in eq_contrasts else 'aux'
        if kind == 'superiority':
            ok = bool(r.ci95_lo > 0 and r.p_holm < 0.05)
        elif kind == 'equivalence':
            ok = bool(r.equiv_3pp)
        else:
            ok = None
        out.append(dict(contrast=r.contrast, test=kind, diff=r['diff'], ci95_lo=r.ci95_lo, ci95_hi=r.ci95_hi,
                        ci90_lo=r.ci90_lo, ci90_hi=r.ci90_hi, p_holm=r.p_holm, supported=ok))
    return pd.DataFrame(out)


def part_f1(rep):
    df = AX.load_eval(CELL_VARIANTS, jc.X_SEEDS)
    if df is None or not set(jc.F1_VARIANTS) & set(df.variant):
        return
    cells = cell_table(df, CELL_VARIANTS)
    cells.to_csv(RES / 'f1_cells.csv', index=False)
    rep.append('## Cells (seeds 100–129; real = 128 real sequences, clean; AUDC = mean accuracy drop over levels)\n')
    rep += AX.md_table(cells, ['variant', 'n_seeds', 'sim_acc', 'real_acc', 'real_lo', 'real_hi', 'real_seed_sd',
                               'real_audc_iid', 'real_audc_burst', 'real_audc_stride', 'real_audc_jitter'],
                       {c: pct for c in cells.columns if c not in ('variant', 'n_seeds')})
    eq = [('cfc_pure', 'cfc_pure_dtc'), ('ltc', 'ltc_dtc')]
    sup = [('cfc_pure_dtc', 'cfc_dtc'), ('ltc_dtc', 'cfc_dtc')]
    t = pd.DataFrame(contrast_block(df, eq + sup, 'F1'))
    t.to_csv(RES / 'f1_contrasts.csv', index=False)
    v = verdict_rows(t, [f'{a} - {b}' for a, b in sup], [f'{a} - {b}' for a, b in eq])
    rep.append('\n## F1. Constant-Δt training of CfC-pure / LTC (real clean accuracy, %p; Holm over the 4 contrasts)\n')
    rep.append('H-F1-1 equivalence (90% CI inside ±3%p) and H-F1-2 superiority (95% CI > 0 and p_holm < 0.05):\n')
    rep += AX.md_table(v, ['contrast', 'test', 'diff', 'ci95_lo', 'ci95_hi', 'ci90_lo', 'ci90_hi', 'p_holm', 'supported'],
                       {**{c: PP for c in ('diff', 'ci95_lo', 'ci95_hi', 'ci90_lo', 'ci90_hi')},
                        'p_holm': lambda x: f'{x:.4f}'})
    au = t[(t.endpoint != 'real clean acc') & t.contrast.isin([f'{a} - {b}' for a, b in eq])]
    rep.append('\nAuxiliary: AUDC equivalence of the H-F1-1 pairs:\n')
    rep += AX.md_table(au, ['family', 'contrast', 'diff', 'ci90_lo', 'ci90_hi', 'equiv_3pp'],
                       {c: PP for c in ('diff', 'ci90_lo', 'ci90_hi')})
    rep.append('')


def part_f2(rep):
    df = AX.load_eval(CELL_VARIANTS, jc.X_SEEDS)
    if df is None or 'sf_win10' not in set(df.variant):
        return
    checks = []
    for s in jc.X_SEEDS:
        f = jc.EVAL_DIR / f'sf_win10_seed{s}.pkl'
        if f.exists():
            checks.append(pd.read_pickle(f).attrs.get('last_frame_check', {}))
    chk = pd.DataFrame(checks)
    rep.append('## F2. Window-averaged single-frame model `sf_win10` (mean p(left) over the received frames of the window)\n')
    dc_f = RES / 'f2_check.csv'
    if dc_f.exists():  # pre-registered criterion: decision agreement >= 99.9 % (window_avg_check.py)
        dc = pd.read_csv(dc_f)
        rep.append(f'Check (last frame of the window vs the sf evaluation, decision level, window_avg_check.py): '
                   f'{len(dc)} checkpoints, {dc.windows.sum():,} decisions, agreement min {100 * dc.agreement.min():.3f}% '
                   f'(criterion ≥ 99.9%: {"pass" if dc.agreement.min() >= 0.999 else "FAIL"}); {dc.n_differ.sum()} '
                   f'differing decisions, all with |p(left) − 0.5| ≤ {dc.max_dist_from_half_differing.max():.1e} '
                   f'(fp16 rounding; max |Δp| {dc.max_abs_p_diff.max():.1e})\n')
    if len(chk):
        rep.append(f'(Stricter, not pre-registered: identical (sequence × condition) accuracies in '
                   f'{100 * chk.share_identical.min():.2f}–100% of rows per checkpoint.)\n')
    sup = [('sf_win10', 'sf')]
    eq = [('cfc_pure', 'sf_win10'), ('ltc', 'sf_win10')]
    aux = [(v, 'sf_win10') for v in ('cfc', 'lstm_dt', 'cfc_pure_dtc', 'ltc_dtc') if v in set(df.variant)]
    t = pd.DataFrame(contrast_block(df, sup + eq + aux, 'F2'))
    t.to_csv(RES / 'f2_contrasts.csv', index=False)
    v = verdict_rows(t, [f'{a} - {b}' for a, b in sup], [f'{a} - {b}' for a, b in eq])
    rep.append('Real clean accuracy, %p (Holm over the F2 clean-accuracy contrasts):\n')
    rep += AX.md_table(v, ['contrast', 'test', 'diff', 'ci95_lo', 'ci95_hi', 'ci90_lo', 'ci90_hi', 'p_holm', 'supported'],
                       {**{c: PP for c in ('diff', 'ci95_lo', 'ci95_hi', 'ci90_lo', 'ci90_hi')},
                        'p_holm': lambda x: f'{x:.4f}'})
    au = t[(t.endpoint != 'real clean acc') & t.contrast.isin([f'{a} - {b}' for a, b in sup + eq])]
    rep.append('\nAUDC contrasts (%p):\n')
    rep += AX.md_table(au, ['family', 'contrast', 'diff', 'ci90_lo', 'ci90_hi', 'equiv_3pp'],
                       {c: PP for c in ('diff', 'ci90_lo', 'ci90_hi')})
    # degradation of sf_win10 itself (as H1-2)
    deg = []
    for fam in FAMILIES:
        for lv in FAMILIES[fam]:
            Y = AX.mat(df, 'sf_win10', 'real', 'clean', 0) - AX.mat(df, 'sf_win10', 'real', fam, lv)
            deg.append(dict(variant='sf_win10', family=f'{fam}={lv}', drop_acc=Y.values.mean(),
                            **AX.summarise_dist(Y.values.mean(), AX.boot_means(Y.values))))
    d = pd.DataFrame(deg).drop(columns='diff')
    d.to_csv(RES / 'f2_degradation.csv', index=False)
    w = d.loc[d.drop_acc.abs().idxmax()]
    rep.append(f'\nsf_win10 degradation: {len(d)} cells, share with 90% CI inside ±3%p = {d.equiv_3pp.mean():.3f}, '
               f'cells with drop > 3%p (90% CI lower bound > 3%p) = {int((d.ci90_lo > 0.03).sum())}; largest |drop| '
               f'{PP(w.drop_acc)} ({w.family}, 90% CI {PP(w.ci90_lo)} to {PP(w.ci90_hi)})\n')


def load_units(d, encoder):
    rows = []
    files = glob.glob(str(d / '*_fold*_seed*.json')) + glob.glob(str(d / 'fewshot/*.json'))
    for f in files:
        x = json.load(open(f))
        m = x.get('method') or f"fewshot_N{x['n_real']}"
        if m not in F3_METHODS or x['seed'] not in jc.X4_SEEDS:
            continue
        rows.append(dict(encoder=encoder, method=m, arch=x['arch'], fold=x['fold'], seed=x['seed'],
                         acc=np.mean([r['acc'] for r in x['rows']]), first=np.mean([r['first'] for r in x['rows']]),
                         majority=np.mean([r['majority'] for r in x['rows']]),
                         pseudo_label_acc=x.get('pseudo_label_acc', np.nan)))
    return rows


def part_f3(rep):
    rows = load_units(jc.OUT / f'x4_{F3_ENC}', F3_ENC)
    if not rows:
        return
    rows += load_units(jc.OUT / 'x4', 'mobilenetv2')
    u = pd.DataFrame(rows)
    summ = []
    for (e, m, a), g in list(u.groupby(['encoder', 'method', 'arch'])) + \
            [((e, m, 'all'), g) for (e, m), g in u.groupby(['encoder', 'method'])]:
        bm = AX.unit_boot(g.acc.values)
        summ.append(dict(encoder=e, method=m, arch=a, units=len(g), acc=g.acc.mean(), lo=np.percentile(bm, 2.5),
                         hi=np.percentile(bm, 97.5), first=g['first'].mean(), majority=g.majority.mean(),
                         pseudo_label_acc=g.pseudo_label_acc.mean()))
    s = pd.DataFrame(summ)
    s.to_csv(RES / 'f3_adapt.csv', index=False)
    key = ['encoder', 'arch', 'fold', 'seed']
    piv = u.pivot_table(index=key, columns='method', values='acc')
    tests = []
    D = piv.xs(F3_ENC, level='encoder')
    M = piv.xs('mobilenetv2', level='encoder') if 'mobilenetv2' in piv.index.get_level_values('encoder') else None
    for a in jc.BASE_MODELS + ['all']:
        if a != 'all' and a not in set(D.index.get_level_values('arch')):
            continue
        P = D if a == 'all' else D.xs(a, level='arch')
        if {'pseudo', 'none'} <= set(P):
            dd = (P.pseudo - P.none).dropna().values
            if not len(dd):
                continue
            bd = AX.unit_boot(dd)
            tests.append(dict(hypothesis='H-F3-1', arch=a, contrast='pseudo - none (DINOv2-S)', diff=dd.mean(),
                              lo=np.percentile(bd, 2.5), hi=np.percentile(bd, 97.5), p=AX.signflip_p(dd)))
        if {'none', 'fewshot_N2', 'fewshot_N96'} <= set(P):
            Q = P[['none', 'fewshot_N2', 'fewshot_N96']].dropna()
            idx = np.arange(len(Q))
            fr = []
            for _ in range(AX.B):
                q = Q.iloc[AX.RNG.choice(idx, len(idx))].mean()
                fr.append((q.fewshot_N2 - q.none) / (q.fewshot_N96 - q.none))
            q = Q.mean()
            tests.append(dict(hypothesis='H-F3-3', arch=a, contrast='(N2 - N0) / (N96 - N0) (DINOv2-S)',
                              diff=(q.fewshot_N2 - q.none) / (q.fewshot_N96 - q.none), lo=np.percentile(fr, 2.5),
                              hi=np.percentile(fr, 97.5), p=float(np.mean(np.array(fr) <= 0.5))))
        if M is not None and (a == 'all' or a in set(M.index.get_level_values('arch'))):
            Mm = M if a == 'all' else M.xs(a, level='arch')
            for m in F3_METHODS:
                if m in P and m in Mm:
                    dd = (P[m] - Mm[m]).dropna()
                    if not len(dd):
                        continue
                    bd = AX.unit_boot(dd.values)
                    tests.append(dict(hypothesis='H-F3-2', arch=a, contrast=f'{m}: DINOv2-S - MobileNetV2',
                                      diff=dd.mean(), lo=np.percentile(bd, 2.5), hi=np.percentile(bd, 97.5),
                                      p=AX.signflip_p(dd.values), units=len(dd)))
    t = pd.DataFrame(tests)
    for h in ('H-F3-1', 'H-F3-2'):
        sel = (t.hypothesis == h) & (t.arch != 'all')
        if sel.any():
            t.loc[sel, 'p_holm'] = holm(t.loc[sel, 'p'].values)
    t.to_csv(RES / 'f3_tests.csv', index=False)
    rep.append('## F3. DINOv2-S features with the X4 protocol (held-out flight block, seeds 110–114)\n')
    w = s[s.arch != 'all'].pivot_table(index=['method'], columns=['encoder', 'arch'], values='acc')
    w = w.reindex([m for m in F3_METHODS if m in w.index])
    cols = [(e, a) for e in ('mobilenetv2', F3_ENC) for a in jc.BASE_MODELS if (e, a) in w.columns]
    rep.append('| method | ' + ' | '.join(f'{e} {a}' for e, a in cols) + ' |\n|' + '---|' * (len(cols) + 1))
    rep += ['| ' + m + ' | ' + ' | '.join(pct(r[c]) for c in cols) + ' |' for m, r in w.iterrows()]
    al = s[s.arch == 'all'].pivot_table(index='method', columns='encoder', values=['acc', 'lo', 'hi'])
    al = al.reindex([m for m in F3_METHODS if m in al.index])
    rep.append('\nPooled over the four models (80 units; 95% CI):\n')
    rep.append('| method | ' + ' | '.join(e for e in ('mobilenetv2', F3_ENC) if ('acc', e) in al.columns) + ' |\n|---|---|---|')
    for m, r in al.iterrows():
        cells = [f"{pct(r[('acc', e)])} [{pct(r[('lo', e)])}, {pct(r[('hi', e)])}]" for e in ('mobilenetv2', F3_ENC)
                 if ('acc', e) in al.columns]
        rep.append(f'| {m} | ' + ' | '.join(cells) + ' |')
    pl = s[(s.method == 'pseudo') & (s.arch == 'all')].set_index('encoder').pseudo_label_acc
    rep.append('\nPseudo-label accuracy (share of correct pseudo-labels): ' +
               ', '.join(f'{e} {pct(v)}%' for e, v in pl.items()) + '\n')
    tt = t.copy()
    frac = tt.hypothesis == 'H-F3-3'
    for c in ('diff', 'lo', 'hi'):
        tt[c] = [f'{x:.2f}' if fr else f'{100 * x:+.1f}' for x, fr in zip(tt[c], frac)]
    rep.append('Tests (differences in %p; H-F3-3 is a fraction with p = share ≤ 0.5; Holm over the 4 models):\n')
    rep += AX.md_table(tt, ['hypothesis', 'arch', 'contrast', 'diff', 'lo', 'hi', 'p'] +
                       (['p_holm'] if 'p_holm' in tt else []), {'p': lambda x: f'{x:.4f}', 'p_holm': lambda x: f'{x:.4f}'})
    best = s[(s.arch != 'all')].sort_values('acc', ascending=False)
    lf = best[best.method.isin(['none', 'pseudo'])].iloc[0]
    n2 = best[best.method == 'fewshot_N2'].iloc[0]
    rep.append(f'\nBest without real labels: {lf.encoder} + {lf.method} + {lf.arch} = {pct(lf.acc)}% '
               f'[{pct(lf.lo)}, {pct(lf.hi)}]; best with 2 labelled sequences: {n2.encoder} + {n2.arch} = '
               f'{pct(n2.acc)}% [{pct(n2.lo)}, {pct(n2.hi)}]\n')


def part_f4(rep):
    f = jc.OUT / 'f4' / 'window_units.csv'
    if not f.exists():
        return
    w = pd.read_csv(f)
    rep.append('## F4. Window-mean single-frame readout on the adaptation units (held-out flight block, seeds 110–114)\n')
    rep.append(f'Reproduction check (retrained models give the X4 / F3 per-sequence accuracies exactly): '
               f'{int(w.reproduced.sum())} / {len(w)} units\n')
    w = w[w.reproduced]
    # recurrent models of the same encoder x method (X4 / F3 result files)
    rec = pd.DataFrame(load_units(jc.OUT / f'x4_{F3_ENC}', F3_ENC) + load_units(jc.OUT / 'x4', 'mobilenetv2'))
    rec = rec[rec.method.isin(['none', 'pseudo', 'fewshot_N2'])]
    rows, tests = [], []
    for (e, m), g in w.groupby(['encoder', 'method'], sort=False):
        g = g.set_index(['fold', 'seed'])
        r = dict(encoder=e, method=m, units=len(g))
        for col, name in (('acc_last', 'sf_last'), ('acc_win', 'sf_win10')):
            bm = AX.unit_boot(g[col].values)
            r[name], r[f'{name}_lo'], r[f'{name}_hi'] = g[col].mean(), *np.percentile(bm, [2.5, 97.5])
        dd = (g.acc_win - g.acc_last).values
        bd = AX.unit_boot(dd)
        tests.append(dict(hypothesis='H-F4-1', encoder=e, method=m, contrast='sf_win10 - sf_last', diff=dd.mean(),
                          lo=np.percentile(bd, 2.5), hi=np.percentile(bd, 97.5), ci90_lo=np.percentile(bd, 5),
                          ci90_hi=np.percentile(bd, 95), p=AX.signflip_p(dd)))
        R = rec[(rec.encoder == e) & (rec.method == m)]
        for a in ('lstm', 'lstm_dt', 'cfc'):
            ra = R[R.arch == a].set_index(['fold', 'seed']).acc
            r[a] = ra.mean() if len(ra) else np.nan
            dd = (g.acc_win - ra).dropna().values
            if not len(dd):
                continue
            bd = AX.unit_boot(dd)
            tests.append(dict(hypothesis='H-F4-2', encoder=e, method=m, contrast=f'sf_win10 - {a}', diff=dd.mean(),
                              lo=np.percentile(bd, 2.5), hi=np.percentile(bd, 97.5), ci90_lo=np.percentile(bd, 5),
                              ci90_hi=np.percentile(bd, 95),
                              equiv_3pp=bool(np.percentile(bd, 5) > -AX.DELTA and np.percentile(bd, 95) < AX.DELTA),
                              p=AX.signflip_p(dd)))
        rows.append(r)
    t, tt = pd.DataFrame(rows), pd.DataFrame(tests)
    sel = tt.hypothesis == 'H-F4-1'
    tt.loc[sel, 'p_holm'] = holm(tt.loc[sel, 'p'].values)
    t.to_csv(RES / 'f4_window.csv', index=False)
    tt.to_csv(RES / 'f4_tests.csv', index=False)
    rep.append('Accuracy (%; 20 units = 4 folds × 5 seeds; recurrent models from the X4 / F3 result files):\n')
    rep += AX.md_table(t, ['encoder', 'method', 'units', 'sf_last', 'sf_win10', 'sf_win10_lo', 'sf_win10_hi', 'lstm',
                           'lstm_dt', 'cfc'], {c: pct for c in ('sf_last', 'sf_win10', 'sf_win10_lo', 'sf_win10_hi',
                                                                  'lstm', 'lstm_dt', 'cfc')})
    rep.append('\nTests (%p, paired by fold × seed; H-F4-1 Holm over the 6 cells; H-F4-2 equivalence = 90% CI inside ±3%p):\n')
    rep += AX.md_table(tt, ['hypothesis', 'encoder', 'method', 'contrast', 'diff', 'lo', 'hi', 'ci90_lo', 'ci90_hi', 'p',
                            'p_holm', 'equiv_3pp'],
                       {**{c: PP for c in ('diff', 'lo', 'hi', 'ci90_lo', 'ci90_hi')}, 'p': lambda x: f'{x:.4f}',
                        'p_holm': lambda x: f'{x:.4f}'})
    rep.append('')


def main():
    rep = ['# Follow-up round F1–F4: results (auto-generated by analyze_f.py)\n']
    for part in (part_f1, part_f2, part_f3, part_f4):
        n = len(rep)
        try:
            part(rep)
        except Exception as ex:  # keep the other parts when one has incomplete inputs
            import traceback
            traceback.print_exc()
            rep = rep[:n] + [f'\n**{part.__name__} failed: {type(ex).__name__}: {ex}**\n']
    (RES / 'report_f.md').write_text('\n'.join(rep) + '\n', encoding='utf-8')
    print('\n'.join(rep))


if __name__ == '__main__':
    main()
