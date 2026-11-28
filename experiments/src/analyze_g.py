"""G round analysis (docs/07_보완진단설계_사전고정.md §2-§9, §13). Read-only on every input.

  python analyze_g.py check   reproduction checks (docs/07 §3.4) and the §2 tables
                              -> results/g_check.csv, results/g_desc.csv, <G>/checks_passed.json
  python analyze_g.py main    A (§4), B (§5), agreement (§6), C (§7), truncation (§8), cost table (§10)
                              -> results/g_a_dtprobe.csv, g_b_smooth.csv, g_agree.csv, g_agree_ensemble.csv,
                                 g_c_contrasts.csv, g_c_ratio.csv, g_c_aux.csv, g_trunc.csv, report_g.md,
                                 figures/fig_g_truncation.{png,pdf}
                              Refuses to run unless every check passed.
Bootstrap and sign-flip tests are those of analyze_x (boot_means on a paired difference matrix, boot_diff_dist for
different checkpoints, signflip_p) with analyze_x.RNG reset to default_rng(20261126) at the start of every block.
Environment (smoke tests only): G_OUT, G_RES, G_FIG output roots, G_SEEDS comma-separated seeds.
"""
from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import analyze_x as AX
import jcommon as jc
from analyze import holm

G = Path(os.environ['G_OUT']) if os.environ.get('G_OUT') else jc.ART / 'g'
RES = Path(os.environ['G_RES']) if os.environ.get('G_RES') else jc.J / 'results'
FIG = Path(os.environ['G_FIG']) if os.environ.get('G_FIG') else jc.J / 'figures'
EVAL = jc.ART / 'eval'
SEEDS = [int(s) for s in os.environ['G_SEEDS'].split(',')] if os.environ.get('G_SEEDS') else list(range(100, 130))
REPEAT_SEEDS = [s for s in (100, 101, 102) if s in SEEDS]
RNG_SEED = 20261126
VARIANTS = ['sf', 'lstm', 'lstm_dt', 'cfc', 'cfc_pure', 'ltc', 'lstm_decay']
DT_VARIANTS = ['lstm_dt', 'cfc', 'cfc_pure', 'ltc', 'lstm_decay']
REC = ['lstm', 'lstm_dt', 'cfc', 'cfc_pure', 'ltc', 'lstm_decay']
KEY_CELLS = ['cfc_pure', 'ltc']
AGREE_MODELS = ['sf', 'sf_win10', 'lstm', 'lstm_dt', 'cfc', 'cfc_pure', 'ltc', 'lstm_decay']
NAME = {'sf': 'SF', 'sf_win10': 'WM-SF', 'lstm': 'LSTM', 'lstm_dt': 'LSTM+Δt', 'cfc': 'CfC', 'cfc_pure': 'CfC-pure',
        'ltc': 'LTC', 'lstm_decay': 'Decay LSTM'}
B_CONDS = [('WM-SF W=1', 'W1'), ('WM-SF W=3', 'W3'), ('WM-SF W=5', 'W5'), ('WM-SF W=10', 'W10'),
           ('EMA-SF λ=0.5', 'lam0.5'), ('EMA-SF λ=0.7', 'lam0.7'), ('EMA-SF λ=0.9', 'lam0.9')]
AGREE_TOL = 0.999


def reset_rng():
    AX.RNG = np.random.default_rng(RNG_SEED)


# ---------------------------------------------------------------- data access
class Dom:
    def __init__(self, d):
        ix = pd.read_csv(G / f'index_{d}.csv')
        self.name, self.ix = d, ix
        self.seqs = list(dict.fromkeys(ix.seq))
        self.sid = ix.seq.map({s: i for i, s in enumerate(self.seqs)}).values
        self.nq = len(self.seqs)
        self.label = ix.label.values
        self.L = ix.L.values
        self.j = ix.j.values
        scene = ix.groupby('seq', sort=False).scene.first().reindex(self.seqs)
        self.seq_scene = scene.replace({'left': 'L', 'right': 'R'}).values   # sim episodes are labelled left/right
        self.cols = [np.flatnonzero(self.sid == q) for q in range(self.nq)]

    def seq_mean(self, x, mask=None):
        w = np.ones(len(x)) if mask is None else mask.astype(float)
        num = np.bincount(self.sid, weights=np.asarray(x, float) * w, minlength=self.nq)
        den = np.bincount(self.sid, weights=w, minlength=self.nq)
        with np.errstate(invalid='ignore', divide='ignore'):
            return num / den

    def switch(self, pred, mask=None):
        """Per-sequence share of adjacent decision pairs (both in mask) with a left/right change, and the pair count."""
        m = np.ones(len(pred), bool) if mask is None else mask
        pair = (self.sid[1:] == self.sid[:-1]) & m[1:] & m[:-1]
        ch = (pred[1:] != pred[:-1]).astype(float)
        num = np.bincount(self.sid[1:], weights=ch * pair, minlength=self.nq)
        den = np.bincount(self.sid[1:], weights=pair.astype(float), minlength=self.nq)
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(den > 0, num / den, 0.0), int(pair.sum())

    def correct(self, p):
        return (p < 0.5).astype(int) == self.label


@lru_cache(maxsize=None)
def dec(v, s):
    with np.load(G / 'decisions' / f'{v}_seed{s}.npz') as f:
        return {k: f[k] for k in f.files}


@lru_cache(maxsize=None)
def smooth(s):
    with np.load(G / 'smooth' / f'sf_seed{s}.npz') as f:
        return {k: f[k] for k in f.files}


def getp(v, s, key):
    """p_left of model v (sf_win10 = B's W = 10) for array key '<domain>_<arm>'."""
    if v == 'sf_win10':
        return smooth(s)['real_W10']
    return dec(v, s)[key]


def acc_mat(dom, fn, mask=None):
    return np.vstack([dom.seq_mean(dom.correct(fn(s)).astype(float), mask) for s in SEEDS])


def agree(pa, pb):
    return float(np.mean((pa < 0.5) == (pb < 0.5)))


def ci(d):
    return np.percentile(d, 2.5), np.percentile(d, 97.5)


# ---------------------------------------------------------------- §2 regeneration
# The expected values of docs/07 §2.1-§2.3 are results of earlier rounds; they are kept with the results, not in the
# code: results/g_expected_values.json (not tracked). Read only by desc_tables(), so importing this module needs no file.
#   EXP_21 per policy: acc, switch, all-wrong, acc_L, acc_R, |L-R|, L wins, all-wrong L, all-wrong R (%, count)
#   EXP_22 per proxy: Spearman rho with real success, p, ties at 100 %, unique values
#   EXP_23 F4 window-mean gain (pp) per encoder/method, in ascending order of sf_last
COLS_21 = ['acc', 'switch', 'all_wrong', 'acc_L', 'acc_R', 'abs_gap', 'L_wins', 'all_wrong_L', 'all_wrong_R']
EXPECTED_JSON = jc.J / 'results' / 'g_expected_values.json'


def expected_values():
    e = json.loads(EXPECTED_JSON.read_text())
    return ({k: tuple(v) for k, v in e['EXP_21'].items()}, {k: tuple(v) for k, v in e['EXP_22'].items()},
            list(e['EXP_23']))


def desc_tables():
    EXP_21, EXP_22, EXP_23 = expected_values()
    rows = []
    for m, exp in EXP_21.items():
        per = []
        for s in range(100, 130):
            d = pd.read_pickle(EVAL / f'{m}_seed{s}.pkl')
            r = d[(d.domain == 'real') & (d.cond == 'clean')]
            aw = (r.switch == 0) & (r.acc == 0)
            aL, aR = r[r.scene == 'L'].acc.mean(), r[r.scene == 'R'].acc.mean()
            per.append([r.acc.mean(), r.switch.mean(), aw.mean(), aL, aR, abs(aL - aR), float(aL > aR),
                        aw[r.scene == 'L'].mean(), aw[r.scene == 'R'].mean()])
        per = np.array(per)
        val = [100 * per[:, k].mean() for k in range(6)] + [per[:, 6].sum()] + [100 * per[:, k].mean() for k in (7, 8)]
        for c, v, e in zip(COLS_21, val, exp):
            rows.append(dict(table='2.1', row=m, column=c, value=v, expected=e,
                             match=bool(np.isclose(np.round(v, 2), e, atol=1e-9))))
    q = pd.read_csv(RES / 'rq4_proxy.csv') if (RES / 'rq4_proxy.csv').exists() else \
        pd.read_csv(jc.J / 'results' / 'rq4_proxy.csv')
    for c, (er, ep, et, eu) in EXP_22.items():
        r, p = stats.spearmanr(q.real_success, q[c])
        for col, v, e, nd in (('rho', r, er, 3), ('p', p, ep, 4), ('ties100', (q[c] >= 1 - 1e-12).sum(), et, 0),
                              ('unique', q[c].nunique(), eu, 0)):
            rows.append(dict(table='2.2', row=c, column=col, value=float(v), expected=e,
                             match=bool(np.isclose(np.round(v, nd), e, atol=1e-9))))
    f4 = pd.read_csv(jc.J / 'results' / 'f4_window.csv').sort_values('sf_last')
    for (_, r), e in zip(f4.iterrows(), EXP_23):
        v = 100 * (r.sf_win10 - r.sf_last)
        rows.append(dict(table='2.3', row=f'{r.encoder}/{r.method}', column='gain_pp', value=v, expected=e,
                         match=bool(np.isclose(np.round(v, 2), e, atol=1e-9))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- checks (docs/07 §3.4)
TIE = 2 ** -14   # docs/07 §17: a split decision with both p within 2^-14 of 0.5 is a numeric (fp16) tie


def run_checks():
    rows = []
    diff = dict(differing=0, ties=0, compared=0)

    def add(check, unit, value, criterion, ok, note=''):
        rows.append(dict(check=check, unit=unit, value=value, criterion=criterion, passed=bool(ok), note=note))

    def agree_check(check, unit, pa, pb):
        mis = (pa < 0.5) != (pb < 0.5)
        tie = mis & (np.abs(pa - 0.5) <= TIE) & (np.abs(pb - 0.5) <= TIE)
        a = 1 - float(mis.mean())
        ok = a >= AGREE_TOL or int(mis.sum()) == int(tie.sum())
        diff['differing'] += int(mis.sum())
        diff['ties'] += int(tie.sum())
        diff['compared'] += len(pa)
        add(check, unit, a, f'>= {AGREE_TOL} or every differing decision a numeric tie', ok,
            'numeric tie' if a < AGREE_TOL and ok else '')

    real, sim = Dom('real'), Dom('sim')
    doms = {'real': real, 'sim': sim}
    for v in VARIANTS:
        for s in SEEDS:
            j = json.loads((G / 'checks' / f'{v}_seed{s}.json').read_text())
            same = j['rows_identical'] == j['rows'] == j['rows_ref'] == j['rows_new']
            frac = j['min_diff_decisions'] / j['decisions_total']
            add('R vs existing pickle', f'{v} {s}', f"{j['rows_identical']}/{j['rows_ref']} rows; min diff {frac:.2e}",
                'all rows identical (fallback: min differing decisions <= 0.1%)', same or frac <= 1e-3,
                '' if same else 'fallback')
            if s in REPEAT_SEEDS:
                add('R vs R′ (determinism)', f'{v} {s}', f"identical={j['repeat_identical']} max|dp|={j['repeat_max_abs']:.2e}",
                    'bitwise identical', j['repeat_identical'],
                    '' if j['repeat_identical'] else 'non-deterministic: enters noise floor')
            d = dec(v, s)
            for dn, dom in doms.items():
                agree_check('I vs R(clean)', f'{v} {s} {dn}', d[f'{dn}_I'], d[f'{dn}_R_clean'])
                l1 = dom.L == 1
                for c in ('C1', 'C2'):
                    agree_check(f'L=1: I vs {c}', f'{v} {s} {dn}', d[f'{dn}_I'][l1], d[f'{dn}_{c}'][l1])
                if v == 'sf':
                    for c in ('C1', 'C2'):
                        agree_check(f'SF: {c} vs I', f'{s} {dn}', d[f'{dn}_I'], d[f'{dn}_{c}'])
            if v in KEY_CELLS:
                l10 = real.L == 10
                for t, ref in (('T1', 'C2'), ('T10', 'I')):
                    agree_check(f'{t} vs {ref} (L=10)', f'{v} {s}', d[f'real_{t}'][l10], d[f'real_{ref}'][l10])
            if v == 'ltc':
                for dn in doms:
                    eq = bool(np.array_equal(d[f'{dn}_R_nomarker'], d[f'{dn}_R_clean']))
                    add('LTC probe_nomarker vs clean', f'{s} {dn}', eq, 'identical', eq)
    for s in SEEDS:
        j = json.loads((G / 'checks' / f'smooth_sf_seed{s}.json').read_text())
        same = j['rows_identical'] == j['rows'] == j['rows_ref'] == j['rows_new']
        add('B: W=10 full plan vs sf_win10 pickle', str(s), f"{j['rows_identical']}/{j['rows_ref']}", 'all rows identical',
            same)
        for k in ('W10_equals_full_plan', 'lam0_equals_W1', 'lam1_equals_W10', 'W1_equals_last',
                  'wmsf_C1_decisions_equal'):
            add(f'B: {k}', str(s), j[k], 'True', j[k])
        add('B: WM-SF under C1, max |p - p_last|', str(s), j['wmsf_C1_max_abs_vs_last'], '<= 1e-6',
            j['wmsf_C1_max_abs_vs_last'] <= 1e-6)
        agree_check('B: W=1 vs R SF clean', str(s), smooth(s)['real_W1'], dec('sf', s)['real_R_clean'])
    add('differing decisions, all agreement checks', f"{diff['compared']} compared",
        f"{diff['differing']} differing, {diff['ties']} numeric ties", 'reported', True)
    desc = desc_tables()
    desc.to_csv(RES / 'g_desc.csv', index=False)
    add('§2 tables regenerated', f'{len(desc)} cells', int(desc.match.sum()), 'all cells equal', desc.match.all())
    chk = pd.DataFrame(rows)
    chk.to_csv(RES / 'g_check.csv', index=False)
    summ = chk.groupby('check').agg(units=('passed', 'size'), passed=('passed', 'sum')).reset_index()
    ok = bool(chk.passed.all())
    (G / 'checks_passed.json').write_text(json.dumps(dict(all_passed=ok, seeds=SEEDS,
                                                          fallback=int((chk.note == 'fallback').sum())), indent=1))
    print(summ.to_string(index=False))
    print('ALL CHECKS PASSED' if ok else 'CHECKS FAILED', '; fallback units:', int((chk.note == 'fallback').sum()))
    return ok


# ---------------------------------------------------------------- noise floor
def noise_floor():
    real = Dom('real')
    rows = []
    for v in VARIANTS:
        fl, ma = [], []
        for s in SEEDS:
            d = dec(v, s)
            fl.append(100 * np.mean((d['real_I'] < 0.5) != (d['real_R_clean'] < 0.5)))
            ma.append(np.mean(np.abs(d['real_I'] - d['real_R_clean'])))
        rows.append(dict(variant=v, comparison='I vs R(clean), real', flip_pct=np.mean(fl), flip_pct_max=np.max(fl),
                         mean_abs_dp=np.mean(ma)))
        if REPEAT_SEEDS:
            js = [json.loads((G / 'checks' / f'{v}_seed{s}.json').read_text()) for s in REPEAT_SEEDS]
            rows.append(dict(variant=v, comparison='R vs R′ (all windows)',
                             flip_pct=np.mean([100 * j['repeat_flips'] / j['repeat_n'] for j in js]),
                             flip_pct_max=np.max([100 * j['repeat_flips'] / j['repeat_n'] for j in js]),
                             mean_abs_dp=np.mean([j['repeat_mean_abs'] for j in js])))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- A (§4)
def part_a():
    reset_rng()
    dom = Dom('real')
    out = []
    for v in DT_VARIANTS:
        for probe, key in (('probe_dtconst', 'R_dtconst'), ('probe_nomarker', 'R_nomarker')):
            M = {k: [] for k in ('dacc', 'flip', 'c2w', 'w2c', 'mabs')}
            p99 = []
            for s in SEEDS:
                d = dec(v, s)
                pc, pp = d['real_R_clean'], d[f'real_{key}']
                cc, cp = dom.correct(pc), dom.correct(pp)
                M['dacc'].append(dom.seq_mean(cp.astype(float) - cc))
                M['flip'].append(dom.seq_mean(((pc < 0.5) != (pp < 0.5)).astype(float)))
                M['c2w'].append(dom.seq_mean((cc & ~cp).astype(float)))
                M['w2c'].append(dom.seq_mean((~cc & cp).astype(float)))
                M['mabs'].append(dom.seq_mean(np.abs(pp - pc)))
                p99.append(np.percentile(np.abs(pp - pc), 99))
            M = {k: np.vstack(x) for k, x in M.items()}
            bd, bf = AX.boot_means(M['dacc']), AX.boot_means(M['flip'])
            sd, sfl = 100 * M['dacc'].mean(1), 100 * M['flip'].mean(1)
            r = dict(variant=v, probe=probe, implementation_check=(v == 'ltc' and probe == 'probe_nomarker'),
                     dacc_pp=100 * M['dacc'].mean(), dacc_lo=100 * ci(bd)[0], dacc_hi=100 * ci(bd)[1],
                     flip_pct=100 * M['flip'].mean(), flip_lo=100 * ci(bf)[0], flip_hi=100 * ci(bf)[1],
                     c2w_pct=100 * M['c2w'].mean(), w2c_pct=100 * M['w2c'].mean(),
                     mean_abs_dp=M['mabs'].mean(), p99_abs_dp_seedmean=np.mean(p99), p99_abs_dp_seedmax=np.max(p99),
                     flip_seed_min=sfl.min(), flip_seed_median=np.median(sfl), flip_seed_max=sfl.max(),
                     dacc_seed_min=sd.min(), dacc_seed_median=np.median(sd), dacc_seed_max=sd.max())
            r['negligible'] = bool(r['flip_pct'] < 1.0 and r['dacc_lo'] > -1.0 and r['dacc_hi'] < 1.0)
            out.append(r)
    a = pd.DataFrame(out)
    ext = pd.read_csv(jc.J / 'results' / 'x2_dt_sensitivity.csv')
    ext = ext[ext.seed.isin(range(100, 130))].groupby(['variant', 'probe'], as_index=False)[
        ['flip_pct', 'mean_abs_dp']].mean()
    return a, ext


# ---------------------------------------------------------------- B (§5)
def part_b():
    reset_rng()
    dom = Dom('real')
    L2 = dom.L >= 2
    cells = {v: pd.DataFrame(acc_mat(dom, lambda s, v=v: dec(v, s)['real_R_clean']), columns=dom.seqs)
             for v in KEY_CELLS}
    mats = {k: acc_mat(dom, lambda s, k=k: smooth(s)[f'real_{k}']) for _, k in B_CONDS}
    out = []
    for label, k in B_CONDS:
        M = mats[k]
        sw, aw, sL, sR = [], [], [], []
        for s in SEEDS:
            p = smooth(s)[f'real_{k}']
            q = dom.seq_mean(dom.correct(p).astype(float))
            sw.append(dom.switch((p < 0.5).astype(int))[0].mean())
            aw.append(np.mean(q == 0))
            sL.append(q[dom.seq_scene == 'L'].mean())
            sR.append(q[dom.seq_scene == 'R'].mean())
        bm = AX.boot_means(M)
        r = dict(condition=label, key=k, acc=100 * M.mean(), acc_lo=100 * ci(bm)[0], acc_hi=100 * ci(bm)[1],
                 acc_L2=100 * acc_mat(dom, lambda s: smooth(s)[f'real_{k}'], L2).mean(), switch_pct=100 * np.mean(sw),
                 all_wrong_pct=100 * np.mean(aw), acc_scene_L=100 * np.mean(sL), acc_scene_R=100 * np.mean(sR))
        D = M - mats['W1']
        dd = AX.summarise_dist(D.mean(), AX.boot_means(D))
        r.update({f'vsSF_{a}': 100 * b if not isinstance(b, bool) else b for a, b in dd.items()})
        for v, X in cells.items():
            est, dist = AX.boot_diff_dist(pd.DataFrame(M, columns=dom.seqs), X)
            dd = AX.summarise_dist(est, dist)
            r.update({f'vs_{v}_{a}': 100 * b if not isinstance(b, bool) else b for a, b in dd.items()})
        out.append(r)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- agreement (§6)
def part_agree():
    dom = Dom('real')
    nq = dom.nq
    P = {m: np.vstack([getp(m, s, 'real_R_clean') for s in SEEDS]) for m in AGREE_MODELS}
    E = {m: (~np.vstack([dom.correct(p) for p in P[m]])).astype(float) for m in AGREE_MODELS}
    ns = len(SEEDS)
    metrics = ['agree', 'excess_agree', 'joint_err', 'excess_joint_err', 'cond_YgX', 'cond_XgY']
    rows = []
    for a_i, X in enumerate(AGREE_MODELS):
        for Y in AGREE_MODELS[a_i:]:
            S = {k: np.zeros((ns, ns)) for k in metrics}
            C = {k: np.zeros((ns, ns)) for k in ('cond_YgX', 'cond_XgY')}
            denX, denY = np.zeros(ns), np.zeros(ns)
            for cols in dom.cols:
                ex, ey = E[X][:, cols], E[Y][:, cols]
                n = len(cols)
                eX, eY = ex.sum(1), ey.sum(1)
                J = ex @ ey.T
                a, b = 1 - eX / n, 1 - eY / n
                O = (n - eX[:, None] - eY[None, :] + 2 * J) / n
                S['agree'] += O
                S['excess_agree'] += O - (a[:, None] * b[None, :] + (1 - a)[:, None] * (1 - b)[None, :])
                S['joint_err'] += J / n
                S['excess_joint_err'] += J / n - (1 - a)[:, None] * (1 - b)[None, :]
                with np.errstate(invalid='ignore', divide='ignore'):
                    cyx = np.where(eX[:, None] > 0, J / eX[:, None], np.nan)
                    cxy = np.where(eY[None, :] > 0, J / eY[None, :], np.nan)
                for k, c in (('cond_YgX', cyx), ('cond_XgY', cxy)):
                    S[k] += np.nan_to_num(c)
                    C[k] += ~np.isnan(c)
                denX += eX
                denY += eY
            for k in ('agree', 'excess_agree', 'joint_err', 'excess_joint_err'):
                S[k] /= nq
            for k in ('cond_YgX', 'cond_XgY'):
                with np.errstate(invalid='ignore', divide='ignore'):
                    S[k] = S[k] / C[k]
            if X == Y:
                iu = np.triu_indices(ns, 1)
                sel = lambda A: A[iu]
                kind = 'within (seed pairs i<j)'
            else:
                sel = lambda A: A.ravel()
                kind = 'between'
            if X == Y and ns < 2:
                continue
            r = dict(X=X, Y=Y, kind=kind, pairs=len(sel(S['agree'])),
                     err_den_X_mean=denX.mean(), err_den_Y_mean=denY.mean(),
                     nonmissing_seq_YgX=float(np.mean(sel(C['cond_YgX']))),
                     nonmissing_seq_XgY=float(np.mean(sel(C['cond_XgY']))))
            for k in metrics:
                v = sel(S[k])
                r.update({f'{k}_mean': np.nanmean(v), f'{k}_p10': np.nanpercentile(v, 10),
                          f'{k}_p50': np.nanpercentile(v, 50), f'{k}_p90': np.nanpercentile(v, 90)})
            rows.append(r)
    # ensembles
    ens, ens_rows = {}, []
    for m in AGREE_MODELS:
        ens[m] = P[m].mean(0)
        if ns >= 2:
            h = ns // 2
            ens[m + '|h1'], ens[m + '|h2'] = P[m][:h].mean(0), P[m][h:].mean(0)
    for m in AGREE_MODELS:
        q = dom.seq_mean(dom.correct(ens[m]).astype(float))
        ens_rows.append(dict(X=m, Y='', kind='ensemble accuracy', acc=100 * q.mean(),
                             acc_scene_L=100 * q[dom.seq_scene == 'L'].mean(),
                             acc_scene_R=100 * q[dom.seq_scene == 'R'].mean()))
    pairs = [(X, Y, 'between ensembles') for i, X in enumerate(AGREE_MODELS) for Y in AGREE_MODELS[i + 1:]]
    pairs += [(m + '|h1', m + '|h2', 'split-half within model') for m in AGREE_MODELS if m + '|h1' in ens]
    for X, Y, kind in pairs:
        cx, cy = dom.correct(ens[X]), dom.correct(ens[Y])
        a, b = dom.seq_mean(cx.astype(float)), dom.seq_mean(cy.astype(float))
        O = dom.seq_mean((cx == cy).astype(float))
        J = dom.seq_mean((~cx & ~cy).astype(float))
        ens_rows.append(dict(X=X, Y=Y, kind=kind, agree=O.mean(),
                             excess_agree=(O - (a * b + (1 - a) * (1 - b))).mean(),
                             joint_err=J.mean(), excess_joint_err=(J - (1 - a) * (1 - b)).mean(),
                             err_X=int((~cx).sum()), err_Y=int((~cy).sum()), joint_err_n=int((~cx & ~cy).sum())))
    return pd.DataFrame(rows), pd.DataFrame(ens_rows)


# ---------------------------------------------------------------- C (§7)
def judge(r):
    pos = r['ci95_lo'] > 0 and r['p_holm'] < 0.05
    neg = r['ci95_hi'] < 0 and r['p_holm'] < 0.05
    eq = r['equiv_3pp']
    if pos and eq:
        return 'positive+equivalent'
    if pos:
        return 'positive'
    if neg:
        return 'negative'
    if eq:
        return 'equivalent'
    return 'inconclusive'


def section13_row(c1, c2):
    p1, p2 = c1.startswith('positive'), c2.startswith('positive')
    e1, e2 = c1 == 'equivalent', c2 == 'equivalent'
    if p1 and p2:
        return 1
    if e1 and p2:
        return 2
    if e1 and e2:
        return 3
    if p1 and e2:
        return 4
    return 5


def part_c():
    out, aux = [], []
    for dn in ('real', 'sim'):
        reset_rng()
        dom = Dom(dn)
        m2 = dom.L >= 2
        mats = {v: {arm: acc_mat(dom, lambda s, v=v, arm=arm: dec(v, s)[f'{dn}_{arm}'], m2) for arm in ('I', 'C1', 'C2')}
                for v in REC + ['sf']}
        fam = []
        for v in REC:
            for c in ('C1', 'C2'):
                D = mats[v]['I'] - mats[v][c]
                r = AX.summarise_dist(D.mean(), AX.boot_means(D))
                r = {k: (100 * x if k.startswith(('diff', 'ci')) else x) for k, x in r.items()}
                r.update(domain=dn, variant=v, contrast=f'I − {c}', acc_I=100 * mats[v]['I'].mean(),
                         acc_arm=100 * mats[v][c].mean(), p=AX.signflip_p(D.mean(1)),
                         designated=(dn == 'real' and v in KEY_CELLS),
                         n_decisions=int(m2.sum()), n_sequences=dom.nq)
                fam.append(r)
        ph = holm([r['p'] for r in fam])
        for r, p in zip(fam, ph):
            r['p_holm'] = p
            r['judgement'] = judge({**r, 'ci95_lo': r['ci95_lo'], 'ci95_hi': r['ci95_hi']})
        out += fam
        for v in REC + ['sf']:
            for arm in ('I', 'C1', 'C2'):
                sw, aw, sL, sR, npairs = [], [], [], [], 0
                for s in SEEDS:
                    p = dec(v, s)[f'{dn}_{arm}']
                    q = dom.seq_mean(dom.correct(p).astype(float), m2)
                    sv, npairs = dom.switch((p < 0.5).astype(int), m2)
                    sw.append(sv.mean())
                    aw.append(np.mean(q == 0))
                    sL.append(q[dom.seq_scene == 'L'].mean())
                    sR.append(q[dom.seq_scene == 'R'].mean())
                aux.append(dict(domain=dn, variant=v, arm=arm, acc=100 * mats[v][arm].mean(),
                                acc_scene_L=100 * np.mean(sL), acc_scene_R=100 * np.mean(sR),
                                switch_pct=100 * np.mean(sw), switch_pairs_per_ckpt=npairs,
                                all_wrong_seq_pct=100 * np.mean(aw)))
    c = pd.DataFrame(out)
    # relative drop (§7), real L >= 2, designated cells; own draws from default_rng(20261126)
    rng = np.random.default_rng(RNG_SEED)
    dom = Dom('real')
    m2 = dom.L >= 2
    SF = acc_mat(dom, lambda s: dec('sf', s)['real_I'], m2)
    ns, nq, B = len(SEEDS), dom.nq, AX.B
    wq = rng.multinomial(nq, [1 / nq] * nq, size=B)
    wc = rng.multinomial(ns, [1 / ns] * ns, size=B)
    wsf = rng.multinomial(ns, [1 / ns] * ns, size=B)
    bm = lambda w, X: ((w @ X) * wq).sum(1) / (ns * nq)
    ratio = []
    for v in KEY_CELLS:
        I = acc_mat(dom, lambda s, v=v: dec(v, s)['real_I'], m2)
        for cc in ('C1', 'C2'):
            Cm = acc_mat(dom, lambda s, v=v, cc=cc: dec(v, s)[f'real_{cc}'], m2)
            num, den = bm(wc, I - Cm), bm(wc, I) - bm(wsf, SF)
            with np.errstate(invalid='ignore', divide='ignore'):
                rt = num / den
            r0 = (I - Cm).mean() / (I.mean() - SF.mean())
            dlo, dhi = ci(den)
            ratio.append(dict(variant=v, ratio=f'(I − {cc}) / (I − SF)', numerator_pp=100 * (I - Cm).mean(),
                              num_lo=100 * ci(num)[0], num_hi=100 * ci(num)[1],
                              denominator_pp=100 * (I.mean() - SF.mean()), den_lo=100 * dlo, den_hi=100 * dhi,
                              acc_I=100 * I.mean(), acc_SF=100 * SF.mean(), relative_drop=r0,
                              rel_lo=np.nanpercentile(rt, 2.5), rel_hi=np.nanpercentile(rt, 97.5),
                              interpret_absolute_only=bool(dlo <= 0 <= dhi)))
    return c, pd.DataFrame(ratio), pd.DataFrame(aux)


# ---------------------------------------------------------------- truncation (§8)
def part_trunc():
    reset_rng()
    dom = Dom('real')
    m10 = dom.L == 10
    rows, curves = [], {}
    series = {'cfc_pure': lambda s, w: dec('cfc_pure', s)[f'real_T{w}'], 'ltc': lambda s, w: dec('ltc', s)[f'real_T{w}'],
              'sf_win10': lambda s, w: smooth(s)[f'real_W{w}']}
    for v, fn in series.items():
        Ms = {w: acc_mat(dom, lambda s, w=w: fn(s, w), m10) for w in (1, 3, 5, 10)}
        for w, M in Ms.items():
            b = AX.boot_means(M)
            D = M - Ms[10]
            bd = AX.boot_means(D)
            rows.append(dict(model=v, W=w, acc=100 * M.mean(), acc_lo=100 * ci(b)[0], acc_hi=100 * ci(b)[1],
                             diff_vs_W10=100 * D.mean(), diff_lo=100 * ci(bd)[0], diff_hi=100 * ci(bd)[1],
                             n_decisions=int(m10.sum()), n_sequences=dom.nq))
    return pd.DataFrame(rows)


def fig_trunc(t):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    col = {'cfc_pure': '#e87ba4', 'ltc': '#008300', 'sf_win10': '#eda100'}
    mrk = {'cfc_pure': 'o', 'ltc': 's', 'sf_win10': '*'}
    lab = {'cfc_pure': 'CfC-pure (truncated window)', 'ltc': 'LTC (truncated window)', 'sf_win10': 'WM-SF (window W)'}
    fig, ax = plt.subplots(figsize=(88 / 25.4, 62 / 25.4))
    for k, (v, g) in enumerate(t.groupby('model', sort=False)):
        x = g.W.values + (k - 1) * 0.12
        ax.errorbar(x, g.acc, yerr=[g.acc - g.acc_lo, g.acc_hi - g.acc], color=col[v], marker=mrk[v],
                    ms=7 if v == 'sf_win10' else 4.5, lw=1.2, capsize=0, label=lab[v])
    ax.set_xticks([1, 3, 5, 10])
    ax.set_xlabel('Frames provided at inference (W)')
    ax.set_ylabel('Real accuracy (%)')
    ax.set_title('Decisions with a full 10-frame window', fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    ax.tick_params(labelsize=8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(FIG / f'fig_g_truncation.{ext}', dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- report
def f1(x):
    return f'{x:.1f}'


def f2(x):
    return f'{x:.2f}'


def report(nf, a, ext, b, ag, ens, c, ratio, aux, t, cost):
    L = ['# G 라운드 보완 진단 결과 (docs/07)', '',
         f'자동 생성: `analyze_g.py main`. 시드 {SEEDS[0]}–{SEEDS[-1]} ({len(SEEDS)}개). 점검 결과는 `g_check.csv`.', '']
    L += ['## 잡음 바닥 (docs/07 §3.4)', '', '| 모델 | 비교 | 뒤집힘 (%) | 최대 (%) | 평균 \\|Δp\\| |', '|---|---|---:|---:|---:|']
    L += [f"| {NAME[r.variant]} | {r.comparison} | {r.flip_pct:.4f} | {r.flip_pct_max:.4f} | {r.mean_abs_dp:.2e} |"
          for r in nf.itertuples()]
    L += ['', '## A. Δt 탐침의 판단 단위 변화 (실제 clean, 판단 4,556개)', '',
          '| 모델 | 탐침 | Δacc (%p) [95% CI] | 뒤집힘 (%) [95% CI] | 정답→오답 | 오답→정답 | 평균 \\|Δp\\| | p99 \\|Δp\\| | 무시 가능 |',
          '|---|---|---|---|---:|---:|---:|---:|---|']
    for r in a.itertuples():
        tag = ' (구현 점검)' if r.implementation_check else ''
        L.append(f'| {NAME[r.variant]} | {r.probe}{tag} | {r.dacc_pp:+.2f} [{r.dacc_lo:+.2f}, {r.dacc_hi:+.2f}] | '
                 f'{r.flip_pct:.2f} [{r.flip_lo:.2f}, {r.flip_hi:.2f}] | {r.c2w_pct:.2f} | {r.w2c_pct:.2f} | '
                 f'{r.mean_abs_dp:.4f} | {r.p99_abs_dp_seedmean:.4f} | {r.negligible} |')
    rule = bool(a[~a.implementation_check].negligible.all())
    L += ['', f'- 문구 규칙(§4: 9칸 모두 뒤집힘 < 1%, Δacc 95% CI ⊂ ±1%p): **{"충족" if rule else "미충족"}**',
          '- 극단 탐침(참고, `x2_dt_sensitivity.csv`, 시드 100–129 평균):', '']
    L += ['| 모델 | 탐침 | 뒤집힘 (%) | 평균 \\|Δp\\| |', '|---|---|---:|---:|']
    L += [f'| {NAME[r.variant]} | {r.probe} | {r.flip_pct:.2f} | {r.mean_abs_dp:.4f} |' for r in ext.itertuples()]
    L += ['', '## B. WM-SF와 EMA-SF (실제 clean, 감도 분석)', '',
          '| 조건 | 정확도 [95% CI] | L≥2 | 전환률 | L / R | − SF [95% CI] | − CfC-pure [90% CI] | − LTC [90% CI] |',
          '|---|---|---:|---:|---|---|---|---|']
    for r in b.itertuples():
        L.append(f'| {r.condition} | {f1(r.acc)} [{f1(r.acc_lo)}, {f1(r.acc_hi)}] | {f1(r.acc_L2)} | {f2(r.switch_pct)} | '
                 f'{f1(r.acc_scene_L)} / {f1(r.acc_scene_R)} | {r.vsSF_diff:+.1f} [{r.vsSF_ci95_lo:+.1f}, {r.vsSF_ci95_hi:+.1f}] | '
                 f'{r.vs_cfc_pure_diff:+.1f} [{r.vs_cfc_pure_ci90_lo:+.1f}, {r.vs_cfc_pure_ci90_hi:+.1f}] | '
                 f'{r.vs_ltc_diff:+.1f} [{r.vs_ltc_ci90_lo:+.1f}, {r.vs_ltc_ci90_hi:+.1f}] |')
    L += ['', '## C. 과거 입력의 최소 대조 (원래 L ≥ 2 판단)', '']
    for dn in ('real', 'sim'):
        g = c[c.domain == dn]
        L += [f'### {dn} (Holm 12개 묶음{", 판단용 대비 ★" if dn == "real" else ", 보조"})', '',
              '| 모델 | 대비 | 원래 | 개입 | 차이 (%p) [95% CI] | 90% CI | p | Holm p | 판정 |', '|---|---|---:|---:|---|---|---:|---:|---|']
        for r in g.itertuples():
            star = ' ★' if r.designated else ''
            L.append(f'| {NAME[r.variant]}{star} | {r.contrast} | {f1(r.acc_I)} | {f1(r.acc_arm)} | '
                     f'{r.diff:+.2f} [{r.ci95_lo:+.2f}, {r.ci95_hi:+.2f}] | [{r.ci90_lo:+.2f}, {r.ci90_hi:+.2f}] | '
                     f'{r.p:.4f} | {r.p_holm:.4f} | {r.judgement} |')
        L.append('')
    L += ['### 상대 하락량 (실제 L ≥ 2, 판정선 없음)', '',
          '| 모델 | 비 | 분자 (%p) [95% CI] | 분모 I − SF (%p) [95% CI] | 비 [95% CI] | 절대 차이만 해석 |', '|---|---|---|---|---|---|']
    for r in ratio.itertuples():
        L.append(f'| {NAME[r.variant]} | {r.ratio} | {r.numerator_pp:+.2f} [{r.num_lo:+.2f}, {r.num_hi:+.2f}] | '
                 f'{r.denominator_pp:+.2f} [{r.den_lo:+.2f}, {r.den_hi:+.2f}] | {r.relative_drop:.2f} [{r.rel_lo:.2f}, {r.rel_hi:.2f}] | '
                 f'{r.interpret_absolute_only} |')
    L += ['', '### §13 분기표 적용 (규칙에 따른 기계적 분류, 최종 결정은 사용자)', '']
    real = c[(c.domain == 'real')]
    for v in KEY_CELLS:
        j1 = real[(real.variant == v) & (real.contrast == 'I − C1')].judgement.iloc[0]
        j2 = real[(real.variant == v) & (real.contrast == 'I − C2')].judgement.iloc[0]
        L.append(f'- {NAME[v]}: C1 = {j1}, C2 = {j2} → §13 표 {section13_row(j1, j2)}행')
    L += ['', '### 보조 기술통계 (L ≥ 2)', '', '| 도메인 | 모델 | 팔 | 정확도 | L / R | 전환률 (%) | 쌍 수 | 전 구간 오판 (%) |',
          '|---|---|---|---:|---|---:|---:|---:|']
    L += [f'| {r.domain} | {NAME[r.variant]} | {r.arm} | {f1(r.acc)} | {f1(r.acc_scene_L)} / {f1(r.acc_scene_R)} | '
          f'{f2(r.switch_pct)} | {r.switch_pairs_per_ckpt} | {f2(r.all_wrong_seq_pct)} |' for r in aux.itertuples()]
    L += ['', '## 절단 곡선 (실제, 원래 L = 10 판단)', '', '| 모델 | W | 정확도 [95% CI] | W=10 대비 (%p) [95% CI] |', '|---|---:|---|---|']
    L += [f'| {NAME[r.model]} | {r.W} | {f1(r.acc)} [{f1(r.acc_lo)}, {f1(r.acc_hi)}] | '
          f'{r.diff_vs_W10:+.1f} [{r.diff_lo:+.1f}, {r.diff_hi:+.1f}] |' for r in t.itertuples()]
    L += ['', '## 결정 일치도 (실제 clean, 보조 기술통계)', '',
          '| X | Y | 종류 | 쌍 | 일치 | 초과 일치 | 공동 오답 | 초과 공동 오답 (P10–P90) | P(Y틀림\\|X틀림) | P(X틀림\\|Y틀림) |',
          '|---|---|---|---:|---:|---:|---:|---|---:|---:|']
    for r in ag.itertuples():
        L.append(f'| {NAME[r.X]} | {NAME[r.Y]} | {r.kind} | {r.pairs} | {r.agree_mean:.3f} | {r.excess_agree_mean:+.3f} | '
                 f'{r.joint_err_mean:.3f} | {r.excess_joint_err_mean:+.3f} ({r.excess_joint_err_p10:+.3f}–{r.excess_joint_err_p90:+.3f}) | '
                 f'{r.cond_YgX_mean:.3f} | {r.cond_XgY_mean:.3f} |')
    L += ['', '### 앙상블', '', '| X | Y | 종류 | 정확도 / 일치 | 초과 일치 | 공동 오답 | 초과 공동 오답 |', '|---|---|---|---|---:|---:|---:|']
    for r in ens.itertuples():
        if r.kind == 'ensemble accuracy':
            L.append(f'| {NAME[r.X]} | | 앙상블 정확도 | {f1(r.acc)} (L {f1(r.acc_scene_L)} / R {f1(r.acc_scene_R)}) | | | |')
        else:
            L.append(f'| {r.X} | {r.Y} | {r.kind} | {r.agree:.3f} | {r.excess_agree:+.3f} | {r.joint_err:.3f} | {r.excess_joint_err:+.3f} |')
    if cost is not None:
        L += ['', '## 인코더·정책 머리 비용 (CPU fp32, 배치 1, 224 × 224)', '',
              '| 구분 | 모델 | 출력 차원 | 파라미터 (M) | 사용 파라미터 (M) | GFLOPs | GMACs | 해석식 추가 GMACs |', '|---|---|---:|---:|---:|---:|---:|---:|']
        L += [f'| {r.part} | {r.model} | {r.feature_dim} | {r.params_M:.3f} | {r.params_used_M:.3f} | {r.GFLOPs:.4f} | '
              f'{r.GMACs:.4f} | {r.analytic_added_GMACs:.4f} |' for r in cost.itertuples()]
    (RES / 'report_g.md').write_text('\n'.join(L) + '\n')


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'check'
    RES.mkdir(parents=True, exist_ok=True)
    if mode == 'check':
        sys.exit(0 if run_checks() else 1)
    st = json.loads((G / 'checks_passed.json').read_text())
    if not st['all_passed'] or st['seeds'] != SEEDS:
        sys.exit('checks have not all passed for these seeds; run `analyze_g.py check` first')
    nf = noise_floor()
    a, ext = part_a()
    b = part_b()
    c, ratio, aux = part_c()
    t = part_trunc()
    ag, ens = part_agree()
    nf.to_csv(RES / 'g_noise_floor.csv', index=False)
    a.to_csv(RES / 'g_a_dtprobe.csv', index=False)
    b.to_csv(RES / 'g_b_smooth.csv', index=False)
    c.to_csv(RES / 'g_c_contrasts.csv', index=False)
    ratio.to_csv(RES / 'g_c_ratio.csv', index=False)
    aux.to_csv(RES / 'g_c_aux.csv', index=False)
    t.to_csv(RES / 'g_trunc.csv', index=False)
    ag.to_csv(RES / 'g_agree.csv', index=False)
    ens.to_csv(RES / 'g_agree_ensemble.csv', index=False)
    fig_trunc(t)
    cost = pd.read_csv(RES / 'g_cost.csv') if (RES / 'g_cost.csv').exists() else None
    report(nf, a, ext, b, ag, ens, c, ratio, aux, t, cost)
    print('wrote', RES / 'report_g.md')


if __name__ == '__main__':
    main()
