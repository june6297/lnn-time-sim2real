"""Second-round figures (English labels, PNG 300 dpi + PDF) from the CSVs written by analyze_x.py / replay_budget.py.
Missing inputs are skipped. Colours: the first four models keep the first-round colours; the new models take the
next slots of the validated categorical palette (magenta, green, violet, red); every series is also named on an
axis or in a legend, and markers differ."""
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import jcommon as jc
from figures import COL, INK2, MM, MRK, NAME, save
import figures as F

RES = jc.J / 'results' if jc.OUT == jc.ART else jc.OUT
if jc.OUT != jc.ART:
    F.FIG = jc.OUT / 'figures'
    F.FIG.mkdir(parents=True, exist_ok=True)
COL = {**COL, 'cfc_pure': '#e87ba4', 'ltc': '#008300', 'lstm_decay': '#6250d6', 'dt_only': '#e34948'}
MRK = {**MRK, 'cfc_pure': 'v', 'ltc': 'P', 'lstm_decay': 'X', 'dt_only': 'h'}
NAME = {**NAME, 'cfc_pure': 'CfC-pure', 'ltc': 'LTC', 'lstm_decay': 'Decay-LSTM', 'dt_only': 'Δt-only LSTM',
        'sf': 'Single-frame', 'lstm_dtc': 'LSTM+Δt (Δt const)', 'cfc_dtc': 'CfC (Δt const)'}
ARCH_OF = {'sf': 'single_frame', 'lstm_dtc': 'lstm_dt', 'cfc_dtc': 'cfc'}


def fig_x3():
    f = RES / 'x3_posctrl.csv'
    if not f.exists():
        return
    t = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(88 * MM, 62 * MM))
    y = np.arange(len(t))[::-1]
    for yi, (_, r) in zip(y, t.iterrows()):
        c = COL.get(r.arch, INK2)
        ax.errorbar(r.test_acc, yi, xerr=[[r.test_acc - r.lo], [r.hi - r.test_acc]], fmt=MRK.get(r.arch, 'o'),
                    color=c, ms=5, lw=1.3, capsize=0)
        ax.plot(r.probe_dtconst_acc, yi, MRK.get(r.arch, 'o'), mfc='none', mec=c, ms=5, mew=1)
    ax.axvline(0.5, color=INK2, lw=0.8, ls=':')
    ax.axvline(t.ceiling_dt_only.iloc[0], color=INK2, lw=0.8, ls='--')
    ax.text(0.5, y.max() + 0.6, 'image only', ha='center', va='bottom', fontsize=6.5, color=INK2)
    ax.text(t.ceiling_dt_only.iloc[0], y.max() + 0.6, 'Δt only', ha='center', va='bottom', fontsize=6.5, color=INK2)
    ax.set_yticks(y, [NAME.get(a, a) for a in t.arch])
    ax.set_ylim(-0.7, y.max() + 1.4)
    ax.set_xlabel('Test accuracy, normal vs 2× speed\n(filled: true Δt; open: Δt replaced by a constant)')
    ax.set_xlim(0.4, 1.0)
    save(fig, 'fig_x3_positive_control')


def fig_x1():
    f = RES / 'x1_equivalence.csv'
    if not f.exists():
        return
    t = pd.read_csv(f)
    t = t[t.family.isin(['X1-F1', 'X1-jitter', 'X1-iid', 'X1-stride'])].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(110 * MM, 6 * MM * len(t) + 18 * MM))
    y = np.arange(len(t))[::-1]
    ax.axvspan(-3, 3, color='#e4e3df', lw=0)
    ax.axvline(0, color=INK2, lw=0.8)
    for yi, (_, r) in zip(y, t.iterrows()):
        ax.plot([100 * r.ci95_lo, 100 * r.ci95_hi], [yi, yi], color=INK2, lw=0.8)
        ax.plot([100 * r.ci90_lo, 100 * r.ci90_hi], [yi, yi], color='#0b0b0b', lw=2.2)
        ax.plot(100 * r['diff'], yi, 'o', color='#0b0b0b', ms=3.5)
    lab = [f"{r.endpoint.replace('real ', '')}: {' − '.join(NAME.get(p.strip(), p.strip()) for p in r.contrast.split(' - '))}"
           for _, r in t.iterrows()]
    ax.set_yticks(y, lab, fontsize=6.5)
    ax.set_xlabel('Difference (%p)\nthick: 90% CI, thin: 95% CI, band: ±3%p equivalence margin')
    save(fig, 'fig_x1_equivalence')


def fig_x2():
    f, g = RES / 'x2_cells.csv', RES / 'x2_dt_sensitivity.csv'
    if not f.exists():
        return
    t = pd.read_csv(f)
    fig, axes = plt.subplots(1, 2, figsize=(130 * MM, 55 * MM), sharey=True)
    y = np.arange(len(t))[::-1]
    for yi, (_, r) in zip(y, t.iterrows()):
        c = COL.get(r.variant, INK2)
        axes[0].errorbar(r.real_acc, yi, xerr=[[r.real_acc - r.real_lo], [r.real_hi - r.real_acc]],
                         fmt=MRK.get(r.variant, 'o'), color=c, ms=5, lw=1.3, capsize=0)
    axes[0].set_yticks(y, [NAME.get(v, v) for v in t.variant])
    axes[0].set_xlabel('Real-image accuracy (95% CI)')
    if g.exists():
        s = pd.read_csv(g)
        s = s[s.probe == 'all_1s']
        rng = np.random.default_rng(0)
        for yi, v in zip(y, t.variant):
            vals = s[s.variant == v].flip_pct.values
            axes[1].plot(vals, yi + rng.uniform(-0.18, 0.18, len(vals)), MRK.get(v, 'o'), color=COL.get(v, INK2),
                         ms=3, alpha=0.7, mew=0)
        axes[1].set_xlabel('Decisions flipped at Δt = 1 s (%)\n(one point per seed)')
    save(fig, 'fig_x2_structural_cells')


def fig_x4():
    f = RES / 'x4_adapt.csv'
    if not f.exists():
        return
    t = pd.read_csv(f)
    order = ['none', 'fstd', 'coral', 'adabn', 'adabn_sym', 'pseudo'] + [f'fewshot_N{n}' for n in (1, 2, 4, 8, 96)]
    order = [o for o in order if o in set(t.method)]
    lab = {'none': 'sim\nonly', 'fstd': 'feature\nstd.', 'coral': 'CORAL', 'adabn': 'AdaBN\nreal', 'adabn_sym': 'AdaBN\nboth*',
           'pseudo': 'pseudo-\nlabel'}
    lab.update({f'fewshot_N{n}': f'N={n}' for n in (1, 2, 4, 8, 96)})
    fig, ax = plt.subplots(figsize=(130 * MM, 62 * MM))
    pos = np.arange(len(order))
    for i, a in enumerate(jc.BASE_MODELS):
        g = t[t.arch == a].set_index('method').reindex(order)
        ax.errorbar(pos + (i - 1.5) * 0.08, g.acc, yerr=[g.acc - g.lo, g.hi - g.acc], fmt=MRK[a], color=COL[a],
                    ms=4, lw=1.2, capsize=0, label=NAME[a])
    nlf = sum(o in lab and not o.startswith('fewshot') for o in order)
    ax.axvline(nlf - 0.5, color=INK2, lw=0.8, ls=':')
    tr = ax.get_xaxis_transform()
    ax.text(nlf / 2 - 0.5, 1.02, 'no real labels', ha='center', va='bottom', fontsize=6.5, color=INK2, transform=tr)
    ax.text(nlf + (len(order) - nlf) / 2 - 0.5, 1.02, 'N labelled real sequences', ha='center', va='bottom',
            fontsize=6.5, color=INK2, transform=tr)
    ax.set_xticks(pos, [lab[o] for o in order], fontsize=6.5)
    ax.set_ylabel('Held-out real-image accuracy')
    ax.legend(fontsize=6.5, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.08))
    save(fig, 'fig_x4_adaptation')


def fig_x5():
    f = RES / 'x5_encoders.csv'
    if not f.exists():
        return
    t = pd.read_csv(f)
    order = [e for e in ['mobilenetv2', 'resnet18', 'resnet50', 'dinov2_s14', 'dinov2_b14', 'clip_b16'] if e in set(t.encoder)]
    lab = {'mobilenetv2': 'MobileNetV2', 'resnet18': 'ResNet-18', 'resnet50': 'ResNet-50', 'dinov2_s14': 'DINOv2-S',
           'dinov2_b14': 'DINOv2-B', 'clip_b16': 'CLIP B/16'}
    fig, ax = plt.subplots(figsize=(130 * MM, 60 * MM))
    pos = np.arange(len(order))
    for i, a in enumerate(jc.BASE_MODELS):
        g = t[t.arch == a].set_index('encoder').reindex(order)
        err = None
        if 'real_lo' in g:
            err = [g.real_acc - g.real_lo, g.real_hi - g.real_acc]
        ax.errorbar(pos + (i - 1.5) * 0.08, g.real_acc, yerr=err, fmt=MRK[a], color=COL[a], ms=4, lw=1.2, capsize=0,
                    label=NAME[a])
    ax.set_xticks(pos, [lab[e] for e in order])
    ax.set_ylabel('Real-image accuracy')
    ax.legend(fontsize=6.5, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    save(fig, 'fig_x5_encoders')


def fig_x6():
    f = RES / 'x6_budget.csv'
    if not f.exists():
        return
    t = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(88 * MM, 58 * MM))
    ax.fill_between(t.k, t.rho_p2_5, t.rho_p97_5, color=COL['cfc'], alpha=0.15, lw=0)
    ax.plot(t.k, t.rho_median, 'o-', color=COL['cfc'], ms=4, lw=1.4, label='replay on k recorded sequences')
    ax.axhline(t.rho_sim_closed_loop.iloc[0], color=INK2, lw=0.9, ls='--', label='sim closed-loop success')
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xscale('log', base=2)
    ax.set_xticks(t.k, [str(k) for k in t.k])
    ax.set_xlabel('Recorded real sequences used (k)\n(half left, half right)')
    ax.set_ylabel('Spearman ρ vs real success\n(median, 2.5–97.5%)')
    ax.legend(fontsize=6.5, loc='lower right')
    save(fig, 'fig_x6_replay_budget')


if __name__ == '__main__':
    for fn in (fig_x1, fig_x2, fig_x3, fig_x4, fig_x5, fig_x6):
        try:
            fn()
            print('ok', fn.__name__)
        except Exception as ex:
            print('failed', fn.__name__, type(ex).__name__, ex)
