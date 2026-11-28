"""Journal figures from journal/results (English labels). PNG 300 dpi + PDF in journal/figures/."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

import jcommon as jc

RES, FIG = jc.J / 'results', jc.J / 'figures'
FIG.mkdir(exist_ok=True)
COL = {'cfc': '#2a78d6', 'lstm_dt': '#eb6834', 'lstm': '#1baf7a', 'single_frame': '#eda100'}
MRK = {'cfc': 'o', 'lstm_dt': 's', 'lstm': '^', 'single_frame': 'D'}
NAME = {'cfc': 'CfC', 'lstm_dt': 'LSTM+Δt', 'lstm': 'LSTM', 'single_frame': 'Single-frame'}
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                     'legend.frameon': False, 'savefig.dpi': 300, 'font.family': 'DejaVu Sans'})
MM = 1 / 25.4
LABEL = {'sf': 'Single-frame', 'lstm': 'LSTM', 'lstm_dt': 'LSTM+Δt', 'cfc': 'CfC',
         'lstm_dtc': 'LSTM+Δt (Δt const)', 'cfc_dtc': 'CfC (Δt const)',
         'lstm+TA': 'LSTM +TA', 'lstm_dt+TA': 'LSTM+Δt +TA', 'cfc+TA': 'CfC +TA',
         'sf+AA': 'Single-frame +AA', 'lstm+AA': 'LSTM +AA', 'lstm_dt+AA': 'LSTM+Δt +AA', 'cfc+AA': 'CfC +AA',
         'lstm+AA+TA': 'LSTM +AA+TA', 'lstm_dt+AA+TA': 'LSTM+Δt +AA+TA', 'cfc+AA+TA': 'CfC +AA+TA'}
GROUPS = [('Baseline', ['sf', 'lstm', 'lstm_dt', 'cfc']), ('Δt ablation', ['lstm_dtc', 'cfc_dtc']),
          ('Temporal aug.', ['lstm+TA', 'lstm_dt+TA', 'cfc+TA']),
          ('Appearance aug.', ['sf+AA', 'lstm+AA', 'lstm_dt+AA', 'cfc+AA']),
          ('Both', ['lstm+AA+TA', 'lstm_dt+AA+TA', 'cfc+AA+TA'])]


def save(fig, name):
    fig.savefig(FIG / f'{name}.png', bbox_inches='tight')
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)


def fig_accuracy():
    t = pd.read_csv(RES / 'variant_table.csv').set_index('variant')
    fig, ax = plt.subplots(figsize=(120 * MM, 105 * MM))
    y, ticks, labels = 0, [], []
    for gname, vs in GROUPS:
        ax.text(0.405, y - 0.15, gname, fontsize=7.5, color=INK2, fontweight='bold', va='bottom')
        y += 0.55
        for v in vs:
            arch = jc.VARIANTS[v][0]
            r = t.loc[v]
            ax.plot([r.real_acc, r.sim_acc], [y, y], color=GRID, lw=2, zorder=1)
            ax.errorbar(r.real_acc, y, xerr=[[r.real_acc - r.real_acc_lo], [r.real_acc_hi - r.real_acc]],
                        fmt=MRK[arch], color=COL[arch], ms=5, lw=1, capsize=0, zorder=3)
            ax.plot(r.sim_acc, y, MRK[arch], mfc='white', mec=COL[arch], ms=5, mew=1.2, zorder=3)
            ticks.append(y)
            labels.append(LABEL[v])
            y += 1
        y += 0.35
    ax.set_yticks(ticks, labels)
    ax.invert_yaxis()
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel('Decision accuracy (clean)')
    ax.plot([], [], 'o', color=INK2, ms=5, label='Real images (128 flights), mean of 10 seeds, 95% CI')
    ax.plot([], [], 'o', mfc='white', mec=INK2, ms=5, label='Sim test episodes')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7)
    ax.grid(axis='y', visible=False)
    save(fig, 'fig_accuracy_by_variant')


def fig_degradation():
    c = pd.read_csv(RES / 'degradation_curves.csv')
    fams = [('iid', 'Independent drop rate', [0, .1, .2, .3, .4, .5, .6, .7]),
            ('burst', 'Burst length (frames)', [0, 2, 4, 6, 8]),
            ('stride', 'Frame-rate divisor k (10/k Hz)', [1, 2, 3, 4]),
            ('jitter', 'Timestamp jitter σ (ms)', [0, 10, 25, 50])]
    fig, axes = plt.subplots(2, 4, figsize=(180 * MM, 95 * MM), sharey='row')
    for row, dom in enumerate(['real', 'sim']):
        for col, (fam, xl, xs) in enumerate(fams):
            ax = axes[row, col]
            for v, ls in [('sf', '-'), ('lstm', '-'), ('lstm_dt', '-'), ('cfc', '-'),
                          ('lstm+TA', '--'), ('lstm_dt+TA', '--'), ('cfc+TA', '--')]:
                arch = jc.VARIANTS[v][0]
                base = c[(c.variant == v) & (c.domain == dom) & (c.cond == 'clean')]
                d = c[(c.variant == v) & (c.domain == dom) & (c.cond == fam)].sort_values('level')
                m = np.r_[base['mean'].values, d['mean'].values]
                s = np.r_[base['std'].values, d['std'].values]
                n = np.r_[base['count'].values, d['count'].values]
                h = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)
                ax.plot(xs, m, ls, color=COL[arch], marker=MRK[arch], ms=3.5, lw=1.4 if ls == '-' else 1.1,
                        mfc=COL[arch] if ls == '-' else 'white')
                if ls == '-':
                    ax.fill_between(xs, m - h, m + h, color=COL[arch], alpha=0.07, lw=0)
            ax.set_xticks([0, .2, .4, .6] if fam == 'iid' else xs)
            if row == 1:
                ax.set_xlabel(xl)
            if col == 0:
                ax.set_ylabel(f'{"Real-image" if dom == "real" else "Sim-test"} accuracy')
    for arch in ['single_frame', 'lstm', 'lstm_dt', 'cfc']:
        axes[0, 0].plot([], [], '-', color=COL[arch], marker=MRK[arch], ms=3.5, label=NAME[arch])
    axes[0, 0].plot([], [], '--', color=INK2, marker='o', mfc='white', ms=3.5, label='+ temporal aug. (TA)')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', ncol=5, fontsize=7,
               bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, 'fig_temporal_stress')


def fig_proxy():
    p = pd.read_csv(RES / 'rq4_proxy.csv')
    cols = [('sim_offline_acc', 'Sim offline test accuracy'), ('sim_cl_success', 'Sim closed-loop success'),
            ('real_replay_acc_notown', 'Real-image replay accuracy\n(own flights excluded)')]
    fig, axes = plt.subplots(1, 3, figsize=(180 * MM, 58 * MM), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (c, xl) in zip(axes, cols):
        for m in jc.BASE_MODELS:
            q = p[p.model == m]
            ax.plot(q[c], q.real_success + rng.uniform(-0.012, 0.012, len(q)), MRK[m], color=COL[m], ms=5,
                    mec='white', mew=0.6, label=NAME[m])
        rho, pv = stats.spearmanr(p[c], p.real_success)
        ax.set_title(f'Spearman ρ = {rho:+.2f} (p = {pv:.3f})', fontsize=7.5, color=INK2)
        ax.set_xlabel(xl)
    axes[0].set_ylabel('Real closed-loop success\n(8 flights per checkpoint)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=4, fontsize=7,
               bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, 'fig_preflight_proxy')


if __name__ == '__main__':
    fig_accuracy()
    fig_degradation()
    fig_proxy()
    print('figures in', FIG)
