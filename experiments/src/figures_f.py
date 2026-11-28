"""Follow-up round figures (F1-F3), English labels, PNG 300 dpi + PDF, 130 mm wide; inputs from analyze_f.py.

fig_f1_smoothing   real-image accuracy (95% CI) of the single-frame model read out at the last frame and averaged
                   over the window, the Δt models, and the leaky cells trained with true / constant Δt
fig_f3_dinov2      held-out real accuracy by adaptation method, MobileNetV2 vs DINOv2-S (pooled over the four models)
Colours: model colours of figures_x.py; filled marker = true Δt, open marker = constant Δt; series are also named
on the axis or in the legend.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from figures import INK, INK2, MM, save
import figures_x as FX

RES = FX.RES
COL = {**FX.COL, 'sf': FX.COL['single_frame'], 'sf_win10': FX.COL['single_frame'], 'cfc_dtc': FX.COL['cfc'],
       'cfc_pure_dtc': FX.COL['cfc_pure'], 'ltc_dtc': FX.COL['ltc']}
MRK = {**FX.MRK, 'sf': FX.MRK['single_frame'], 'sf_win10': '*', 'cfc_dtc': FX.MRK['cfc'],
       'cfc_pure_dtc': FX.MRK['cfc_pure'], 'ltc_dtc': FX.MRK['ltc']}
NAME = {'sf': 'Single-frame (last frame)', 'sf_win10': 'Single-frame, window mean', 'lstm_dt': 'LSTM+Δt',
        'cfc': 'CfC', 'cfc_dtc': 'CfC (Δt const)', 'cfc_pure': 'CfC-pure', 'cfc_pure_dtc': 'CfC-pure (Δt const)',
        'ltc': 'LTC', 'ltc_dtc': 'LTC (Δt const)'}
ORDER = ['sf', 'sf_win10', 'lstm_dt', 'cfc', 'cfc_dtc', 'cfc_pure', 'cfc_pure_dtc', 'ltc', 'ltc_dtc']


def fig_f1():
    f = RES / 'f1_cells.csv'
    if not f.exists():
        return
    t = pd.read_csv(f).set_index('variant')
    order = [v for v in ORDER if v in t.index]
    fig, ax = plt.subplots(figsize=(130 * MM, 7 * MM * len(order) + 16 * MM))
    y = np.arange(len(order))[::-1]
    if 'sf_win10' in t.index:
        m = t.loc['sf_win10', 'real_acc']
        ax.axvspan(m - 0.03, m + 0.03, color='#e4e3df', lw=0)
    for yi, v in zip(y, order):
        r = t.loc[v]
        const = v.endswith('_dtc')
        ax.errorbar(r.real_acc, yi, xerr=[[r.real_acc - r.real_lo], [r.real_hi - r.real_acc]], fmt=MRK[v],
                    color=COL[v], mfc='white' if const else COL[v], mec=COL[v], mew=1.2,
                    ms=8 if v == 'sf_win10' else 5, lw=1.3, capsize=0)
        ax.text(r.real_hi + 0.006, yi, f'{100 * r.real_acc:.1f}', va='center', ha='left', fontsize=6.5, color=INK2)
    ax.set_yticks(y, [NAME[v] for v in order])
    ax.set_xlabel('Real-image accuracy, 30 seeds (95% CI)\nfilled: true Δt; open: constant Δt in training and test\n'
                  'band: window-mean single-frame ± 3%p')
    lo = min(t.loc[order].real_lo.min(), 0.5)
    ax.set_xlim(lo - 0.02, t.loc[order].real_hi.max() + 0.05)
    save(fig, 'fig_f1_smoothing')


def fig_f3():
    f = RES / 'f3_adapt.csv'
    if not f.exists():
        return
    s = pd.read_csv(f)
    s = s[s.arch == 'all']
    order = [m for m in ['none', 'pseudo', 'fewshot_N2', 'fewshot_N4', 'fewshot_N96'] if m in set(s.method)]
    lab = {'none': 'sim\nonly', 'pseudo': 'pseudo-\nlabel', 'fewshot_N2': 'N=2', 'fewshot_N4': 'N=4',
           'fewshot_N96': 'N=96'}
    enc = [('mobilenetv2', 'MobileNetV2', 'o', 'white'), ('dinov2_s14', 'DINOv2-S', 'D', INK)]
    fig, ax = plt.subplots(figsize=(130 * MM, 58 * MM))
    pos = np.arange(len(order))
    for i, (e, name, mk, fc) in enumerate(enc):
        g = s[s.encoder == e].set_index('method').reindex(order)
        if g.acc.isna().all():
            continue
        ax.errorbar(pos + (i - 0.5) * 0.16, g.acc, yerr=[g.acc - g.lo, g.hi - g.acc], fmt=mk, color=INK if fc == INK else INK2,
                    mfc=fc, mec=INK if fc == INK else INK2, mew=1.2, ms=5, lw=1.2, capsize=0, label=name)
        for x, v in zip(pos + (i - 0.5) * 0.16, g.acc):
            ax.text(x + (0.09 if i else -0.09), v, f'{100 * v:.1f}', ha='left' if i else 'right', va='center',
                    fontsize=6.5, color=INK2)
    nlf = sum(m in ('none', 'pseudo') for m in order)
    ax.axvline(nlf - 0.5, color=INK2, lw=0.8, ls=':')
    tr = ax.get_xaxis_transform()
    ax.text(nlf / 2 - 0.5, 1.02, 'no real labels', ha='center', va='bottom', fontsize=6.5, color=INK2, transform=tr)
    ax.text(nlf + (len(order) - nlf) / 2 - 0.5, 1.02, 'N labelled real sequences', ha='center', va='bottom',
            fontsize=6.5, color=INK2, transform=tr)
    ax.set_xticks(pos, [lab[m] for m in order])
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel('Held-out real-image accuracy\n(4 models × 4 folds × 5 seeds, 95% CI)')
    ax.legend(fontsize=6.5, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.08))
    save(fig, 'fig_f3_dinov2_adaptation')


if __name__ == '__main__':
    for fn in (fig_f1, fig_f3):
        try:
            fn()
            print('ok', fn.__name__)
        except Exception as ex:
            print('failed', fn.__name__, type(ex).__name__, ex)
