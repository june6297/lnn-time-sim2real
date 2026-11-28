"""EXPLORATORY: summarise sim + N real sequences (leave-one-flight-block-out) and draw the curve figure."""
import glob
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import jcommon as jc
from figures import COL, MRK, NAME, INK2, MM, save

rows = []
for f in glob.glob(str(jc.ART / 'fewshot/*.json')):
    d = json.load(open(f))
    for r in d['rows']:
        rows.append(dict(arch=d['arch'], fold=d['fold'], n_real=d['n_real'], seed=d['seed'], **r))
df = pd.DataFrame(rows)
# unit: (fold, seed) -> mean over the 32 held-out sequences
u = df.groupby(['arch', 'n_real', 'fold', 'seed'])[['acc', 'first', 'majority']].mean().reset_index()
rng = np.random.default_rng(1)
out = []
for (arch, n), g in u.groupby(['arch', 'n_real']):
    v = g.acc.values
    bs = [rng.choice(v, len(v)).mean() for _ in range(10000)]
    out.append(dict(arch=arch, n_real=n, acc=v.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                    first=g['first'].mean(), majority=g.majority.mean(), units=len(v),
                    acc_fold42=g[g.fold == 42].acc.mean(), acc_fold43_45=g[g.fold != 42].acc.mean()))
t = pd.DataFrame(out)
t.to_csv(jc.J / 'results/fewshot_summary.csv', index=False)
pd.set_option('display.width', 200)
print((t.set_index(['arch', 'n_real'])[['acc', 'lo', 'hi', 'first', 'majority', 'acc_fold42', 'acc_fold43_45']] * 100).round(1))

fig, ax = plt.subplots(figsize=(88 * MM, 62 * MM))
xs = [0, 4, 8, 16, 32, 96]
pos = np.arange(len(xs))
for i, arch in enumerate(['single_frame', 'lstm', 'lstm_dt', 'cfc']):
    g = t[t.arch == arch].set_index('n_real').loc[xs]
    off = (i - 1.5) * 0.06
    ax.errorbar(pos + off, g.acc, yerr=[g.acc - g.lo, g.hi - g.acc], color=COL[arch], marker=MRK[arch], ms=4,
                lw=1.3, capsize=0, label=NAME[arch])
ax.set_xticks(pos, [str(x) for x in xs])
ax.set_xlabel('Labelled real sequences added to sim training\n(from the other three flight blocks)')
ax.set_ylabel('Held-out real-image accuracy')
ax.legend(fontsize=6.5, ncol=2, loc='lower right')
save(fig, 'fig_real_data_adaptation')
