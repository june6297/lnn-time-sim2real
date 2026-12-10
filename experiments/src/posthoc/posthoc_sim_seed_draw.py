"""Post hoc descriptive check (docs/09_모의심사.md B6; not part of any round's fixed plan).

Question: were the flown checkpoints (seeds 42-45) of the two time-input policies better draws in simulation than the
30-seed distribution of the same policy? Used in Section 5.1 to explain the simulated closed-loop gap without Δt.

  * simulated offline accuracy (29 test episodes, clean, sequence mean) of seeds 100-129 per policy:
    mean, SD, min, max (artifacts/eval/{sf,lstm,lstm_dt,cfc}_seed1xx.pkl)
  * the same for the four flown checkpoints (artifacts/eval/orig_<model>_seed4x.pkl), checked against
    results/rq4_proxy.csv (sim_offline_acc)
  * rank of each flown checkpoint within the 30 seeds (number of the 30 seeds below it)
  * Spearman rho across the 16 flown checkpoints between simulated offline accuracy and simulated closed-loop success
    (and real flight success, for reference)
  * the real-replay counterpart (clean real accuracy, flown mean vs 30-seed mean)
Output: results/posthoc/posthoc_sim_seed_draw.json. Descriptive; no test of the seed draw itself.
Run: python posthoc_sim_seed_draw.py   (from experiments/src/posthoc, PYTHONPATH as in the README)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jcommon as jc  # noqa: E402

MODELS = {'single_frame': 'sf', 'lstm': 'lstm', 'lstm_dt': 'lstm_dt', 'cfc': 'cfc'}


def clean_acc(path, domain):
    d = pd.read_pickle(path)
    return float(d[(d.domain == domain) & (d.cond == 'clean')].acc.mean())


def main():
    q = pd.read_csv(jc.J / 'results' / 'rq4_proxy.csv')
    out = dict(note='post hoc descriptive (docs/09 B6)', models={})
    for m, v in MODELS.items():
        r = {}
        for dom in ('sim', 'real'):
            seeds30 = np.array([clean_acc(jc.EVAL_DIR / f'{v}_seed{s}.pkl', dom) for s in jc.X_SEEDS])
            flown = np.array([clean_acc(jc.EVAL_DIR / f'orig_{m}_seed{s}.pkl', dom) for s in jc.ORIG_SEEDS])
            r[dom] = dict(seeds100_129_mean=seeds30.mean(), seeds100_129_sd=seeds30.std(ddof=1),
                          seeds100_129_min=seeds30.min(), seeds100_129_max=seeds30.max(),
                          flown_mean=flown.mean(), flown=dict(zip(map(str, jc.ORIG_SEEDS), flown.tolist())),
                          flown_rank_below=dict(zip(map(str, jc.ORIG_SEEDS),
                                                    [int((seeds30 < f).sum()) for f in flown])),
                          flown_minus_30seed_pp=100 * (flown.mean() - seeds30.mean()))
        qm = q[q.model == m].set_index('seed').loc[jc.ORIG_SEEDS]
        r['check_rq4_proxy_sim_offline_max_abs_diff'] = float(np.max(np.abs(qm.sim_offline_acc.values -
                                                                            np.array(list(r['sim']['flown'].values())))))
        r['sim_closed_loop_success_flown_mean'] = float(qm.sim_cl_success.mean())
        out['models'][m] = r
    rho, p = stats.spearmanr(q.sim_offline_acc, q.sim_cl_success)
    rho_r, p_r = stats.spearmanr(q.sim_offline_acc, q.real_success)
    out['spearman_sim_offline_vs_sim_closed_loop'] = dict(rho=rho, p=p, n=len(q))
    out['spearman_sim_offline_vs_real_success'] = dict(rho=rho_r, p=p_r, n=len(q))
    dst = jc.J / 'results' / 'posthoc' / 'posthoc_sim_seed_draw.json'
    json.dump(out, open(dst, 'w'), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
