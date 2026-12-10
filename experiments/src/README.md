# Journal extension experiments (code)

Offline experiments that extend the thesis pipeline: retraining, common-input replay on the recorded real flights, and analysis.
No closed-loop runs. Data, features, checkpoints and results are not in this repository.

## Dependencies

- Thesis training modules (`common`, `data`, `engine`, `models`, `feature_cache`) and `configs/experiment.json`,
  tracked unchanged at `inputs/v2/src/` and `inputs/v2/configs/`.
- Not tracked, expected under the project root (`jcommon.py` resolves every path from there):
  `inputs/dataset/` (sim labels and images), `inputs/real_experiment/` (accepted real flights),
  `inputs/v2/artifacts/manifests/split_seed42.json` (data split), `inputs/v2/artifacts/features/`,
  `inputs/v2/artifacts/checkpoints/`. Outputs go to `experiments/{artifacts,results,figures,logs}/`.
  `analyze_g.py check` also reads `experiments/results/g_expected_values.json`, the expected values of earlier rounds.
- Python 3.10: torch, torchvision, ncps, timm, numpy, scipy, pandas, scikit-learn, matplotlib, Pillow, tqdm.

## Scripts

| Stage | Scripts |
|---|---|
| Shared | `jcommon.py` (paths, variants), `models_j.py` (cells in which Δt acts structurally), `models_e1.py` (E1: nonlinear single-frame baseline SF-MLP) |
| Features | `extract_real.py`, `extract_aug.py`, `extract_adabn.py`, `extract_encoders.py`, `extract_fm.py` |
| Training | `train_j.py`, `train_e1.py` (E1: train_j procedure with the SF-MLP constructor), `train_encoder.py`, `train_fewshot.py`, `adapt.py` |
| Evaluation | `stress_eval.py`, `xeval.py`, `dt_sensitivity.py`, `posctrl.py`, `window_avg_eval.py`, `window_avg_x4.py`, `g_eval.py` (G: per-decision Δt probes and past-input interventions), `g_smooth.py` (G: window-mean and EMA variants), `g_cost.py` (G: encoder and policy-head cost, CPU), `e1_eval.py` (E1: replay and per-decision outputs of SF-MLP, evaluation-path check) |
| Analysis | `analyze.py`, `analyze_x.py`, `analyze_f.py`, `analyze_g.py` (G: `check`, then `main`), `analyze_e1.py` (E1: `check`, then `main`), `fewshot_analyze.py`, `replay_budget.py`, `window_avg_check.py`, `posthoc/` |
| Figures | `figures.py`, `figures_x.py`, `figures_f.py` |
| Runners | `run_x.sh`, `run_x_all.sh` (X1–X6), `run_f.sh` (F1–F3), `run_f4.sh` (F4), `run_g.sh` (G: diagnostic round without training), `run_e1.sh` (E1: `train`, `eval`, `analyze`), `xjob.sh` (job wrapper) |

## Run

```bash
cd experiments/src
export PYTHONPATH=$(pwd)/../.pylib OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TQDM_DISABLE=1   # .pylib/ncps: link to an ncps install
bash run_x_all.sh && bash run_f.sh && bash run_f4.sh   # interpreter: $PY; runners skip outputs that already exist
python analyze_x.py && python analyze_f.py && python figures_x.py && python figures_f.py
bash run_g.sh cuda:0 4      # G round: inference, window variants, cost, reproduction checks (GPU 1 is refused)
python analyze_g.py main    # runs only if every reproduction check passed
bash run_e1.sh train 15 && bash run_e1.sh eval cuda:0   # E1 (GPU 1 is refused)
E1_REPEAT_CKPT=<retrained seed-100 best.pt> python analyze_e1.py check && python analyze_e1.py main
```
