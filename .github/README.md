# Do Liquid Neural Networks Use Time?

**Offline experiments for a controlled sim-to-real study of monocular drone obstacle avoidance**

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)
![ncps](https://img.shields.io/badge/ncps-1.0.1-6f42c1)
![Status](https://img.shields.io/badge/status-manuscript%20under%20review-lightgrey)

> Research code for a journal manuscript under review. It extends the closed-loop study of the first author's
> M.S. thesis with offline experiments. Data, checkpoints and results are not part of this repository.

---

## Overview

Liquid neural networks, such as the liquid time-constant network (LTC) and its closed-form approximation (CfC), are
often credited with robustness in vision-based drone navigation, in part because of their continuous-time handling
of the interval between frames (Δt). Replacing a standard recurrent cell with a liquid cell changes several things at
once, however: how Δt enters the update, how past observations are combined, and how each input is mapped to the
state.

This repository contains the experiments that separate these factors in a sim-to-real imitation-learning pipeline for
monocular obstacle avoidance with a hexacopter. All policies share one frozen image encoder, one training set and
one controller, and differ only in how they map a decision window of at most ten frames (and, for some, Δt) to a
left or right avoidance direction.

| | Research question |
|---|---|
| **Q1** | Does time awareness, the use of Δt, help sim-to-real transfer? |
| **Q2** | If not, where does the advantage of liquid cells come from? |
| **Q3** | What, then, limits transfer, and how can it be reduced? |

All experiments are **offline**: policies are retrained and evaluated on a *common-input replay* of recorded real
flights that follows the on-board execution semantics. Every checkpoint receives identical frames, drop masks and
Δt values, so comparisons between policies are paired at the frame level.

## Pipeline

```mermaid
flowchart LR
    SIM["Gazebo demonstrations<br/>(LiDAR expert labels)"] --> ENC["Frozen image encoder<br/>MobileNetV2 · ResNet · DINOv2 · CLIP"]
    REAL["Recorded real flights<br/>(every input opportunity)"] --> ENC
    ENC --> POL["Policies<br/>SF · SF-MLP · LSTM · LSTM+Δt<br/>CfC · CfC-pure · LTC · decay LSTM"]
    POL --> REP["Common-input replay<br/>same frames, masks and Δt"]
    REP --> T["Q1 · Δt diagnostics<br/>timing perturbations"]
    REP --> M["Q2 · window-mean baseline<br/>past-input interventions"]
    REP --> V["Q3 · appearance remedies<br/>replay-based screening"]
```

## Policies and the role of Δt

| Policy | Temporal processing of the decision window | How Δt enters |
|---|---|---|
| SF | Linear layer on the last frame | Not used |
| WM-SF | Mean of the SF output over the window (training-free) | Not used |
| SF-MLP | One hidden layer (64 units, scaled tanh) and a linear layer on the last frame | Not used |
| LSTM | One-layer LSTM | Not used |
| LSTM+Δt | LSTM with Δt as an extra input | Input channel |
| CfC | ncps CfC, default mode | Gate that mixes two candidate states |
| CfC-pure | ncps CfC, pure mode | Exponent of the closed-form update |
| LTC | Liquid time-constant network | ODE integration time |
| Decay LSTM | LSTM with pre-step state decay (GRU-D / T-LSTM style) | Multiplicative decay of the states |
| Constant-Δt variants | LSTM+Δt, CfC, CfC-pure and LTC | Magnitude removed in training and testing |

The thesis models (SF, LSTM, LSTM+Δt, CfC) are defined in [`models.py`](../inputs/v2/src/models.py), the cells added
to them in [`models_j.py`](../experiments/src/models_j.py), and SF-MLP in [`models_e1.py`](../experiments/src/models_e1.py).

## Experiment rounds

The experiments ran in three training rounds, a diagnostic round without training and a final round that adds a
nonlinear single-frame baseline. For each round, the
hypotheses, conditions, metrics, contrasts and decision criteria were fixed in dated documents before the round was
run; analyses added after results were seen are marked as post hoc in the code.

| Round | Content | Runner | Analysis |
|---|---|---|---|
| **First** | Timing perturbations (independent and burst frame loss, frame-rate reduction, time-stamp jitter), Δt probes, temporal and appearance augmentation | – | `analyze.py` |
| **X1–X6** | X1 many seeds with constant-Δt variants · X2 cells with Δt in the state update · X3 positive control in which Δt is necessary · X4 label-free adaptation and few labelled sequences · X5 alternative encoders · X6 how many recordings replay screening needs | `run_x.sh`, `run_x_all.sh` | `analyze_x.py`, `figures_x.py` |
| **F1–F4** | F1 constant-Δt training of CfC-pure and LTC · F2 window-mean single-frame baseline · F3 DINOv2-S combined with adaptation · F4 window mean on the adaptation models | `run_f.sh`, `run_f4.sh` | `analyze_f.py`, `figures_f.py` |
| **G** (diagnostic) | Decision-level Δt probes · window-mean and exponentially weighted variants · past-input interventions · window truncation · error overlap · encoder and policy-head cost | `run_g.sh` | `analyze_g.py` |
| **E1** (final) | Nonlinear single-frame baseline SF-MLP and its window mean (WM-SF-MLP) | `run_e1.sh` | `analyze_e1.py` |

## Repository layout

```
experiments/src/
├── jcommon.py            shared paths, variants and seeds (resolves everything from the project root)
├── models_j.py           CfC-pure, LTC, decay LSTM and the Δt-only control
├── models_e1.py          SF-MLP, the nonlinear single-frame baseline (final round)
├── extract_*.py          frozen-encoder features (MobileNetV2, augmentation, AdaBN, ResNet, DINOv2, CLIP)
├── train_*.py, adapt.py  training, few labelled sequences, label-free adaptation
├── stress_eval.py        common-input replay under timing perturbations and Δt probes
├── xeval.py, posctrl.py, dt_sensitivity.py, window_avg_*.py, g_*.py, e1_eval.py   further evaluations
├── analyze*.py, replay_budget.py, fewshot_analyze.py, posthoc/        statistics and reports
├── figures*.py           figures (PNG 300 dpi and PDF)
└── run_*.sh, xjob.sh     runners

inputs/v2/                thesis training pipeline: only the modules imported above, unchanged
├── src/models.py         SF, LSTM, LSTM+Δt and CfC policies
├── src/data.py           episodes, causal decision windows, Δt, frame-loss perturbations, data split
├── src/engine.py         training epoch, prediction and metrics
├── src/feature_cache.py  frozen MobileNetV2 encoder and feature cache
├── src/common.py         configuration, seeding and hashing helpers
└── configs/experiment.json   window size, model sizes and training hyperparameters
```

A script-by-stage table is in [`experiments/src/README.md`](../experiments/src/README.md).

## Requirements

Tested with Python 3.10.19, PyTorch 2.7.1 (CUDA 11.8), torchvision 0.22.1, ncps 1.0.1, timm 0.9.12, NumPy 1.26.4,
SciPy 1.15.3, pandas 2.3.3, scikit-learn 1.7.2, Matplotlib 3.10.7, Pillow 11.3.0 and tqdm.

`ncps` is imported from `experiments/.pylib/ncps`, a link to an existing ncps installation.

## Data and expected layout

The data, extracted features and checkpoints are not tracked; of the thesis training pipeline, only the modules and
the configuration listed above are. The code expects:

```
<project root>/
├── inputs/                        read-only
│   ├── v2/                        thesis training pipeline: src/ and configs/ (tracked),
│   │                              artifacts/{features,checkpoints,manifests}/ (not tracked)
│   ├── dataset/                   simulated demonstrations: labels.csv, images/
│   └── real_experiment/           accepted real flights
└── experiments/
    ├── src/                       this code
    └── artifacts/ results/ figures/ logs/   outputs, created on first run
```

Setting `J_OUT` redirects the outputs (checkpoints, evaluations) to another directory; inputs are always read from
`inputs/` and `experiments/artifacts/features/`.

## Running

```bash
cd experiments/src
export PYTHONPATH=$(pwd)/../.pylib OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TQDM_DISABLE=1

bash run_x_all.sh            # second round, X1–X6
bash run_f.sh                # follow-up round, F1–F3
bash run_f4.sh               # F4
bash run_g.sh cuda:0 4       # diagnostic round: inference, window variants, cost, reproduction checks
python analyze_g.py main     # runs only if every reproduction check passed
bash run_e1.sh train 15      # final round: SF-MLP, seeds 100–129 (CPU, 15 in parallel)
bash run_e1.sh eval cuda:0   # evaluation-path check, replay and per-decision outputs
E1_REPEAT_CKPT=<independently retrained seed-100 checkpoint> python analyze_e1.py check
python analyze_e1.py main    # runs only if every check passed

python analyze_x.py && python analyze_f.py
python figures_x.py && python figures_f.py
```

- The X and F runners skip outputs that already exist, so an interrupted stage can be re-run.
- The runners set `PYTHONPATH` to `experiments/.pylib`; set `PY` to your Python interpreter (the default is the
  environment of the original server).
- `run_g.sh` and `run_e1.sh` refuse `cuda:1`, which was reserved for other measurements on the original server.

## Reproducibility

- **Paired inputs.** Drop masks are drawn from fixed seeds per condition, level and replicate, so every checkpoint
  sees the same frames, masks and Δt values.
- **Deterministic training.** Most models are trained on CPU with deterministic settings; LTC training and feature
  extraction use a GPU.
- **Built-in checks.** `window_avg_check.py` checks the per-frame outputs used by the window mean against the replay
  decisions of the same checkpoints. In the diagnostic round, `g_eval.py` re-runs the replay and `analyze_g.py check`
  must find every stored evaluation reproduced before `analyze_g.py main` will run. In the final round,
  `analyze_e1.py check` requires that the evaluation path of `e1_eval.py` reproduce stored SF evaluations, that an
  independent retraining give identical weights and that the replay decisions match the frame-probability path,
  before `analyze_e1.py main` will run.
- **Seeds.** Training seeds 42–45 are the flown thesis checkpoints; new experiments use seeds 100–129 and 110–114,
  independent of the flights.

## Citation

The manuscript is under review. Citation details will be added on publication.

## License

No license has been granted yet; all rights are reserved until publication.
