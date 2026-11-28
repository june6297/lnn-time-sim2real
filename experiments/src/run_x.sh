#!/usr/bin/env bash
# Second-round experiments (journal/03_추가실험설계_사전고정.md). Run from anywhere:
#   bash run_x.sh <stage> [<stage> ...]        stages run in the order given; every job skips finished outputs,
#                                              so a stage can be re-run after an interruption.
# Stages (recommended order; cpu* and gpu* stages of different experiments may overlap):
#   check     environment, free CPU/GPU, inputs
#   train     X1 seeds 110-129 (6 variants, 120 models) + X2 cells seeds 100-129 (90 models)        [CPU]
#   posctrl   X3 Δt-only ceiling + 8 architectures x seeds 100-109 (80 models)                      [CPU]
#   eval      stress evaluation of all new X1/X2 checkpoints + X2 Δt sensitivity                    [GPU]
#   x4prep    AdaBN features per fold                                                              [GPU]
#   x4        base (20) + CORAL (80) + few-shot N=1,2,4,8,96 (320), then pseudo-labels (80)        [CPU]
#   x5prep    DINOv2-S/B and CLIP features                                                         [GPU]
#   x5        5 encoders x 4 models x seeds 100-109 (200) with the X5 stress conditions            [CPU]
#   x6        replay budget                                                                        [CPU]
#   analyze   analyze_x.py + figures_x.py -> results/report_x.md, figures/fig_x*
# Environment overrides: P (parallel CPU jobs, default 96), GPU (default cuda:3), J_OUT (smoke-test output dir).
set -euo pipefail
SRC=$(cd "$(dirname "$0")" && pwd)
J=$(dirname "$SRC")
PY=${PY:-$HOME/anaconda3/envs/df/bin/python}
P=${P:-96}
GPU=${GPU:-cuda:3}
LOG=$J/logs
mkdir -p "$LOG" "$J/.pylib"
# ncps 1.0.1 from the drone environment (CfC output identical to 0.0.2, checked in the first round)
[ -e "$J/.pylib/ncps" ] || ln -s "$HOME/anaconda3/envs/drone/lib/python3.10/site-packages/ncps" "$J/.pylib/ncps"
export PYTHONPATH="$J/.pylib" TORCH_HOME="$HOME/.cache/torch" TQDM_DISABLE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$SRC"

pool() {  # pool <name> <jobfile>: run one command per line, P at a time
  local name=$1 jobs=$2
  echo "[$(date +%T)] $name: $(wc -l < "$jobs") jobs, P=$P" | tee -a "$LOG/x_$name.log"
  xargs -P "$P" -I{} bash -c '{}' < "$jobs" >> "$LOG/x_$name.log" 2>&1 || {
    echo "[$(date +%T)] $name: some jobs failed - see $LOG/x_$name.log" | tee -a "$LOG/x_$name.log"; return 1; }
  echo "[$(date +%T)] $name: done" | tee -a "$LOG/x_$name.log"
}

stage_check() {
  "$PY" -c "import torch, ncps, timm, sklearn; print('torch', torch.__version__, 'ncps', ncps.__version__, 'timm', timm.__version__)"
  nproc --all; uptime
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
  ls "$J/artifacts/features"
}

stage_train() {
  local f; f=$(mktemp)
  for s in $(seq 100 129); do echo "$PY train_j.py --variant ltc --seed $s"; done > "$f"   # longest first
  for s in $(seq 100 129); do for v in cfc_pure lstm_decay; do echo "$PY train_j.py --variant $v --seed $s"; done; done >> "$f"
  for s in $(seq 110 129); do for v in sf lstm lstm_dt cfc lstm_dtc cfc_dtc; do
    echo "$PY train_j.py --variant $v --seed $s"; done; done >> "$f"
  pool train "$f"
}

stage_posctrl() {
  "$PY" posctrl.py ceiling | tee -a "$LOG/x_posctrl.log"
  local f; f=$(mktemp)
  for s in $(seq 100 109); do echo "$PY posctrl.py train --arch ltc --seed $s"; done > "$f"
  for s in $(seq 100 109); do for a in single_frame lstm lstm_dt cfc cfc_pure lstm_decay dt_only; do
    echo "$PY posctrl.py train --arch $a --seed $s"; done; done >> "$f"
  pool posctrl "$f"
}

stage_eval() {
  local only=sf,lstm,lstm_dt,cfc,lstm_dtc,cfc_dtc,cfc_pure,ltc,lstm_decay n=${EVAL_SHARDS:-3}
  echo "[$(date +%T)] eval: $n shards on $GPU" | tee -a "$LOG/x_eval.log"
  for i in $(seq 0 $((n - 1))); do "$PY" stress_eval.py "$GPU" "$i" "$n" "$only" >> "$LOG/x_eval_shard$i.log" 2>&1 & done
  wait
  "$PY" dt_sensitivity.py "$GPU" x2 >> "$LOG/x_eval.log" 2>&1
  echo "[$(date +%T)] eval: done" | tee -a "$LOG/x_eval.log"
}

stage_x4prep() { "$PY" extract_adabn.py "$GPU" 2>&1 | tee -a "$LOG/x_x4prep.log"; }

stage_x4() {
  local f; f=$(mktemp)
  for s in 110 111 112 113 114; do for a in single_frame lstm lstm_dt cfc; do
    echo "$PY adapt.py base --arch $a --seed $s"; done; done > "$f"
  for s in 110 111 112 113 114; do for a in single_frame lstm lstm_dt cfc; do for fo in 42 43 44 45; do
    echo "$PY adapt.py coral --arch $a --fold $fo --seed $s"
    for n in 1 2 4 8 96; do
      echo "$PY train_fewshot.py --arch $a --fold $fo --n_real $n --seed $s --out_dir ${J_OUT:-$J/artifacts}/x4/fewshot"
    done; done; done; done >> "$f"
  pool x4 "$f"
  f=$(mktemp)
  for s in 110 111 112 113 114; do for a in single_frame lstm lstm_dt cfc; do for fo in 42 43 44 45; do
    [ -e "${J_OUT:-$J/artifacts}/x4/pseudo_${a}_fold${fo}_seed${s}.json" ] || echo "$PY adapt.py pseudo --arch $a --fold $fo --seed $s"
  done; done; done > "$f"
  pool x4_pseudo "$f"
}

stage_x5prep() { "$PY" extract_fm.py "$GPU" 2>&1 | grep -v -i warning | tee -a "$LOG/x_x5prep.log"; }

stage_x5() {
  local f; f=$(mktemp)
  for e in resnet50 dinov2_b14 clip_b16 resnet18 dinov2_s14; do for s in $(seq 100 109); do
    for a in single_frame lstm lstm_dt cfc; do
      echo "$PY train_encoder.py --encoder $e --arch $a --seed $s --x5"; done; done; done > "$f"
  pool x5 "$f"
}

stage_x6() { "$PY" replay_budget.py 2000 2>&1 | tee -a "$LOG/x_x6.log"; }

stage_analyze() {
  "$PY" analyze_x.py > "$LOG/x_analyze.log" 2>&1
  "$PY" figures_x.py 2>&1 | tee -a "$LOG/x_analyze.log"
  echo "report: ${J_OUT:-$J/results}/report_x.md"
}

[ $# -ge 1 ] || { sed -n 2,20p "$0"; exit 1; }
for st in "$@"; do "stage_$st"; done
