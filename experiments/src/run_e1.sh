#!/bin/bash
# E1 round (docs/10_E1설계_사전고정.md §8): train SF-MLP (CPU), replay and per-decision outputs (GPU), checks, analysis.
# Usage: bash run_e1.sh train [n parallel]   |   bash run_e1.sh eval <cuda device>   |   bash run_e1.sh analyze
# GPU 1 is never used. Every step skips outputs that already exist.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$(cd .. && pwd)/.pylib" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TQDM_DISABLE=1
PY=${PY:-$HOME/anaconda3/envs/df/bin/python}
LOG=../logs/e1
mkdir -p "$LOG"
case "${1:-}" in
  train)
    P=${2:-15}
    echo "[$(date +%F' '%T)] train start P=$P" >> "$LOG/e1_all.log"
    seq 100 129 | xargs -P "$P" -I{} $PY train_e1.py --variant sf_mlp --seed {} >> "$LOG/e1_train.log" 2>&1
    echo "[$(date +%F' '%T)] train done" >> "$LOG/e1_all.log" ;;
  eval)
    DEV=${2:-cuda:0}
    if [ "$DEV" = "cuda:1" ]; then echo "GPU 1 is reserved for other measurements" >&2; exit 1; fi
    echo "[$(date +%F' '%T)] eval start $DEV" >> "$LOG/e1_all.log"
    $PY e1_eval.py "$DEV" >> "$LOG/e1_eval.log" 2>&1
    echo "[$(date +%F' '%T)] eval done" >> "$LOG/e1_all.log" ;;
  analyze)
    $PY analyze_e1.py check > "$LOG/e1_check.log" 2>&1
    $PY analyze_e1.py main > "$LOG/e1_main.log" 2>&1
    echo "[$(date +%F' '%T)] analysis done" >> "$LOG/e1_all.log" ;;
  *) echo "usage: run_e1.sh train [P] | eval <device> | analyze" >&2; exit 2 ;;
esac
