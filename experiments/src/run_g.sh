#!/bin/bash
# G round (docs/07_보완진단설계_사전고정.md §15): inference, B, encoder cost, then the reproduction checks.
# The main analysis is a separate step (`analyze_g.py main`), which refuses to run unless every check passed.
# Usage: bash run_g.sh <cuda device> [n processes on that device]      (GPU 1 is never used)
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=/ssd1/choi/drone/experiments/.pylib OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TQDM_DISABLE=1
PY=$HOME/anaconda3/envs/df/bin/python
DEV=${1:-cuda:0}
NS=${2:-4}
if [ "$DEV" = "cuda:1" ]; then echo "GPU 1 is reserved for other measurements" >&2; exit 1; fi
LOG=../logs/g
mkdir -p "$LOG"
echo "[$(date +%F' '%T)] start $DEV x$NS" >> "$LOG/g_all.log"
for k in $(seq 0 $((NS - 1))); do
  $PY g_eval.py "$DEV" "$k" "$NS" >> "$LOG/g_eval_$k.log" 2>&1 &
done
$PY g_smooth.py "$DEV" >> "$LOG/g_smooth.log" 2>&1 &
wait
echo "[$(date +%F' '%T)] inference done" >> "$LOG/g_all.log"
$PY g_cost.py >> "$LOG/g_cost.log" 2>&1
echo "[$(date +%F' '%T)] cost done" >> "$LOG/g_all.log"
$PY analyze_g.py check > "$LOG/g_check.log" 2>&1 || true
echo "[$(date +%F' '%T)] checks done (see results/g_check.csv)" >> "$LOG/g_all.log"
