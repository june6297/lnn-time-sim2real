#!/usr/bin/env bash
# Follow-up round F1-F3 (03_추가실험설계_사전고정.md §9), 2026-11-19.
#   GPU (0, 2, 3)  F1 ltc_dtc training, 10 processes per GPU (as X2 ltc); F2 window averaging; then stress evaluation
#                  of the F1 checkpoints (2 shards per GPU). GPU 1 is left free (other measurements run there).
#   CPU pool       F1 cfc_pure_dtc (30) + F3 DINOv2-S none (20) / few-shot N = 96, 4, 2 (240) / pseudo (80),
#                  longest first; pseudo jobs wait for their sim-only model.
#   then           analyze_f.py, figures_f.py
# Re-running is safe: every job skips finished outputs.   Usage: bash run_f.sh [pid to wait for]   (P = CPU jobs)
set -uo pipefail
SRC=$(cd "$(dirname "$0")" && pwd)
J=$(dirname "$SRC")
PY=${PY:-$HOME/anaconda3/envs/df/bin/python}
P=${P:-84}
GPUS=(cuda:0 cuda:2 cuda:3)
ART=$J/artifacts
LOG=$J/logs
MK=$LOG/markers_f
XL=$LOG/f_jobs            # xjob.sh done / failed lists of this round (separate from the X1-X6 lists)
mkdir -p "$LOG" "$MK" "$XL"
export PYTHONPATH="$J/.pylib" TORCH_HOME="$HOME/.cache/torch" TQDM_DISABLE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 XLOG=$XL
cd "$SRC"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/f_all.log"; }
X="bash $SRC/xjob.sh"
E=dinov2_s14
FD=$ART/x4_$E

if [ $# -ge 1 ]; then
  say "waiting for pid $1 to exit"
  while kill -0 "$1" 2>/dev/null; do sleep 10; done
fi
say "start: P=$P GPUs=${GPUS[*]}"

# ---------------- GPU: F2 window averaging (minutes), then F1 LTC training ----------------
( $PY window_avg_eval.py "${GPUS[0]}" > "$LOG/f_win10.log" 2>&1; echo "[$(date +%T)] F2 window averaging exit $?" >> "$LOG/f_all.log" ) &
QG=$LOG/f_queue_ltc.txt
i=0
for s in $(seq 100 129); do echo "$X - - $PY train_j.py --variant ltc_dtc --seed $s --device ${GPUS[$((i % 3))]}"; i=$((i + 1)); done > "$QG"
( xargs -d '\n' -P 30 -I{} bash -c '{}' < "$QG" >> "$LOG/f_ltc.log" 2>&1; echo "[$(date +%T)] ltc_dtc queue finished" >> "$LOG/f_all.log"; touch "$MK/ltc" ) &

# ---------------- CPU queue (longest first) ----------------
Q=$LOG/f_queue.txt
{
  for s in 110 111 112 113 114; do for a in lstm lstm_dt cfc single_frame; do
    echo "$X - $FD/none_${a}_fold45_seed$s.json $PY adapt.py none --arch $a --seed $s --encoder $E"; done; done
  for s in 110 111 112 113 114; do for a in lstm lstm_dt cfc single_frame; do for fo in 42 43 44 45; do
    echo "$X - - $PY train_fewshot.py --arch $a --fold $fo --n_real 96 --seed $s --encoder $E --out_dir $FD/fewshot"; done; done; done
  for s in $(seq 100 129); do echo "$X - - $PY train_j.py --variant cfc_pure_dtc --seed $s"; done
  for s in 110 111 112 113 114; do for a in lstm lstm_dt cfc single_frame; do for fo in 42 43 44 45; do
    echo "$X $FD/models/none_${a}_seed$s.pt $FD/pseudo_${a}_fold${fo}_seed$s.json $PY adapt.py pseudo --arch $a --fold $fo --seed $s --encoder $E"
  done; done; done
  for n in 4 2; do for s in 110 111 112 113 114; do for a in lstm lstm_dt cfc single_frame; do for fo in 42 43 44 45; do
    echo "$X - - $PY train_fewshot.py --arch $a --fold $fo --n_real $n --seed $s --encoder $E --out_dir $FD/fewshot"; done; done; done; done
} > "$Q"
say "cpu queue: $(wc -l < "$Q") jobs, gpu ltc queue: $(wc -l < "$QG") jobs"
( xargs -d '\n' -P "$P" -I{} bash -c '{}' < "$Q" >> "$LOG/f_cpu.log" 2>&1; echo "[$(date +%T)] cpu queue finished" >> "$LOG/f_all.log"; touch "$MK/cpu" ) &
CPU_PID=$!

# ---------------- GPU: stress evaluation of the F1 checkpoints once both F1 variants are trained ----------------
n_f1() { ls "$ART"/checkpoints/{cfc_pure_dtc,ltc_dtc}_seed*/best.pt 2>/dev/null | wc -l; }
until [ "$(n_f1)" -ge 60 ] || { [ -e "$MK/ltc" ] && [ -e "$MK/cpu" ]; }; do sleep 30; done
say "F1 checkpoints: $(n_f1) / 60; stress evaluation"
EV=()
for k in 0 1 2 3 4 5; do
  $PY stress_eval.py "${GPUS[$((k % 3))]}" $k 6 cfc_pure_dtc,ltc_dtc >> "$LOG/f_eval_$k.log" 2>&1 &
  EV+=($!)
done
wait "${EV[@]}"
say "stress evaluation done: $(ls "$ART"/eval/{cfc_pure_dtc,ltc_dtc}_seed*.pkl 2>/dev/null | wc -l) / 60 pickles"

tail --pid=$CPU_PID -f /dev/null
say "all jobs finished: $(cat "$XL"/x_jobs_done.txt 2>/dev/null | wc -l) done, $(cat "$XL"/x_failed.txt 2>/dev/null | wc -l) failed"
$PY analyze_f.py > "$LOG/f_analyze.log" 2>&1 && say "analysis done" || say "analysis FAILED"
$PY figures_f.py > "$LOG/f_figures.log" 2>&1 && say "figures done" || say "figures FAILED"
say "end"
