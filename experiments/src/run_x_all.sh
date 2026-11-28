#!/usr/bin/env bash
# All second-round stages in one go on 4 GPUs + one CPU pool (2026-11-19, all GPUs free). Same jobs and outputs as
# run_x.sh; only the scheduling differs:
#   GPU 0      AdaBN features (x4prep)            GPU 1-3   DINOv2-S / DINOv2-B / CLIP features (x5prep), one each
#   CPU pool   train + posctrl + x4 + x5 in one queue, longest jobs first; jobs that need a GPU product wait for it
#   GPU 0-3    LTC training (X2 30 + X3 10), 10 processes per GPU: on a fully loaded CPU the LTC's element-wise ODE
#              steps are memory-bound (about 4 min per epoch vs 14 s on a GPU); all other models train on the CPU
#   GPU 0-3    stress evaluation, 2 shards per GPU, repeated while training runs (only finished best.pt are read),
#              then the X2 Δt sensitivity
#   CPU        replay budget (x6) alongside; analysis + figures at the end
# Re-running is safe: every job skips finished outputs.   Usage: bash run_x_all.sh   (P = CPU jobs, default 84)
set -uo pipefail
SRC=$(cd "$(dirname "$0")" && pwd)
J=$(dirname "$SRC")
PY=${PY:-$HOME/anaconda3/envs/df/bin/python}
P=${P:-84}
GPUS=(cuda:0 cuda:1 cuda:2 cuda:3)
ART=$J/artifacts
LOG=$J/logs
MK=$LOG/markers
mkdir -p "$LOG" "$MK" "$J/.pylib"
[ -e "$J/.pylib/ncps" ] || ln -s "$HOME/anaconda3/envs/drone/lib/python3.10/site-packages/ncps" "$J/.pylib/ncps"
export PYTHONPATH="$J/.pylib" TORCH_HOME="$HOME/.cache/torch" TQDM_DISABLE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 XLOG=$LOG
cd "$SRC"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/x_all.log"; }
X="bash $SRC/xjob.sh"

say "start: P=$P GPUs=${GPUS[*]}"
bash run_x.sh check >> "$LOG/x_all.log" 2>&1

# ---------------- GPU preparation (background) ----------------
# markers mean "attempt finished": a failed preparation makes its consumers fail fast (logged) instead of waiting
[ -e "$MK/x4prep" ] || ( $PY extract_adabn.py cuda:0 > "$LOG/x_x4prep.log" 2>&1; echo "[$(date +%T)] x4prep exit $?" >> "$LOG/x_all.log"; touch "$MK/x4prep" ) &
i=1
for e in dinov2_s14 dinov2_b14 clip_b16; do
  [ -e "$MK/x5prep_$e" ] || ( $PY extract_fm.py "${GPUS[$i]}" $e 2>&1 | grep -v -i warning > "$LOG/x_x5prep_$e.log"
    echo "[$(date +%T)] x5prep $e: $(ls "$ART/features/real_$e.pt" 2>/dev/null || echo FAILED)" >> "$LOG/x_all.log"; touch "$MK/x5prep_$e" ) &
  i=$((i + 1))
done

# ---------------- CPU: X3 ceiling, X6 (quick) ----------------
[ -e "$ART/posctrl/dt_only_ceiling.json" ] || $PY posctrl.py ceiling >> "$LOG/x_posctrl.log" 2>&1 || echo "$(date +%T) posctrl ceiling failed" >> "$LOG/x_failed.txt"
[ -e "$MK/x6" ] || ( $PY replay_budget.py 2000 > "$LOG/x_x6.log" 2>&1 && touch "$MK/x6" ) &

# ---------------- GPU: LTC training (10 per GPU) ----------------
QG=$LOG/x_queue_ltc.txt
{
  i=0
  for s in $(seq 100 129); do echo "$X - - $PY train_j.py --variant ltc --seed $s --device ${GPUS[$((i % 4))]}"; i=$((i + 1)); done
  for s in $(seq 100 109); do echo "$X - - $PY posctrl.py train --arch ltc --seed $s --device ${GPUS[$((i % 4))]}"; i=$((i + 1)); done
} > "$QG"
say "gpu LTC queue: $(wc -l < "$QG") jobs"
( xargs -d '\n' -P 40 -I{} bash -c '{}' < "$QG" >> "$LOG/x_ltc.log" 2>&1; echo "[$(date +%T)] ltc queue finished" >> "$LOG/x_all.log"; touch "$MK/ltc" ) &

# ---------------- CPU job queue (longest first) ----------------
Q=$LOG/x_queue.txt
{
  for s in 110 111 112 113 114; do for a in lstm lstm_dt cfc single_frame; do
    echo "$X $MK/x4prep $ART/x4/fstd_${a}_fold45_seed$s.json $PY adapt.py base --arch $a --seed $s"; done; done
  for s in $(seq 110 129); do for v in lstm lstm_dt lstm_dtc; do echo "$X - - $PY train_j.py --variant $v --seed $s"; done; done
  for s in $(seq 110 129); do for v in cfc cfc_dtc sf; do echo "$X - - $PY train_j.py --variant $v --seed $s"; done; done
  for s in $(seq 100 129); do for v in lstm_decay cfc_pure; do echo "$X - - $PY train_j.py --variant $v --seed $s"; done; done
  for s in 110 111 112 113 114; do for a in lstm lstm_dt; do for fo in 42 43 44 45; do
    for n in 96 8 4 2 1; do echo "$X - - $PY train_fewshot.py --arch $a --fold $fo --n_real $n --seed $s --out_dir $ART/x4/fewshot"; done
    echo "$X - $ART/x4/coral_${a}_fold${fo}_seed$s.json $PY adapt.py coral --arch $a --fold $fo --seed $s"
  done; done; done
  for e in resnet50 resnet18; do for s in $(seq 100 109); do for a in lstm lstm_dt; do
    echo "$X - - $PY train_encoder.py --encoder $e --arch $a --seed $s --x5"; done; done; done
  for s in 110 111 112 113 114; do for a in lstm lstm_dt cfc single_frame; do for fo in 42 43 44 45; do
    echo "$X $ART/x4/models/none_${a}_seed$s.pt $ART/x4/pseudo_${a}_fold${fo}_seed$s.json $PY adapt.py pseudo --arch $a --fold $fo --seed $s"
  done; done; done
  for e in dinov2_b14 clip_b16 dinov2_s14; do for s in $(seq 100 109); do for a in lstm lstm_dt; do
    echo "$X $MK/x5prep_$e - $PY train_encoder.py --encoder $e --arch $a --seed $s --x5"; done; done; done
  for s in 110 111 112 113 114; do for a in cfc single_frame; do for fo in 42 43 44 45; do
    for n in 96 8 4 2 1; do echo "$X - - $PY train_fewshot.py --arch $a --fold $fo --n_real $n --seed $s --out_dir $ART/x4/fewshot"; done
    echo "$X - $ART/x4/coral_${a}_fold${fo}_seed$s.json $PY adapt.py coral --arch $a --fold $fo --seed $s"
  done; done; done
  for s in $(seq 100 109); do for a in lstm lstm_dt lstm_decay cfc cfc_pure single_frame dt_only; do
    echo "$X - - $PY posctrl.py train --arch $a --seed $s"; done; done
  for e in resnet50 resnet18; do for s in $(seq 100 109); do for a in cfc single_frame; do
    echo "$X - - $PY train_encoder.py --encoder $e --arch $a --seed $s --x5"; done; done; done
  for e in dinov2_b14 clip_b16 dinov2_s14; do for s in $(seq 100 109); do for a in cfc single_frame; do
    echo "$X $MK/x5prep_$e - $PY train_encoder.py --encoder $e --arch $a --seed $s --x5"; done; done; done
} > "$Q"
say "cpu queue: $(wc -l < "$Q") jobs"
( xargs -d '\n' -P "$P" -I{} bash -c '{}' < "$Q" >> "$LOG/x_cpu.log" 2>&1; echo "[$(date +%T)] cpu queue finished" >> "$LOG/x_all.log"; touch "$MK/cpu" ) &

# ---------------- GPU: stress evaluation while training runs ----------------
expected() {
  for s in $(seq 100 129); do for v in ltc cfc_pure lstm_decay; do echo "$ART/checkpoints/${v}_seed$s/best.pt"; done; done
  for s in $(seq 110 129); do for v in sf lstm lstm_dt cfc lstm_dtc cfc_dtc; do echo "$ART/checkpoints/${v}_seed$s/best.pt"; done; done
}
ONLY=sf,lstm,lstm_dt,cfc,lstm_dtc,cfc_dtc,cfc_pure,ltc,lstm_decay
NS=$(( 2 * ${#GPUS[@]} ))
eval_pass() {
  local k pids=()
  for k in $(seq 0 $((NS - 1))); do
    $PY stress_eval.py "${GPUS[$((k % ${#GPUS[@]}))]}" "$k" "$NS" "$ONLY" >> "$LOG/x_eval_shard$k.log" 2>&1 &
    pids+=($!)
  done
  wait "${pids[@]}"
}
pass=0
while :; do
  ready=$(expected | while read -r f; do [ -e "$f" ] && echo; done | wc -l)
  pass=$((pass + 1))
  eval_pass
  say "eval pass $pass: $ready/210 checkpoints were ready, evaluated files: $(ls "$ART/eval" | wc -l)"
  [ "$ready" -ge 210 ] && break
  [ -e "$MK/cpu" ] && [ -e "$MK/ltc" ] && { eval_pass; say "training queues ended with $ready/210 checkpoints; final pass done"; break; }
  sleep 120
done
$PY dt_sensitivity.py cuda:0 x2 >> "$LOG/x_eval.log" 2>&1 && touch "$MK/eval"
say "eval + X2 Δt sensitivity done"

# ---------------- wait for everything, then analyse ----------------
while [ ! -e "$MK/cpu" ] || [ ! -e "$MK/ltc" ]; do sleep 60; done
wait
say "all jobs finished; failures: $(cat "$LOG/x_failed.txt" 2>/dev/null | wc -l)"
$PY analyze_x.py > "$LOG/x_analyze.log" 2>&1
$PY figures_x.py >> "$LOG/x_analyze.log" 2>&1
say "analysis done: $J/results/report_x.md"
