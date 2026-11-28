#!/usr/bin/env bash
# F4 (03_추가실험설계_사전고정.md §9.2): deterministic CPU retrain of the single-frame pseudo-label and N = 2 models
# (MobileNetV2, DINOv2-S; 4 folds x seeds 110-114 = 80 jobs) with the model saved, then the window-mean readout
# (window_avg_x4.py, which also checks that the retrained models reproduce the X4 / F3 result files) and analysis.
set -uo pipefail
SRC=$(cd "$(dirname "$0")" && pwd)
J=$(dirname "$SRC")
PY=${PY:-$HOME/anaconda3/envs/df/bin/python}
P=${P:-80}
ART=$J/artifacts
LOG=$J/logs
XL=$LOG/f4_jobs
mkdir -p "$XL" "$ART/f4/models"
export PYTHONPATH="$J/.pylib" TORCH_HOME="$HOME/.cache/torch" TQDM_DISABLE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 XLOG=$XL
cd "$SRC"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG/f4_all.log"; }
X="bash $SRC/xjob.sh"
Q=$LOG/f4_queue.txt
for e in mobilenetv2 dinov2_s14; do for s in 110 111 112 113 114; do for f in 42 43 44 45; do
  m=$ART/f4/models/${e}_pseudo_fold${f}_seed$s.pt
  echo "$X - $m $PY adapt.py pseudo --arch single_frame --fold $f --seed $s --encoder $e --out_root $ART/f4/$e --save_model $m"
  m=$ART/f4/models/${e}_fewshot_N2_fold${f}_seed$s.pt
  echo "$X - $m $PY train_fewshot.py --arch single_frame --fold $f --n_real 2 --seed $s --encoder $e --out_dir $ART/f4/$e/fewshot --save_model $m"
done; done; done > "$Q"
say "start: $(wc -l < "$Q") jobs, P=$P"
xargs -d '\n' -P "$P" -I{} bash -c '{}' < "$Q" >> "$LOG/f4_cpu.log" 2>&1
say "retrain done: $(cat "$XL"/x_jobs_done.txt 2>/dev/null | wc -l) done, $(cat "$XL"/x_failed.txt 2>/dev/null | wc -l) failed"
$PY window_avg_x4.py > "$LOG/f4_window.log" 2>&1 && say "window readout done" || say "window readout FAILED"
$PY analyze_f.py > "$LOG/f4_analyze.log" 2>&1 && say "analysis done" || say "analysis FAILED"
$PY figures_f.py > "$LOG/f4_figures.log" 2>&1 && say "figures done" || say "figures FAILED"
say "end"
