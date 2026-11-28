#!/usr/bin/env bash
# xjob.sh <wait-file|-> <skip-file|-> <command ...>
# One queued job of run_x_all.sh: wait (at most 2 h) for a prerequisite file, skip when the output already exists,
# run the command, and append the outcome to logs/x_jobs_done.txt or logs/x_failed.txt.
w=$1 s=$2; shift 2
L=${XLOG:?XLOG not set}
if [ "$w" != - ]; then
  for _ in $(seq 1 480); do [ -e "$w" ] && break; sleep 15; done
  [ -e "$w" ] || { echo "$(date +%T) TIMEOUT waiting for $w: $*" >> "$L/x_failed.txt"; exit 1; }
fi
if [ "$s" != - ] && [ -e "$s" ]; then exit 0; fi
t0=$(date +%s)
"$@" || { rc=$?; echo "$(date +%T) rc=$rc $*" >> "$L/x_failed.txt"; exit $rc; }
echo "$(date +%T) ok $(( $(date +%s) - t0 ))s $*" >> "$L/x_jobs_done.txt"
