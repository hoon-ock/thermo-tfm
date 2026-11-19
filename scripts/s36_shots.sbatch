#!/bin/bash
#SBATCH --job-name=tfm_s36shots
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --mem=32G
# 0: F2's ladder with the shots drawn instead of placed (one run, both rungs).
# 1-2: F7's dense grid with the shots confined to x1 <= 0.5, one task per rung.
#SBATCH --array=0-2
#SBATCH --output=logs/slurm-s36shots-%A_%a.out
#
# DOES SHOT PLACEMENT CARRY THE RESULT?
#
# `_spread_positions` samples the k target measurements evenly over the
# system's condition range. Its docstring defends that -- "a practitioner
# choosing k measurements would spread them, and a clumped draw would
# understate what k points are worth" -- and it is also the best case. With
# the shots spread, a query between them is interpolation, so two headline
# claims are conditioned on the measurements being well placed:
#
#   F2: two measurements close 64-74% of the distance to parity on D2
#   F7: the curve lands on the data once the model is handed two points
#
# Neither caption says so. These runs measure how much of that survives when
# the placement is not favourable.
#
#   task 0  s36r_d2    F2's ladder, `shot_rule: random`, k = 2 and k = 5
#   task 1  s36bx_d2   F7's grid, shots from x1 <= 0.5 only, k = 2
#   task 2  s36bx_d2   the same at k = 5
#
# k = 0 appears in neither: with no shots there is nothing to place, so the
# existing k = 0 cells serve both comparisons unchanged.
#
# PAIRING, CHECKED BEFORE SUBMISSION. `shot_rule` is in the task name and not
# in `stream_key`, so the random ladder scores the same 50 systems per seed as
# the spread one -- verified locally, with the shots differing on 50 of 50.
# The dense-grid runs inherit s36b's partition untouched; only which rows
# become shots changes.
#
# TABPFN_TOKEN IS REQUIRED: every task here constructs a TabPFN model.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

GRID_KS=(2 5)
check_array_size $(( 1 + ${#GRID_KS[@]} )) || exit 1

if [ -z "${TABPFN_TOKEN:-}" ]; then
  echo "ERROR: TABPFN_TOKEN is unset, and every task constructs a TabPFN model."
  echo "       export it on the login node before submitting; sbatch forwards"
  echo "       the submitting environment."
  exit 1
fi

if [ "$TASK_ID" -eq 0 ]; then
  RUN="s36r_d2"
  echo "=== task=0 random-shot accuracy ladder -> $RUN ==="
  DONE="$THERMO_RESULTS/eval/$RUN/config.json"
  if [ -f "$DONE" ]; then
    echo "SUMMARY: skipped (already complete)  $RUN"
    exit 0
  fi
  if python experiments/run_inference.py --config configs/eval/s36r_d2.yaml; then
    echo "SUMMARY: ok  $RUN"
  else
    echo "SUMMARY: failed  $RUN"; exit 1
  fi
  exit 0
fi

K="${GRID_KS[$(( TASK_ID - 1 ))]}"
RUN="s36bx_d2_k${K}"
echo "=== task=$TASK_ID one-sided dense grid, k=$K -> $RUN ==="

DONE="$THERMO_RESULTS/eval/$RUN/config.json"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  $RUN"
  exit 0
fi

if python experiments/run_inference.py \
     --config configs/eval/s36bx_d2.yaml \
     --run-name "$RUN" --context-k "$K"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
