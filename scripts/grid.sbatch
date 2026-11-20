#!/bin/bash
# The inference grid: dataset x shot rule x k x context size, run once.
#
# Every analysis downstream reads these saved predictions rather than asking
# for more inference, so the grid is the boundary between "what was measured"
# and "how it is read". Iterating on a figure must never need the cluster.
#
# `k` is a task, so all its rungs live in one run directory. The context size
# is the directory, because a task name does not carry it.
#
# k = 0 is run under the spread rule only: with no shots no rule can act, and
# the other two would reproduce those numbers under another name. The grid
# loader attaches that rung to every rule with `rule_applies` False.
#SBATCH --job-name=tfm_grid
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --mem=48G
#SBATCH --array=0-35
#SBATCH --output=logs/slurm-grid-%A_%a.out

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

DATASETS=(d1 d2 d3)
RULES=(spread random onesided)
SIZES=(50 200 1000 2000)
check_array_size "$(( ${#DATASETS[@]} * ${#RULES[@]} * ${#SIZES[@]} ))" || exit 1

if [ -z "${TABPFN_TOKEN:-}" ]; then
  echo "ERROR: TABPFN_TOKEN is unset, and every task constructs a TabPFN model."
  echo "       export it on the login node before submitting; sbatch forwards"
  echo "       the submitting environment."
  exit 1
fi

N_SIZES=${#SIZES[@]}
N_RULES=${#RULES[@]}
DS="${DATASETS[$(( TASK_ID / (N_RULES * N_SIZES) ))]}"
RULE="${RULES[$(( (TASK_ID / N_SIZES) % N_RULES ))]}"
N="${SIZES[$(( TASK_ID % N_SIZES ))]}"
RUN="grid_${DS}_${RULE}_n${N}"
echo "=== task=$TASK_ID dataset=$DS rule=$RULE n_context=$N -> $RUN ==="

DONE="$THERMO_RESULTS/eval/$RUN/config.json"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  $RUN"
  exit 0
fi

if python experiments/run_inference.py \
     --config "configs/eval/grid_${DS}_${RULE}.yaml" \
     --run-name "$RUN" --n-context "$N"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
