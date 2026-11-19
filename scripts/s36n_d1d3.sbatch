#!/bin/bash
#SBATCH --job-name=tfm_s36ctx13
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --mem=48G
# One task per (dataset, context size): 2 x 6.
#SBATCH --array=0-11
#SBATCH --output=logs/slurm-s36ctx13-%A_%a.out
#
# THE CONTEXT SWEEP ON D1 AND D3.
#
# `scripts/s36_context.sbatch` ran this sweep on D2 and nothing else, so the
# answer it produced -- 1,000 rows is a hardware limit that never saturated,
# and the crossover against practice needs a few hundred rows -- is a
# statement about one dataset. The balance figures it feeds
# (`experiments/report_balance.py`) need only a prediction, an interval and a
# log density, which D1 and D3 both have; this closes the gap.
#
# WHAT IS DIFFERENT ON EACH DATASET IS IN THE CONFIGS, NOT HERE:
#   configs/eval/s36n_d1.yaml  min_rows 10, thin system pool (13-24/seed)
#   configs/eval/s36n_d3.yaml  min_rows 10, and UNIFAC declines every system,
#                              so the sweep loses its flatness instrument
#
# PAIRED BY CONSTRUCTION, as on D2: `_partition` and the target draw consume
# `rng` before the pool is sampled from a spawned stream, so the context size
# cannot move which systems are scored. `report_balance.py` does not check
# that itself -- `experiments/report_context_size.py:pairing()` does, on D2. Run the
# equivalent check on these runs before quoting a curve from them.
#
# One run directory per point: the task name does not carry `n_context`, so
# two points in one config would write to the same task and collide.
#
# TABPFN_TOKEN IS REQUIRED: every task constructs a TabPFN model.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

DATASETS=(d1 d3)
SIZES=(50 100 200 500 1000 2000)
check_array_size "$(( ${#DATASETS[@]} * ${#SIZES[@]} ))" || exit 1

if [ -z "${TABPFN_TOKEN:-}" ]; then
  echo "ERROR: TABPFN_TOKEN is unset, and every task constructs a TabPFN model."
  echo "       export it on the login node before submitting; sbatch forwards"
  echo "       the submitting environment."
  exit 1
fi

DS="${DATASETS[$(( TASK_ID / ${#SIZES[@]} ))]}"
N="${SIZES[$(( TASK_ID % ${#SIZES[@]} ))]}"
RUN="s36n_${DS}_n${N}"
echo "=== task=$TASK_ID dataset=$DS n_context=$N -> $RUN ==="

DONE="$THERMO_RESULTS/eval/$RUN/config.json"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  $RUN"
  exit 0
fi

if python experiments/run_inference.py \
     --config "configs/eval/s36n_${DS}.yaml" \
     --run-name "$RUN" --n-context "$N"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
