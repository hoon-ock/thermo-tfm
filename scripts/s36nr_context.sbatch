#!/bin/bash
# The context-size sweep under the random shot rule: one task per
# (dataset, context size).
#
# The spread sweep answers "how much cross-system context does a model need"
# with the k measurements placed evenly across the target system's range --
# the best case, because a query between two shots is interpolation. This run
# is the same sweep with the shots drawn instead, which is what a practitioner
# handed k measurements they did not choose actually has.
#
# k = 0 is not repeated: with no shots the rule cannot matter, and the two
# grids share that rung by construction. The figures take it from the spread
# sweep.
#SBATCH --job-name=tfm_s36nrctx
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --mem=48G
#SBATCH --array=0-17
#SBATCH --output=logs/slurm-s36nrctx-%A_%a.out

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

DATASETS=(d1 d2 d3)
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
RUN="s36nr_${DS}_n${N}"
echo "=== task=$TASK_ID dataset=$DS n_context=$N -> $RUN ==="

DONE="$THERMO_RESULTS/eval/$RUN/config.json"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  $RUN"
  exit 0
fi

if python experiments/run_inference.py \
     --config "configs/eval/s36nr_${DS}.yaml" \
     --run-name "$RUN" --n-context "$N"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
