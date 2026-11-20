#!/bin/bash
#SBATCH --job-name=tfm_s36n5
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --mem=48G
# One task per context size: 6.
#SBATCH --array=0-5
#SBATCH --output=logs/slurm-s36n5-%A_%a.out
#
# THE CONTEXT SWEEP'S THIRD RUNG, k = 5, ON D2.
#
# `scripts/s36n_d1d3.sbatch` and its D2 predecessor swept the context size at
# k = 0 and k = 2 only. k = 5 is the rung S3.6c reports the frozen TFMs'
# pressure win at, so the sweep as run cannot say how much cross-system
# context that win needs. This adds the rung without touching the two
# already published: its own config, its own run family
# (`s36n5_d2_n<N>`), the same split, seeds, methods and `min_rows`.
#
# WHY NOT `--context-k 5`: that flag reaches `cross_system_context`, which
# the dense grid reads, and not `tasks`, which this config's rung lives in.
# See the header of `configs/eval/s36n5_d2.yaml`.
#
# One run directory per point: the task name does not carry `n_context`, so
# two points in one config would write to the same task and collide.
#
# TIME: 12 h, matching `s36n_d1d3.sbatch`. This config runs one rung where
# that one ran two, so the headroom is deliberate rather than measured --
# the 2,000-row tasks are the slow ones, since TabPFN and TabICL attend over
# context rows.
#
# TABPFN_TOKEN IS REQUIRED: every task constructs a TabPFN model.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

SIZES=(50 100 200 500 1000 2000)
check_array_size "${#SIZES[@]}" || exit 1

if [ -z "${TABPFN_TOKEN:-}" ]; then
  echo "ERROR: TABPFN_TOKEN is unset, and every task constructs a TabPFN model."
  echo "       export it on the login node before submitting; sbatch forwards"
  echo "       the submitting environment."
  exit 1
fi

N="${SIZES[$TASK_ID]}"
RUN="s36n5_d2_n${N}"
echo "=== task=$TASK_ID n_context=$N k=5 -> $RUN ==="

# `config.json` is written last, after every parquet, so its presence means
# the run finished rather than that it started.
DONE="$THERMO_RESULTS/eval/$RUN/config.json"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  $RUN"
  exit 0
fi

if python experiments/run_inference.py \
     --config configs/eval/s36n5_d2.yaml \
     --run-name "$RUN" --n-context "$N"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
