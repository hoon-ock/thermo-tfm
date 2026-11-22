#!/bin/bash
# The prediction step: one task per (dataset, shot rule, context size).
#
# Everything the analysis reads comes from here. A cell writes point
# predictions at the measured compositions, and -- where the dataset has a
# composition axis -- predicted curves on a dense grid as well, because a
# derivative (Gibbs-Duhem), an integral (the area test) and a bubble point
# cannot be read off scattered measurement points.
#
# `k` and the seed are columns of what a run writes, so one directory carries
# the whole ladder and nothing downstream parses a name to recover a rung.
#
# Curves are D2 only, and not by choice: they need both activity coefficients
# on a composition axis, which D1 (at x1 = 0) and D3 (no finite ln gamma2) do
# not have.
#
# `THERMO_DEVICE=cpu` overrides the GPU default.
#SBATCH --job-name=tfm_predict
#SBATCH --partition=ock
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=16:00:00
#SBATCH --mem=48G
#SBATCH --array=0-53
#SBATCH --output=logs/slurm-predict-%A_%a.out

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

DATASETS=(d1 d2 d3)
RULES=(spread random onesided)
SIZES=(50 100 200 500 1000 2000)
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
RUN="${DS}_${RULE}_n${N}"
echo "=== task=$TASK_ID dataset=$DS rule=$RULE n_context=$N -> $RUN ==="

# "Complete" means complete *under this config*. Presence of config.json is
# not enough: a cell finished before a field changed would be skipped and keep
# whatever it wrote then.
DEVICE="${THERMO_DEVICE:-cuda}"

# "Complete" means complete *under this config*. Presence of config.json is
# not the same question: a cell finished before a field changed would be
# skipped and keep whatever it wrote then.
if python experiments/run_inference.py \
     --config "configs/eval/${DS}_${RULE}.yaml" \
     --run-name "$RUN" --n-context "$N" --device "$DEVICE" --check-current; then
  echo "SUMMARY: skipped (already complete)  $RUN"
  exit 0
fi

if [ "$DEVICE" = "cuda" ]; then
  if ! python -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)'; then
    echo "SUMMARY: failed  $RUN (asked for cuda, torch sees no GPU on this node)"
    exit 1
  fi
  python -c 'import torch; print("  GPU:", torch.cuda.get_device_name(0))'
fi

if python experiments/run_inference.py \
     --config "configs/eval/${DS}_${RULE}.yaml" \
     --run-name "$RUN" --n-context "$N" --device "$DEVICE"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
