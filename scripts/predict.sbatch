#!/bin/bash
# The prediction step. One job; everything the analysis reads comes from here.
#
#     sbatch --array=0-17%4 scripts/predict.sbatch
#
# A task writes point predictions at the measured conditions and, on D1, a
# predicted curve on a dense composition grid -- because a bubble point cannot
# be read off scattered measurement points.
#
# `k` and the seed are columns of what a task writes, so one directory carries
# the whole ladder and nothing downstream parses a name to recover a rung.
#
# THE INDEX LAYOUT, so a subset can be rerun without resubmitting the rest:
#
#    0-11  the grid: 3 datasets x 4 context sizes, k target measurements
#          spread across the target mixture's own range
#   12-17  TabICL further pretrained on the thermodynamic prior against its
#          matched control, 2 variants x 3 datasets. These need the
#          checkpoints from scripts/s34_pretrain.sbatch; without them the task
#          skips with a note rather than failing, because the other 12 are
#          what the main results rest on.
#
# `THERMO_DEVICE=cpu` overrides the GPU default.
#SBATCH --job-name=tfm_predict
#SBATCH --partition=ock
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=16:00:00
#SBATCH --mem=48G
#SBATCH --array=0-17
#SBATCH --output=logs/slurm-predict-%A_%a.out

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

DATASETS=(d1 d2 d3)
SIZES=(50 200 1000 2000)
VARIANTS=(thermo general)

# One row per task: kind | run name | config | n_context | variant
CELLS=()
for ds in "${DATASETS[@]}"; do
  for n in "${SIZES[@]}"; do
    CELLS+=("grid|${ds}_spread_n${n}|configs/eval/${ds}_spread.yaml|${n}|")
  done
done
for variant in "${VARIANTS[@]}"; do
  for ds in "${DATASETS[@]}"; do
    CELLS+=("variant|variant_${variant}_${ds}_n1000|configs/eval/variant_${ds}.yaml|1000|${variant}")
  done
done
check_array_size "${#CELLS[@]}" || exit 1

IFS='|' read -r KIND RUN CONFIG N ARM <<< "${CELLS[$TASK_ID]}"
echo "=== task=$TASK_ID $KIND -> $RUN ==="

if [ -z "${TABPFN_TOKEN:-}" ]; then
  echo "ERROR: TABPFN_TOKEN is unset, and most tasks construct a TabPFN model."
  echo "       export it on the login node before submitting; sbatch forwards"
  echo "       the submitting environment."
  exit 1
fi

EXTRA=()
if [ "$KIND" = variant ]; then
  # Latest step, as the continued-pretraining evaluation did: the checkpoint
  # the run names is the one it scores, and the resolved config records it.
  CKPT_DIR="$THERMO_RESULTS/s34_ckpt/${ARM}_s0"
  CKPT=$(ls -1 "$CKPT_DIR"/step-*.ckpt 2>/dev/null | sort -t- -k2 -n | tail -1)
  if [ -z "$CKPT" ]; then
    echo "SUMMARY: skipped (no checkpoint in $CKPT_DIR)  $RUN"
    echo "         This is the pretraining control. Pretrain first, or run"
    echo "         only indices 0-11 for the main results."
    exit 0
  fi
  echo "    checkpoint $CKPT"
  EXTRA=(--model-path "$CKPT")
fi

DEVICE="${THERMO_DEVICE:-cuda}"

# "Complete" means complete *under this config*. Presence of config.json is
# not the same question: a cell finished before a field changed would be
# skipped and keep whatever it wrote then.
if python experiments/run_inference.py --config "$CONFIG" --run-name "$RUN" \
     --n-context "$N" --device "$DEVICE" "${EXTRA[@]}" --check-current; then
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

if python experiments/run_inference.py --config "$CONFIG" --run-name "$RUN" \
     --n-context "$N" --device "$DEVICE" "${EXTRA[@]}"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
