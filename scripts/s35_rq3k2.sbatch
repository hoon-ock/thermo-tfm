#!/bin/bash
#SBATCH --job-name=tfm_s35rq3k2
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --mem=32G
# 0: the frozen set and baselines. 1-6: the two continued-pretrained TabICLv2
# variants x three seeds, which need one --model-path each.
#SBATCH --array=0-6
#SBATCH --output=logs/slurm-s35rq3k2-%A_%a.out
#
# S3.5 Stage C3, RQ3 at k = 2 on D1, both axes.
#
# WHY THIS RUN EXISTS
#
# F2 says two measurements close 64-74% of the distance to parity on D1, and F7
# draws the diagram at that rung. Both are *interpolation*: the k shots are
# spread across composition, so predicting between them is filling in. RQ3's
# `cond_extrap_*` is the opposite -- shots from inside the cutoff, every query
# row beyond it -- and it only ever ran at k = 0 and k = 5. This fills the
# middle so the interpolation claim has an extrapolation counterpart measured
# on the same systems.
#
# D1 ONLY, AND THAT IS NOT A SCOPE CUT. Composition extrapolation needs a
# composition axis: D2 sits at x1 = 0 exactly, and 57 of D3's 8,881 systems
# span more than 0.3, which is why `AXES_BY_DATASET` in the report gives both
# of them the temperature axis alone. "Both axes" exists on D1 and nowhere
# else.
#
# NEW RUN NAMES, NOT EXTRA TASKS ON THE OLD CONFIG. Re-running `s35_rq3_d1`
# would recompute the k = 0 and k = 5 numbers the S3.5 log quotes. These write
# `s35_rq3k2_*` and leave those alone. The cost is that pairing across runs is
# an assumption -- so the report measures it over all three rungs instead of
# assuming it. It should hold: `stream_key` excludes k, and `min_shot: 5` is
# identical in both configs, so neither the partition nor the eligible set
# depends on the rung.
#
# TABPFN_TOKEN IS REQUIRED FOR TASK 0, which constructs a TabPFN model. The
# variant tasks carry one tabicl method each and do not need it, so
# `--array=1-6` runs without it.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

VARIANTS=(thermo general)
SEEDS=(0 1 2)
check_array_size $(( 1 + ${#VARIANTS[@]} * ${#SEEDS[@]} )) || exit 1

if [ "$TASK_ID" -eq 0 ]; then
  RUN="s35_rq3k2_d1"
  echo "=== task=0 frozen set -> $RUN ==="
  if [ -z "${TABPFN_TOKEN:-}" ]; then
    echo "ERROR: TABPFN_TOKEN is unset, and this task constructs a TabPFN model."
    echo "       export it on the login node before submitting; sbatch forwards"
    echo "       the submitting environment."
    exit 1
  fi
  DONE="$THERMO_RESULTS/eval/$RUN/config.json"
  if [ -f "$DONE" ]; then
    echo "SUMMARY: skipped (already complete)  $RUN"
    exit 0
  fi
  if python experiments/run_inference.py --config configs/eval/s35_rq3k2_d1.yaml; then
    echo "SUMMARY: ok  $RUN"
  else
    echo "SUMMARY: failed  $RUN"; exit 1
  fi
  exit 0
fi

REST=$(( TASK_ID - 1 ))
VARIANT="${VARIANTS[$(( REST / ${#SEEDS[@]} ))]}"
SEED="${SEEDS[$(( REST % ${#SEEDS[@]} ))]}"

RUN="s35_rq3k2_${VARIANT}_d1_s${SEED}"
CKPT_DIR="$THERMO_RESULTS/s34_ckpt/${VARIANT}_s${SEED}"

echo "=== task=$TASK_ID variant=$VARIANT seed=$SEED -> $RUN ==="

DONE="$THERMO_RESULTS/eval/$RUN/config.json"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  $RUN"
  exit 0
fi

# The highest-numbered checkpoint is the trained model.
CKPT=$(ls -1 "$CKPT_DIR"/step-*.ckpt 2>/dev/null | sort -t- -k2 -n | tail -1)
[ -n "$CKPT" ] || { echo "ERROR: no checkpoint in $CKPT_DIR"; exit 1; }
echo "    checkpoint $CKPT"

if python experiments/run_inference.py \
     --config configs/eval/s35_rq3k2_tabicl_d1.yaml \
     --run-name "$RUN" --seeds "$SEED" --model-path "$CKPT"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
