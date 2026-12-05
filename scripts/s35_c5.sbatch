#!/bin/bash
#SBATCH --job-name=tfm_s35c5
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --mem=32G
# 2 variants x 4 splits x 3 seeds.
#SBATCH --array=0-23
#SBATCH --output=logs/slurm-s35c5-%A_%a.out
#
# S3.5 Stage C5: S3.4's two continued-pretrained TabICLv2 variants on the
# synthetic splits, which unlike real D1 carry an exact ground-truth curve.
#
# One output directory per cell. S3.4's first evaluation ran three seeds
# against one fixed `run_name` and lost two of them.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

VARIANTS=(thermo general)
SPLITS=(synth_fb_nrtl synth_fb_wilson synth_fb_uniquac synth_fb_three)
SEEDS=(0 1 2)
check_array_size $(( ${#VARIANTS[@]} * ${#SPLITS[@]} * ${#SEEDS[@]} )) || exit 1

PER_VARIANT=$(( ${#SPLITS[@]} * ${#SEEDS[@]} ))
VARIANT="${VARIANTS[$(( TASK_ID / PER_VARIANT ))]}"
REST=$(( TASK_ID % PER_VARIANT ))
SPLIT="${SPLITS[$(( REST / ${#SEEDS[@]} ))]}"
SEED="${SEEDS[$(( REST % ${#SEEDS[@]} ))]}"

RUN="s35_c5_${VARIANT}_${SPLIT#synth_fb_}_s${SEED}"
CKPT_DIR="$THERMO_RESULTS/s34_ckpt/${VARIANT}_s${SEED}"

echo "=== task=$TASK_ID variant=$VARIANT split=$SPLIT seed=$SEED -> $RUN ==="

DONE="$THERMO_RESULTS/eval/$RUN/config.json"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  $RUN"
  exit 0
fi

CKPT=$(ls -1 "$CKPT_DIR"/step-*.ckpt 2>/dev/null | sort -t- -k2 -n | tail -1)
[ -n "$CKPT" ] || { echo "ERROR: no checkpoint in $CKPT_DIR"; exit 1; }
echo "    checkpoint $CKPT"

if python experiments/run_inference.py --config configs/eval/s35_c5_tabicl.yaml \
     --splits "$SPLIT" --run-name "$RUN" --seeds "$SEED" --model-path "$CKPT"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
