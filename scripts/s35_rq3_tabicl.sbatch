#!/bin/bash
#SBATCH --job-name=tfm_s35rq3t
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --mem=32G
# 2 variants x 3 datasets x 3 seeds.
#SBATCH --array=0-17
#SBATCH --output=logs/slurm-s35rq3t-%A_%a.out
#
# S3.5 Stage C3, RQ3: the two continued-pretrained TabICLv2 variants from S3.4.
#
# One output directory per (variant, dataset, seed), because `--model-path` is
# per (variant, seed) and because S3.4's first evaluation lost two seeds to
# three concurrent tasks sharing one `run_name`.
#
# The two variants are scored in separate runs and are still paired: the
# partition comes from `rng_for(seed, f"task/{stream_key}/{split}")`, so same
# seed and same split means the same held-out systems. S3.4 measured that
# directly -- 36 of 36 cells identical.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

VARIANTS=(thermo general)
DATASETS=(d1 d2 d3)
SEEDS=(0 1 2)
check_array_size $(( ${#VARIANTS[@]} * ${#DATASETS[@]} * ${#SEEDS[@]} )) || exit 1

PER_VARIANT=$(( ${#DATASETS[@]} * ${#SEEDS[@]} ))
VARIANT="${VARIANTS[$(( TASK_ID / PER_VARIANT ))]}"
REST=$(( TASK_ID % PER_VARIANT ))
DS="${DATASETS[$(( REST / ${#SEEDS[@]} ))]}"
SEED="${SEEDS[$(( REST % ${#SEEDS[@]} ))]}"

RUN="s35_rq3_${VARIANT}_${DS}_s${SEED}"
CKPT_DIR="$THERMO_RESULTS/s34_ckpt/${VARIANT}_s${SEED}"

echo "=== task=$TASK_ID variant=$VARIANT dataset=$DS seed=$SEED -> $RUN ==="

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
     --config "configs/eval/s35_rq3_tabicl_${DS}.yaml" \
     --run-name "$RUN" --seeds "$SEED" --model-path "$CKPT"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
