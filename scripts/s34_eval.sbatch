#!/bin/bash
#SBATCH --job-name=tfm_s34eval
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --mem=32G
#SBATCH --array=0-5
#SBATCH --output=logs/slurm-s34eval-%A_%a.out
#
# S3.4 stage 3: score each continued-pretrained checkpoint.
#
# No new evaluation code. A trainer checkpoint loads into the Stage 2 wrapper
# via model_path= (verified in S3.1 and again locally), so this is the
# existing harness pointed at a new set of weights -- which is also what
# makes the numbers comparable to Stage 2's frozen TabICL row.
#
# CPU: this is inference over D2's held-out systems, and Stage 2 ran the
# whole four-hold-out grid on CPU. One arm-seed on one task is far less.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

ARMS=(thermo general)
SEEDS=(0 1 2)
check_array_size $(( ${#ARMS[@]} * ${#SEEDS[@]} )) || exit 1

ARM="${ARMS[$(( TASK_ID / ${#SEEDS[@]} ))]}"
SEED="${SEEDS[$(( TASK_ID % ${#SEEDS[@]} ))]}"
CKPT_DIR="$THERMO_RESULTS/s34_ckpt/${ARM}_s${SEED}"

# The last temp checkpoint is the trained model; perm checkpoints are
# intermediate snapshots at --save_perm_every.
CKPT=$(ls -1 "$CKPT_DIR"/step-*.ckpt 2>/dev/null | sort -t- -k2 -n | tail -1)
[ -n "$CKPT" ] || { echo "ERROR: no checkpoint in $CKPT_DIR -- did stage 2 finish?"; exit 1; }

echo "=== task=$TASK_ID arm=$ARM seed=$SEED ==="
echo "    checkpoint $CKPT"

if python experiments/s14_eval.py \
     --config configs/eval/s34_${ARM}.yaml --seeds "$SEED" \
     --model-path "$CKPT"; then
  echo "SUMMARY: ok  $ARM s$SEED"
else
  echo "SUMMARY: failed  $ARM s$SEED"; exit 1
fi
