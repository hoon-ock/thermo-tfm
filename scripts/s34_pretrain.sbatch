#!/bin/bash
#SBATCH --job-name=tfm_s34
#SBATCH --partition=ock
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=14:00:00
#SBATCH --mem=48G
# 2 arms x 3 seeds. One arm only:
#   S34_ARMS=thermo sbatch --array=0-2 scripts/s34_pretrain.sbatch
#SBATCH --array=0-5
#SBATCH --output=logs/slurm-s34-%A_%a.out
#
# S3.4 stage 2: continued pretraining of TabICLv2.
#
# Both arms start from the SAME released checkpoint and get the SAME number
# of steps, differing only in which prior directory they read. That is what
# makes a difference attributable to the prior rather than to extra training,
# and it is the design principle Stage 1 was built around. Stage 2's frozen
# TabICL numbers are a third reference, for free.
#
# RUN ONE TASK FIRST (--array=0) and check the log says "Only loading model
# weights", the pinball loss is finite, and a checkpoint lands. Six GPU
# allocations is a lot to spend on a typo.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

MAX_STEPS="${MAX_STEPS:-2000}"     # <- must match what s34_prior wrote
BATCH="${BATCH:-32}"
read -r -a ARMS <<< "${S34_ARMS:-thermo general}"
SEEDS=(0 1 2)
check_array_size $(( ${#ARMS[@]} * ${#SEEDS[@]} )) || exit 1

ARM="${ARMS[$(( TASK_ID / ${#SEEDS[@]} ))]}"
SEED="${SEEDS[$(( TASK_ID % ${#SEEDS[@]} ))]}"
PRIOR="$THERMO_RESULTS/s34_prior/${ARM}_s${SEED}"
OUT="$THERMO_RESULTS/s34_ckpt/${ARM}_s${SEED}"

echo "=== task=$TASK_ID arm=$ARM seed=$SEED ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# Fail here, not 90 minutes in. The loader waits on a missing file and then
# times out, which would burn the allocation and look like a hang.
HAVE=$(ls "$PRIOR"/batch_*.pt 2>/dev/null | wc -l)
if [ "$HAVE" -lt "$MAX_STEPS" ]; then
  echo "ERROR: $PRIOR holds $HAVE batch files but training needs $MAX_STEPS."
  echo "       Re-run scripts/s34_prior.sbatch (or the missing slices) first."
  exit 1
fi
echo "prior: $HAVE files in $PRIOR"

if python experiments/archive/s34_train.py --prior-dir "$PRIOR" --out "$OUT" \
     --max-steps "$MAX_STEPS" --batch-size "$BATCH" --seed "$SEED"; then
  echo "SUMMARY: ok  $ARM s$SEED"
else
  echo "SUMMARY: failed  $ARM s$SEED"; exit 1
fi
