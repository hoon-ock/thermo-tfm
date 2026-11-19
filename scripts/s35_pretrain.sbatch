#!/bin/bash
#SBATCH --job-name=tfm_s35pre
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --mem=32G
# 4 prior variants x 3 seeds. The %4 caps how many run at once.
#
# THE CAP IS LOAD-BEARING, and S3.3 paid to learn it: an uncapped 18-task
# array left 13 tasks short of even their first 250-step log line after six
# hours, because the tasks took cores from each other on one node. Fewer at a
# time finishes sooner in wall clock. Raise it only after `sinfo -p ock`.
#SBATCH --array=0-11%4
#SBATCH --output=logs/slurm-s35pre-%A_%a.out
#
# S3.5 Stage C2: the four model-form variants S3.5 needs and S3.3 did not have.
#
#   fb_wilson, fb_uniquac          -- complete the 3x3 single-model matrix
#   fb_nrtl_uniquac                -- leave WILSON out, at matched breadth
#   fb_wilson_uniquac              -- leave NRTL out, at matched breadth
#
# With fb_ratio100 (leave UNIQUAC out, already trained in S3.3) the last two
# complete a trio of two-model priors with identical breadth and identical
# compute, differing only in which model form is missing. S3.5's Stage A
# screen is why that trio is the headline rather than the single-model
# matrix: the variants on disk confounded prior breadth with prior content,
# and breadth won -- the single-model variant was worst on every evaluation
# prior including its own, with five to eight times the seed scatter.
#
# CPU on purpose, for S3.3's reason: a 368k-parameter model does not justify
# an accelerator, and 12 CPU tasks finish in about the wall time one GPU task
# spends queueing.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

VARIANTS=(fb_wilson fb_uniquac fb_nrtl_uniquac fb_wilson_uniquac)
SEEDS=(0 1 2)
check_array_size $(( ${#VARIANTS[@]} * ${#SEEDS[@]} )) || exit 1

VARIANT="${VARIANTS[$(( TASK_ID / ${#SEEDS[@]} ))]}"
SEED="${SEEDS[$(( TASK_ID % ${#SEEDS[@]} ))]}"

echo "=== task=$TASK_ID variant=$VARIANT seed=$SEED cpus=${SLURM_CPUS_PER_TASK:-?} ==="
echo "    results -> $THERMO_RESULTS"

# The marker is written last by s13_pretrain, so it means "every artifact is
# on disk". model.pt alone does not: checkpoint_at_eval rewrites it mid-run.
DONE="$THERMO_RESULTS/pretrain/${VARIANT}_seed${SEED}/COMPLETE"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  $VARIANT seed $SEED"
  exit 0
fi

if python experiments/archive/s13_pretrain.py \
     --config "configs/pretrain/${VARIANT}.yaml" --seeds "$SEED"; then
  echo "SUMMARY: ok  $VARIANT seed $SEED"
else
  echo "SUMMARY: failed  $VARIANT seed $SEED"; exit 1
fi
