#!/bin/bash
#SBATCH --job-name=tfm_s34prior
#SBATCH --partition=ock
#SBATCH --cpus-per-task=2
#SBATCH --time=04:00:00
#SBATCH --mem=16G
# 2 arms x 3 seeds x SLICES_PER_RUN slices. Keep --array in step with the
# arithmetic below; check_array_size refuses to start on a mismatch.
#
# Re-running ONE arm is the common case -- the general control's prior does not
# change when the thermo prior is corrected. Submit it as
#   S34_ARMS=thermo sbatch --array=0-23 scripts/s34_prior.sbatch
# and check_array_size verifies the two agree.
#SBATCH --array=0-47
#SBATCH --output=logs/slurm-s34prior-%A_%a.out
#
# S3.4 stage 1: write the prior directories. CPU only -- this is numpy.
#
# Pre-generated rather than streamed beside the trainer: a file is ~2.8 MB at
# batch 32 x 512 rows, so even a 2000-step prior is ~5.5 GB. Cheap enough
# that the simpler design wins, and it leaves the prior as an artifact that
# can be inspected rather than one that existed only in flight.
#
# LoadPriorDataset indexes files by position and WAITS THEN TIMES OUT on a
# gap -- it does not wrap. So the slices must tile [0, MAX_STEPS) exactly,
# and a short directory fails mid-training on a GPU allocation rather than
# here. Verify the counts before stage 2.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

MAX_STEPS="${MAX_STEPS:-2000}"     # <- set from s34_bench
BATCH="${BATCH:-32}"
SLICES_PER_RUN="${SLICES_PER_RUN:-8}"
read -r -a ARMS <<< "${S34_ARMS:-thermo general}"
SEEDS=(0 1 2)

check_array_size $(( ${#ARMS[@]} * ${#SEEDS[@]} * SLICES_PER_RUN )) || exit 1

RUNS=$(( ${#ARMS[@]} * ${#SEEDS[@]} ))
RUN=$(( TASK_ID % RUNS ))
SLICE=$(( TASK_ID / RUNS ))
ARM="${ARMS[$(( RUN / ${#SEEDS[@]} ))]}"
SEED="${SEEDS[$(( RUN % ${#SEEDS[@]} ))]}"

PER=$(( (MAX_STEPS + SLICES_PER_RUN - 1) / SLICES_PER_RUN ))
START=$(( SLICE * PER ))
OUT="$THERMO_RESULTS/s34_prior/${ARM}_s${SEED}"

echo "=== task=$TASK_ID arm=$ARM seed=$SEED slice=$SLICE -> [$START, $((START+PER))) of $MAX_STEPS ==="
if python experiments/make_pretraining_prior.py --arm "$ARM" --seed "$SEED" \
     --start "$START" --count "$PER" --out "$OUT" \
     --steps-total "$MAX_STEPS" --batch-size "$BATCH"; then
  echo "SUMMARY: ok  $ARM s$SEED slice $SLICE"
else
  echo "SUMMARY: failed  $ARM s$SEED slice $SLICE"; exit 1
fi
