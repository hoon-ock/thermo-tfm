#!/bin/bash
#SBATCH --job-name=tfm_s34eval
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --mem=32G
# 2 arms x 3 datasets x 3 seeds. One arm only:
#   S34_ARMS=thermo sbatch --array=0-8 scripts/s34_eval.sbatch
#SBATCH --array=0-17
#SBATCH --output=logs/slurm-s34eval-%A_%a.out
#
# S3.4 stage 3: score each continued-pretrained checkpoint on D1-D3.
#
# No new evaluation code. A trainer checkpoint loads into the Stage 2 wrapper
# via model_path= (verified in S3.1 and again locally), so this is the
# existing harness pointed at a new set of weights -- which is also what
# makes the numbers comparable to Stage 2's frozen TabICL row.
#
# ONE TASK PER (arm, dataset, seed), AND ONE OUTPUT DIRECTORY PER TASK. The
# first S3.4 eval ran three seeds of an arm concurrently against a config whose
# `run_name` is fixed, and `run_inference.py` derives its output directory from that
# name alone -- so the three tasks wrote the same directory and only one seed
# survived (seeds_run: [1]). `--run-name` carries the seed, which is what makes
# the array safe; `--seeds` alone is not enough.
#
# CPU: this is inference over held-out systems, and Stage 2 ran the whole
# four-hold-out grid on CPU for seven methods and three seeds in ~3.3 h per
# dataset. Two methods and one seed per task is far less.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

read -r -a ARMS <<< "${S34_ARMS:-thermo general}"
DATASETS=(d1 d2 d3)
SEEDS=(0 1 2)
check_array_size $(( ${#ARMS[@]} * ${#DATASETS[@]} * ${#SEEDS[@]} )) || exit 1

PER_ARM=$(( ${#DATASETS[@]} * ${#SEEDS[@]} ))
ARM="${ARMS[$(( TASK_ID / PER_ARM ))]}"
REST=$(( TASK_ID % PER_ARM ))
DS="${DATASETS[$(( REST / ${#SEEDS[@]} ))]}"
SEED="${SEEDS[$(( REST % ${#SEEDS[@]} ))]}"

RUN="s34_${ARM}_${DS}_s${SEED}"
CKPT_DIR="$THERMO_RESULTS/s34_ckpt/${ARM}_s${SEED}"

echo "=== task=$TASK_ID arm=$ARM dataset=$DS seed=$SEED -> $RUN ==="

# Skip work that already succeeded, the S2.6/S3.3 pattern. `config.json` is
# written last by run_inference, after every parquet is on disk, so its presence
# means the run finished rather than that it started.
DONE="$THERMO_RESULTS/eval/$RUN/config.json"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  $RUN"
  exit 0
fi

# The highest-numbered checkpoint is the trained model. This is why a stale
# checkpoint directory must be removed before re-pretraining rather than
# written over: a leftover step-*.ckpt from an earlier run with a higher
# number would be picked here without a word.
CKPT=$(ls -1 "$CKPT_DIR"/step-*.ckpt 2>/dev/null | sort -t- -k2 -n | tail -1)
[ -n "$CKPT" ] || { echo "ERROR: no checkpoint in $CKPT_DIR -- did stage 2 finish?"; exit 1; }
echo "    checkpoint $CKPT"

# Prior provenance travels with the checkpoint, not with this script. Print it
# so the log says which prior these weights came from.
SLICE="$THERMO_RESULTS/s34_prior/${ARM}_s${SEED}/_slice_000000.json"
[ -f "$SLICE" ] && { echo "    prior provenance:"; sed 's/^/      /' "$SLICE"; }

if python experiments/run_inference.py \
     --config "configs/eval/s34_${ARM}_${DS}.yaml" \
     --run-name "$RUN" --seeds "$SEED" --model-path "$CKPT"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
