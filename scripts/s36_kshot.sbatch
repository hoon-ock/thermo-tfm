#!/bin/bash
#SBATCH --job-name=tfm_s36
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --array=0-26
#SBATCH --output=logs/slurm-s36-%A_%a.out
#
# S3.6 (RQ5): the k = 0, 1, 2, 5, 10 learning curve against current practice.
#
# 3 passes x 3 datasets x 3 seeds. The passes exist because `--model-path`
# rewrites *every* tabicl-typed method in a config, so the two S3.4
# continued-pretrained variants cannot share a run with each other or with the
# frozen `tabicl` row:
#
#   base          nine methods, released weights, no --model-path
#   s34_thermo    one tabicl method <- results/s34_ckpt/thermo_s<seed>
#   s34_general   one tabicl method <- results/s34_ckpt/general_s<seed>
#
# They are paired by construction: `CrossSystemTask.stream_key` drops both `k`
# and the method, so at a given seed all three passes partition and query the
# same systems. `experiments/report_learning_curves.py` verifies that per (seed, k) rather
# than trusting it, and refuses to build a table if it fails.
#
# One pass only:
#   S36_PASSES=base sbatch --array=0-8 scripts/s36_kshot.sbatch
#
# ONE OUTPUT DIRECTORY PER TASK. `run_inference.py` derives its output directory
# from `run_name` alone, so concurrent tasks sharing a config overwrite each
# other and only one seed survives -- the bug that cost the first S3.4 eval its
# run (seeds_run: [1]). `--run-name` carries pass, dataset and seed.
#
# TIME: 12 h, against S3.4's 8. This run is five k values where S3.4 had two,
# on 62-77 D2 systems, and the `base` pass carries nine methods including three
# that condition a frozen TFM per system. D1 and D3 are far cheaper (13-24 and
# 31-38 systems, four k values).
#
# TABPFN_TOKEN IS REQUIRED FOR THE `base` PASS, which constructs a TabPFN model;
# TabPFN fetches weights behind a licence acceptance. Checked below in seconds,
# rather than after the eight other methods have run. The two S3.4 passes carry
# one tabicl method each and do not need it, so `S36_PASSES=s34_thermo` runs
# without a token.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

read -r -a PASSES <<< "${S36_PASSES:-base s34_thermo s34_general}"
DATASETS=(d1 d2 d3)
SEEDS=(0 1 2)
check_array_size $(( ${#PASSES[@]} * ${#DATASETS[@]} * ${#SEEDS[@]} )) || exit 1

if [[ " ${PASSES[*]} " == *" base "* && -z "${TABPFN_TOKEN:-}" ]]; then
  echo "ERROR: TABPFN_TOKEN is unset, and the base pass constructs a TabPFN model."
  echo "       export it on the login node before submitting; sbatch forwards"
  echo "       the submitting environment. See docs/log/2026-11-01-s20-env-smoke.md."
  exit 1
fi

PER_PASS=$(( ${#DATASETS[@]} * ${#SEEDS[@]} ))
PASS="${PASSES[$(( TASK_ID / PER_PASS ))]}"
REST=$(( TASK_ID % PER_PASS ))
DS="${DATASETS[$(( REST / ${#SEEDS[@]} ))]}"
SEED="${SEEDS[$(( REST % ${#SEEDS[@]} ))]}"

RUN="s36_${PASS}_${DS}_s${SEED}"
echo "=== task=$TASK_ID pass=$PASS dataset=$DS seed=$SEED -> $RUN ==="

# Skip work that already succeeded. `config.json` is written last by
# run_inference.py, after every parquet is on disk, so its presence means the run
# finished rather than that it started.
DONE="$THERMO_RESULTS/eval/$RUN/config.json"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  $RUN"
  exit 0
fi

ARGS=(--config "configs/eval/s36_${DS}.yaml" --run-name "$RUN" --seeds "$SEED")

if [ "$PASS" != base ]; then
  VARIANT="${PASS#s34_}"
  CKPT_DIR="$THERMO_RESULTS/s34_ckpt/${VARIANT}_s${SEED}"
  # The highest-numbered checkpoint is the trained model. This is why a stale
  # checkpoint directory must be removed before re-pretraining rather than
  # written over: a leftover step-*.ckpt from an earlier run with a higher
  # number would be picked here without a word.
  CKPT=$(ls -1 "$CKPT_DIR"/step-*.ckpt 2>/dev/null | sort -t- -k2 -n | tail -1)
  [ -n "$CKPT" ] || { echo "ERROR: no checkpoint in $CKPT_DIR -- is S3.4 stage 2 done?"; exit 1; }
  echo "    checkpoint $CKPT"

  # Prior provenance travels with the checkpoint, not with this script. Print
  # it so the log says which prior these weights came from -- the provenance
  # gap that cost S3.4 a re-run.
  SLICE="$THERMO_RESULTS/s34_prior/${VARIANT}_s${SEED}/_slice_000000.json"
  [ -f "$SLICE" ] && { echo "    prior provenance:"; sed 's/^/      /' "$SLICE"; }

  ARGS=(--config "configs/eval/s36_s34_${DS}.yaml" --run-name "$RUN"
        --seeds "$SEED" --model-path "$CKPT")
fi

if python experiments/run_inference.py "${ARGS[@]}"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
