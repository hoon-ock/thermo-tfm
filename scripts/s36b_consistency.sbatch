#!/bin/bash
#SBATCH --job-name=tfm_s36b
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --mem=32G
#SBATCH --array=0-26
#SBATCH --output=logs/slurm-s36b-%A_%a.out
#
# S3.6b: the thermodynamic-consistency ladder. Does putting measurements in the
# context repair the Gibbs-Duhem coupling that S2.4b measured as failed?
#
# 3 passes x 3 k rungs x 3 seeds. The passes exist for the same mechanical
# reason as S3.6's: `--model-path` rewrites every tabicl-typed method in a
# config, so the two S3.4 checkpoints cannot share a run with each other or
# with the frozen `tabicl` row.
#
#   base          seven methods, released weights, no --model-path
#   s34_thermo    one tabicl method <- results/s34_ckpt/thermo_s<seed>
#   s34_general   one tabicl method <- results/s34_ckpt/general_s<seed>
#
# The k rung comes from `--context-k`, not from a cloned config: the dense grid
# takes its context from `cross_system_context`, so k lives there.
#
# TABPFN_TOKEN IS REQUIRED FOR THE `base` PASS, which constructs a TabPFN
# model. The two S3.4 passes carry one tabicl method each and do not need it,
# so `S36B_PASSES=s34_thermo` runs without a token.
#
# ONE OUTPUT DIRECTORY PER TASK. `run_inference.py` derives its output directory
# from `run_name` alone, so concurrent tasks sharing a config overwrite each
# other -- the bug that cost the first S3.4 eval its run. `--run-name` carries
# pass, k and seed.
#
# TIME: 6 h. Measured from S2.4b, which took 2,033 s for one seed of 40 systems
# x 7 methods x two conditionings x 201 grid points. The base pass here is the
# same shape, so ~34 min per cell with headroom for a slower node; the two S3.4
# passes carry two methods and cost roughly a third of that.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

read -r -a PASSES <<< "${S36B_PASSES:-base s34_thermo s34_general}"
KS=(0 2 5)
SEEDS=(0 1 2)
check_array_size $(( ${#PASSES[@]} * ${#KS[@]} * ${#SEEDS[@]} )) || exit 1

if [[ " ${PASSES[*]} " == *" base "* && -z "${TABPFN_TOKEN:-}" ]]; then
  echo "ERROR: TABPFN_TOKEN is unset, and the base pass constructs a TabPFN model."
  echo "       export it on the login node before submitting; sbatch forwards"
  echo "       the submitting environment. See docs/log/2026-11-01-s20-env-smoke.md."
  exit 1
fi

PER_PASS=$(( ${#KS[@]} * ${#SEEDS[@]} ))
PASS="${PASSES[$(( TASK_ID / PER_PASS ))]}"
REST=$(( TASK_ID % PER_PASS ))
K="${KS[$(( REST / ${#SEEDS[@]} ))]}"
SEED="${SEEDS[$(( REST % ${#SEEDS[@]} ))]}"

RUN="s36b_${PASS}_d1_k${K}_s${SEED}"
echo "=== task=$TASK_ID pass=$PASS k=$K seed=$SEED -> $RUN ==="

# `config.json` is written last by run_inference.py, after every parquet is on disk,
# so its presence means the run finished rather than that it started.
DONE="$THERMO_RESULTS/eval/$RUN/config.json"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  $RUN"
  exit 0
fi

ARGS=(--config configs/eval/s36b_d1.yaml --run-name "$RUN"
      --seeds "$SEED" --context-k "$K")

if [ "$PASS" != base ]; then
  VARIANT="${PASS#s34_}"
  CKPT_DIR="$THERMO_RESULTS/s34_ckpt/${VARIANT}_s${SEED}"
  # The highest-numbered checkpoint is the trained model. A stale directory
  # must be removed before re-pretraining rather than written over: a leftover
  # step-*.ckpt with a higher number would be picked here without a word.
  CKPT=$(ls -1 "$CKPT_DIR"/step-*.ckpt 2>/dev/null | sort -t- -k2 -n | tail -1)
  [ -n "$CKPT" ] || { echo "ERROR: no checkpoint in $CKPT_DIR -- is S3.4 stage 2 done?"; exit 1; }
  echo "    checkpoint $CKPT"

  # Prior provenance travels with the checkpoint, not with this script. Print
  # it so the log says which prior these weights came from.
  SLICE="$THERMO_RESULTS/s34_prior/${VARIANT}_s${SEED}/_slice_000000.json"
  [ -f "$SLICE" ] && { echo "    prior provenance:"; sed 's/^/      /' "$SLICE"; }

  ARGS=(--config configs/eval/s36b_s34_d1.yaml --run-name "$RUN"
        --seeds "$SEED" --context-k "$K" --model-path "$CKPT")
fi

if python experiments/run_inference.py "${ARGS[@]}"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
