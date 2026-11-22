#!/bin/bash
# Curves on a dense composition grid: everything the curve-based analyses read.
#
# The prediction driver asks a model about compositions where a measurement
# exists. This one sweeps x1 from 0.005 to 0.995 at one temperature per
# mixture, so the model has to draw a whole curve -- the only way to reach a
# derivative (Gibbs-Duhem), an integral (the area test) or a bubble point.
#
# **D2 only, and not by choice.** A dense composition grid needs both activity
# coefficients on a composition axis. D1 sits at x1 = 0 with no ln gamma2, and
# D3 has no finite ln gamma2 either.
#
# `k` and the seed are columns of what the driver writes, so a cell here is a
# directory per (variant, context size) rather than per (variant, k, seed).
# That is 13 runs where the three families it replaces needed 54.
#
#   curves_d2_spread_n<N>        6 sizes   the ladder and the context axis
#   curves_d2_onesided_n1000     1         what confining the shots costs
#   curves_d2_<variant>_s<seed>  6         the two continued-pretrained checkpoints
#
# The checkpoints are the exception to "seeds inside one run": a checkpoint
# *is* the model trained with that seed, so those six carry one seed each and
# the driver refuses `--model-path` with more.
#
# `THERMO_DEVICE=cpu` overrides the GPU default.
#SBATCH --job-name=tfm_curves
#SBATCH --partition=ock
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --mem=48G
#SBATCH --array=0-12
#SBATCH --output=logs/slurm-curves-%A_%a.out

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

# One line per cell: "<run name>|<config>|<extra args>". Written out rather
# than computed from nested loops, because the three groups do not share an
# index space and a reader should be able to count the cells.
CELLS=(
  "curves_d2_spread_n50|curves_d2_spread|--n-context 50"
  "curves_d2_spread_n100|curves_d2_spread|--n-context 100"
  "curves_d2_spread_n200|curves_d2_spread|--n-context 200"
  "curves_d2_spread_n500|curves_d2_spread|--n-context 500"
  "curves_d2_spread_n1000|curves_d2_spread|--n-context 1000"
  "curves_d2_spread_n2000|curves_d2_spread|--n-context 2000"
  "curves_d2_onesided_n1000|curves_d2_onesided|--n-context 1000"
  "curves_d2_thermo_s0|curves_d2_s34|--seeds 0 --ckpt thermo_s0"
  "curves_d2_thermo_s1|curves_d2_s34|--seeds 1 --ckpt thermo_s1"
  "curves_d2_thermo_s2|curves_d2_s34|--seeds 2 --ckpt thermo_s2"
  "curves_d2_general_s0|curves_d2_s34|--seeds 0 --ckpt general_s0"
  "curves_d2_general_s1|curves_d2_s34|--seeds 1 --ckpt general_s1"
  "curves_d2_general_s2|curves_d2_s34|--seeds 2 --ckpt general_s2"
)
check_array_size "${#CELLS[@]}" || exit 1

IFS='|' read -r RUN CONFIG EXTRA <<< "${CELLS[$TASK_ID]}"
echo "=== task=$TASK_ID -> $RUN ($CONFIG) ==="

# TabPFN is only constructed by the configs that carry it; the checkpoint
# cells are a TabICL checkpoint and the constant predictor.
if [[ "$CONFIG" != curves_d2_s34 && -z "${TABPFN_TOKEN:-}" ]]; then
  echo "ERROR: TABPFN_TOKEN is unset and $CONFIG constructs a TabPFN model."
  exit 1
fi

DONE="$THERMO_RESULTS/eval/$RUN/config.json"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  $RUN"
  exit 0
fi

# `--ckpt <dir>` is resolved here, not by the driver: the highest-numbered
# checkpoint is the trained model, and a stale directory must be removed
# before re-pretraining rather than written over -- a leftover step-*.ckpt
# with a higher number would be picked without a word.
if [[ "$EXTRA" == *--ckpt* ]]; then
  CKPT_NAME="${EXTRA##*--ckpt }"
  EXTRA="${EXTRA%% --ckpt*}"
  CKPT_DIR="$THERMO_RESULTS/s34_ckpt/${CKPT_NAME}"
  CKPT=$(ls -1 "$CKPT_DIR"/step-*.ckpt 2>/dev/null | sort -t- -k2 -n | tail -1)
  [ -n "$CKPT" ] || { echo "SUMMARY: failed  $RUN (no checkpoint in $CKPT_DIR)"; exit 1; }
  echo "  checkpoint: $CKPT"
  EXTRA="$EXTRA --model-path $CKPT --n-context 1000"
fi

DEVICE="${THERMO_DEVICE:-cuda}"
if [ "$DEVICE" = "cuda" ]; then
  if ! python -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)'; then
    echo "SUMMARY: failed  $RUN (asked for cuda, torch sees no GPU on this node)"
    exit 1
  fi
  python -c 'import torch; print("  GPU:", torch.cuda.get_device_name(0))'
fi

# shellcheck disable=SC2086
if python experiments/run_curves.py \
     --config "configs/eval/${CONFIG}.yaml" \
     --run-name "$RUN" --device "$DEVICE" $EXTRA; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
