#!/bin/bash
# Curves on a dense composition grid: one task per shot rule.
#
# The other driver asks a model about compositions where a measurement exists.
# This one sweeps x1 from 0.005 to 0.995 at one temperature per mixture, so
# the model has to produce a whole curve. Only that can answer a derivative
# (Gibbs-Duhem), an integral (the area test) or a bubble point -- a median of
# 21 unevenly spaced measurements supports none of them.
#
# **All three rungs in one run.** `cross_system_context.k` is a list and `k` is
# a column in the output, so nothing downstream parses a directory name to
# learn the rung. That is why this is 3 tasks and not 27.
#
# **D2 only, and not by choice.** A dense composition grid needs both activity
# coefficients on a composition axis. D1 sits at x1 = 0 with no ln gamma2, and
# D3 has no finite ln gamma2 either.
#
# **No `random` rule here.** The grid picks its shots with a spread picker and
# takes only a one-sided window; there is no random option on this path, and
# the driver refuses rather than recording a rule it did not apply.
#
# Measured on CPU: one rung, one seed, 40 systems cost 1065 s, almost all of
# it the four transformers. GPU, for the same reason the prediction grid uses
# one. `THERMO_DEVICE=cpu` overrides.
#SBATCH --job-name=tfm_curves
#SBATCH --partition=ock
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --mem=48G
#SBATCH --array=0-1
#SBATCH --output=logs/slurm-curves-%A_%a.out

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

RULES=(spread onesided)
check_array_size "${#RULES[@]}" || exit 1

if [ -z "${TABPFN_TOKEN:-}" ]; then
  echo "ERROR: TABPFN_TOKEN is unset, and every task constructs a TabPFN model."
  echo "       export it on the login node before submitting; sbatch forwards"
  echo "       the submitting environment."
  exit 1
fi

RULE="${RULES[$TASK_ID]}"
RUN="curves_d2_${RULE}"
echo "=== task=$TASK_ID rule=$RULE -> $RUN ==="

DONE="$THERMO_RESULTS/eval/$RUN/config.json"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  $RUN"
  exit 0
fi

DEVICE="${THERMO_DEVICE:-cuda}"
if [ "$DEVICE" = "cuda" ]; then
  if ! python -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)'; then
    echo "SUMMARY: failed  $RUN (asked for cuda, torch sees no GPU on this node)"
    exit 1
  fi
  python -c 'import torch; print("  GPU:", torch.cuda.get_device_name(0))'
fi

if python experiments/run_curves.py \
     --config "configs/eval/curves_d2_${RULE}.yaml" \
     --run-name "$RUN" --device "$DEVICE"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
