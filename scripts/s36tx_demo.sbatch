#!/bin/bash
#SBATCH --job-name=tfm_s36tx
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --mem=32G
# D3 only, two rungs.
#SBATCH --array=0-1
#SBATCH --output=logs/slurm-s36tx-%A_%a.out
#
# CURVE DEMONSTRATIONS FOR D3 ON THE COMPOSITION AXIS
#
# The only `ln gamma` against `x1` curve this project can draw outside D1.
# D2 cannot have one: x1 takes a single value (0) in all 20,870 of its rows,
# so a composition curve there is undefined, not merely unavailable. D3 can,
# barely -- 70 of its 8,881 systems move in composition and 27 carry at
# least 5 points spanning at least 0.5 in x1 on one isotherm.
#
# WHY IT IS WORTH TWO CELLS. UNIFAC declines every ionic-liquid system in D3
# (S3.6: all 104, so practice has no k = 0 answer at all) and
# `nrtl_fit_target` has nothing to fit. The panel therefore shows a curve
# from each TFM and an empty place where the parametric reference sits on
# every other figure in the paper. That is S3.6's D3 column as a picture.
#
# WHAT IT IS NOT. No finite `ln gamma2` exists anywhere in D3, so this is one
# curve and there is no Gibbs-Duhem pair. And 27 systems is 0.3% of D3,
# nearly all water + ionic liquid, so the panels speak for that corner.
#
# RUN BY `s36t_curve_demo.py --axis x`, NOT `run_inference.py`, for the same
# reason the temperature demonstrations are: `run_consistency` looks up a
# component-swapped twin for every system and D3 has none.
#
# TABPFN_TOKEN IS REQUIRED: every task constructs a TabPFN model.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

KS=(0 2)
check_array_size "${#KS[@]}" || exit 1

if [ -z "${TABPFN_TOKEN:-}" ]; then
  echo "ERROR: TABPFN_TOKEN is unset, and every task constructs a TabPFN model."
  echo "       export it on the login node before submitting; sbatch forwards"
  echo "       the submitting environment."
  exit 1
fi

K="${KS[$TASK_ID]}"
RUN="s36tx_d3_k${K}"

echo "=== task=$TASK_ID dataset=d3 axis=x k=$K -> $RUN ==="

DONE="$THERMO_RESULTS/eval/$RUN/config.json"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  $RUN"
  exit 0
fi

if python experiments/archive/s36t_curve_demo.py \
     --config configs/eval/s36tx_d3.yaml --axis x \
     --context-k "$K" --n-systems 6 --run-name "$RUN"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
