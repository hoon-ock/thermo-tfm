#!/bin/bash
#SBATCH --job-name=tfm_s36ctx
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --mem=48G
# One task per context size.
#SBATCH --array=0-5
#SBATCH --output=logs/slurm-s36ctx-%A_%a.out
#
# HOW MUCH CROSS-SYSTEM CONTEXT DOES A TFM ACTUALLY NEED?
#
# `DEFAULT_N_CONTEXT` is 1,000 and its docstring claims "S2.4 sweeps it".
# S2.4 does not. Every eval config in the repository sets 1,000, every saved
# prediction carries 1,000 (+k), and the only reason on record is S2.2a's
# note that TabPFN warns above 1,000 samples on CPU. A hardware limit became
# a design constant and then described itself as a measured one.
#
# This matters to the claim, not just to cost. The paper says that putting
# *other mixtures* in the context beats current practice. It cannot yet say
# how many other mixtures that takes -- and if the curve saturates early,
# the method works on small databases too, which is a stronger result than
# the one currently written.
#
# 2,000 is included deliberately: it is above the point where TabPFN warns,
# so it also tests whether the limit that set the constant costs anything.
# It is the task most likely to be slow or to fail, which is why it is last.
#
# PAIRED BY CONSTRUCTION, CHECKED BEFORE SUBMISSION. `_partition` and the
# target draw consume `rng` before the pool is sampled from a *spawned*
# stream, so the context size cannot move which systems are scored. Verified
# locally at all six sizes: identical system lists at every size and seed,
# realised context rows tracking the request exactly.
#
# One run directory per point: the task name does not carry `n_context`, so
# two points in one config would write to the same task and collide.
#
# TABPFN_TOKEN IS REQUIRED: every task constructs a TabPFN model.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

SIZES=(50 100 200 500 1000 2000)
check_array_size "${#SIZES[@]}" || exit 1

if [ -z "${TABPFN_TOKEN:-}" ]; then
  echo "ERROR: TABPFN_TOKEN is unset, and every task constructs a TabPFN model."
  echo "       export it on the login node before submitting; sbatch forwards"
  echo "       the submitting environment."
  exit 1
fi

N="${SIZES[$TASK_ID]}"
RUN="s36n_d2_n${N}"
echo "=== task=$TASK_ID n_context=$N -> $RUN ==="

DONE="$THERMO_RESULTS/eval/$RUN/config.json"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  $RUN"
  exit 0
fi

if python experiments/run_inference.py \
     --config configs/eval/s36n_d2.yaml \
     --run-name "$RUN" --n-context "$N"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
