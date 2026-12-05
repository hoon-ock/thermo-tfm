#!/bin/bash
#SBATCH --job-name=tfm_s36t
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --mem=32G
# Two datasets x two rungs.
#SBATCH --array=0-3
#SBATCH --output=logs/slurm-s36t-%A_%a.out
#
# CURVE DEMONSTRATIONS FOR D2 AND D3, ON THE TEMPERATURE AXIS
#
# `demo_d1_*` draws ln gamma1 and ln gamma2 against composition. D2 and D3
# have neither half of that: D2 sits at x1 = 0 exactly and `d2_brouwer`
# forbids a swapped twin outright, and neither split has a single finite
# ln gamma2. The query grid here is temperature at the system's own
# composition, and the figure is one curve rather than a Gibbs-Duhem pair.
#
# RUN BY `s36t_curve_demo.py`, NOT `run_inference.py`. `run_consistency` looks up
# a swapped twin for every system and skips the ones without; on these two
# splits that is every system. Branching it would have put a second path
# through a function whose outputs are committed across five steps, so the
# demonstration gets its own small runner that reuses the same partition,
# the same context pool, the same `DenseGridTask.build`, and the same
# feature-layout handshake.
#
# k = 0 and k = 2: the same two rungs the D1 demonstrations draw, so the
# three datasets can be read against each other.
#
# TABPFN_TOKEN IS REQUIRED: every task constructs a TabPFN model.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

DATASETS=(d2 d3)
KS=(0 2)
check_array_size $(( ${#DATASETS[@]} * ${#KS[@]} )) || exit 1

if [ -z "${TABPFN_TOKEN:-}" ]; then
  echo "ERROR: TABPFN_TOKEN is unset, and every task constructs a TabPFN model."
  echo "       export it on the login node before submitting; sbatch forwards"
  echo "       the submitting environment."
  exit 1
fi

DS="${DATASETS[$(( TASK_ID / ${#KS[@]} ))]}"
K="${KS[$(( TASK_ID % ${#KS[@]} ))]}"
RUN="s36t_${DS}_k${K}"

echo "=== task=$TASK_ID dataset=$DS k=$K -> $RUN ==="

DONE="$THERMO_RESULTS/eval/$RUN/config.json"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  $RUN"
  exit 0
fi

if python experiments/archive/s36t_curve_demo.py \
     --config "configs/eval/s36t_${DS}.yaml" \
     --context-k "$K" --n-systems 6 --run-name "$RUN"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
