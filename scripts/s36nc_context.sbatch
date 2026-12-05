#!/bin/bash
#SBATCH --job-name=tfm_s36nc
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --mem=48G
# One task per (context size, seed): 6 x 3.
#SBATCH --array=0-17
#SBATCH --output=logs/slurm-s36nc-%A_%a.out
#
# THE BUBBLE POINT AGAINST HOW MUCH CROSS-SYSTEM CONTEXT THE MODEL WAS GIVEN.
#
# S3.6c answered "what does a measurement of the mixture buy, in pressure"
# (the k ladder). S3.6n answered "how much context does accuracy need" -- but
# on `ln gamma`, and on *predictions*, which carry one orientation only. A
# pressure needs both activity coefficients on one composition axis, which is
# the dense grid: a system and its component-swapped twin, queried at x1 and
# 1 - x1. The S3.6n runs set `dense_grid: null`, so no pressure can be
# recovered from them and this sweep has to run the grid itself.
#
# NO NEW CONFIG. `--n-context` overrides `cross_system_context.n_context` as
# well as the task list, so S3.6b's own config is the right one to sweep: same
# 40 systems, same 201-point grid, same seven methods. The only thing that
# moves is the context size.
#
# K IS HELD FIXED at 2 by default (`S36NC_K` overrides). k = 2 is the rung
# S3.6 identifies as where most of the target-measurement gain has arrived, so
# the sweep asks the remaining question: with the measurements fixed, how many
# *other* mixtures does the pressure need.
#
# RUN NAMES CARRY THE SIZE FIRST: `s36nc_d1_n<N>_k<K>_s<seed>`. `run_family`
# strips `_k<K>_s<seed>`, leaving one family per size, which is what the
# figure groups on; `run_k` still reads the rung. Reversing the order would
# fold every size into one family.
#
# TIME: 8 h. S2.4b took 2,033 s for one seed of 40 systems x 7 methods x two
# conditionings x 201 grid points at 1,000 context rows, and S3.6b's own
# array allowed 6 h for the same shape. The 2,000-row tasks are the slow ones
# -- TabPFN and TabICL attend over context rows -- so this allows more.
#
# TABPFN_TOKEN IS REQUIRED: the config carries a TabPFN method.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

SIZES=(50 100 200 500 1000 2000)
SEEDS=(0 1 2)
K="${S36NC_K:-2}"
check_array_size $(( ${#SIZES[@]} * ${#SEEDS[@]} )) || exit 1

if [ -z "${TABPFN_TOKEN:-}" ]; then
  echo "ERROR: TABPFN_TOKEN is unset, and this config constructs a TabPFN model."
  echo "       export it on the login node before submitting; sbatch forwards"
  echo "       the submitting environment."
  exit 1
fi

N="${SIZES[$(( TASK_ID / ${#SEEDS[@]} ))]}"
SEED="${SEEDS[$(( TASK_ID % ${#SEEDS[@]} ))]}"
RUN="s36nc_d1_n${N}_k${K}_s${SEED}"
echo "=== task=$TASK_ID n_context=$N k=$K seed=$SEED -> $RUN ==="

# `config.json` is written last, after every parquet, so its presence means
# the run finished rather than that it started.
DONE="$THERMO_RESULTS/eval/$RUN/config.json"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  $RUN"
  exit 0
fi

if python experiments/run_inference.py \
     --config configs/eval/s36b_d1.yaml \
     --run-name "$RUN" --seeds "$SEED" \
     --context-k "$K" --n-context "$N"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
