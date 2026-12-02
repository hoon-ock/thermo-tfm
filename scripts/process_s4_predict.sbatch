#!/bin/bash
#SBATCH --job-name=tfm_ps4
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --array=0-6
#SBATCH --output=logs/slurm-ps4-%A_%a.out
#
# Step 4a of the process-modelling comparison: the activity-coefficient grids
# the column designs are built from (PROCESS_MODELING_MEMO section 6b).
#
# ONE ARRAY TASK PER METHOD, AND ONE PARQUET PER METHOD. The methods are
# independent -- each answers the same queries from the same context -- so
# splitting by method gives seven equal shards.
#
# The first submission lost six of the seven: every task wrote
# `results/process/process_s4/grids.parquet`, so each overwrote the one before
# and only the last finisher (tabpfn) survived, with all seven tasks reporting
# COMPLETED. `predict_process_curves.py` now writes `grids_<method>.parquet`
# and `score_process_designs.py` globs them, so a task that dies shows up as a
# missing method rather than a quietly smaller table.
#
# Scale, measured from `--dry-run` on the 33 industrially named systems:
#
#   33 systems x 93 configurations = 3,069, of which 1,887 are distinct
#   (duplicate shot sets within a seed are dropped; see process/shots.py)
#   x 7 methods x 2 component orderings = 26,418 inference calls
#   each answering 51 x 11 = 561 query points from a 1,000-row context
#
# Set PROCESS_S4_ALL=1 to run all 160 systems with a feasible reference design
# instead of the 33. Roughly five times the cost; the tiering decision is in
# docs/log/2026-11-23-process-tier-a-industrial-subset.md section 4.
#
# The design half does NOT run here. `score_process_designs.py` reads these
# grids on the Mac, in the BioSTEAM environment, and calls no model -- so every
# table regenerates from disk, which is what CLAUDE.md requires.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/_preamble.inc

METHODS=(unifac tabpfn tabicl causilo tabdpt fb_three constant)
METHOD="${METHODS[$SLURM_ARRAY_TASK_ID]}"

CONFIG=configs/eval/process_s4.yaml
if [ "${PROCESS_S4_ALL:-0}" = "1" ]; then
  # `tier_a_only` lives in the config, so overriding it here would mean two
  # places to look. Copy the config instead and edit the one line, so the run
  # that produced a result still carries its own settings.
  CONFIG=configs/eval/process_s4_all.yaml
  [ -f "$CONFIG" ] || {
    sed 's/tier_a_only: true/tier_a_only: false/; s/^run_name: process_s4$/run_name: process_s4_all/' \
      configs/eval/process_s4.yaml > "$CONFIG"
    echo "wrote $CONFIG"
  }
fi

echo "method $METHOD   config $CONFIG"
# No empty-array expansion anywhere: `"${arr[@]}"` on an empty array is an
# unbound-variable error under `set -u` on bash before 4.4, which is what a
# cluster login image may still carry, and it would fail only there.
python experiments/predict_process_curves.py \
  --config "$CONFIG" --methods "$METHOD"
