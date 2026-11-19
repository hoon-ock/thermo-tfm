#!/bin/bash
#SBATCH --job-name=tfm_s36o
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --mem=32G
# Three one-sided cells; k = 0 is reused from the spread runs.
#SBATCH --array=0-2
#SBATCH --output=logs/slurm-s36o-%A_%a.out
#
# ONE-SIDED CURVE DEMONSTRATIONS FOR D1 AND D3
#
# `demo_d2_onesided` confines the k shots to x1 <= 0.5 while the grid still
# spans [0, 1], so the far half of the drawn curve is extrapolation rather
# than interpolation between the shots. Without it, "two measurements fix
# the curve" is a statement about interpolation whether or not it says so.
#
# THE WINDOW HAD TO CHANGE FORM TO COME HERE. `shot_x_range` is an absolute
# composition window, which works because every system shares [0, 1]. A
# temperature window cannot be absolute: one D1 system spans 273-373 K and
# another 293-556 K, so "T <= 350 K" is the whole curve for the first and a
# third of the second. `--shot-fraction 0.5` takes the lower half of each
# system's *own* range on whichever axis is being swept, which means the
# same thing on both. The composition path is untouched and asserted
# bit-identical in `tests/test_tasks.py`.
#
# ONLY k = 2 RUNS HERE. At k = 0 there are no shots, so the window changes
# nothing and the existing `s36t_*_k0` / `s36tx_d3_k0` runs are the left
# column -- exactly as `DEMO_RUNS_ONESIDED` reuses D2's k = 0 run.
#
# Eligibility is checked against the window: a system needs k distinct rows
# inside the lower half, not merely k rows. Verified before submission --
# six systems picked per seed on all three demonstrations, of which 4-6
# overlap the matching k = 0 run, which is what the figure pairs on.
#
# TABPFN_TOKEN IS REQUIRED: every task constructs a TabPFN model.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

# run name | config | axis
CELLS=("s36o_d1_k2|configs/eval/s36t_d1.yaml|T"
       "s36o_d3_k2|configs/eval/s36t_d3.yaml|T"
       "s36ox_d3_k2|configs/eval/s36tx_d3.yaml|x")
check_array_size "${#CELLS[@]}" || exit 1

if [ -z "${TABPFN_TOKEN:-}" ]; then
  echo "ERROR: TABPFN_TOKEN is unset, and every task constructs a TabPFN model."
  echo "       export it on the login node before submitting; sbatch forwards"
  echo "       the submitting environment."
  exit 1
fi

IFS='|' read -r RUN CONFIG AXIS <<< "${CELLS[$TASK_ID]}"

echo "=== task=$TASK_ID $RUN  config=$CONFIG axis=$AXIS fraction=0.5 ==="

DONE="$THERMO_RESULTS/eval/$RUN/config.json"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  $RUN"
  exit 0
fi

if python experiments/archive/s36t_curve_demo.py \
     --config "$CONFIG" --axis "$AXIS" --shot-fraction 0.5 \
     --context-k 2 --n-systems 6 --run-name "$RUN"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
