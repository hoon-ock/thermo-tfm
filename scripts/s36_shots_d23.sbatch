#!/bin/bash
#SBATCH --job-name=tfm_shots13
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --mem=32G
# 0-1: the random-shot ladder on D2 and D3.
# 2-3: RQ3's temperature extrapolation at k = 2 on D2 and D3.
#SBATCH --array=0-3
#SBATCH --output=logs/slurm-shots13-%A_%a.out
#
# FILLING IN D2 AND D3 FOR THE SHOT-PLACEMENT GRIDS
#
# F2-4 (shots drawn, not placed) and F2-5 (shots from one side only) exist on
# D1 alone. Two different reasons, and only one of them was a choice:
#
#   random      D1 only because that is the run that was made. Tasks 0-1
#               here add D2 and D3; nothing in `shot_rule` is D1-specific.
#   one-sided   on **composition**, D1 only and necessarily -- D2 sits at
#               x1 = 0 exactly and 57 of D3's 8,881 systems span more than
#               0.3, which is why `s35_rq3_d{1,3}.yaml` carry the
#               temperature axis alone.
#
# What D2 and D3 *can* have is one-sided extrapolation in **temperature**,
# and `s35_rq3_d{1,3}` already hold its k = 0 and k = 5 rungs. Tasks 2-3 add
# the middle rung so the T-axis grid has the same three rows everywhere.
#
# TASK LINES ARE COPIED FROM THE SOURCE CONFIGS, NOT RETYPED. `min_rows` is
# 10 on D2 and D3 against 15 on D1; a retyped floor would change the eligible
# set and unpair the random run from the spread one, which would make the
# comparison measure its own sampling noise. Checked locally before
# submission: both rules score the same systems at k = 2 and k = 5.
#
# TABPFN_TOKEN IS REQUIRED for tasks 0-1, which construct a TabPFN model.
# Tasks 2-3 do too -- RQ3's frozen config carries tabpfn -- so it is required
# throughout.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

CONFIGS=(s36r_d2 s36r_d3 s35_rq3k2_d2 s35_rq3k2_d3)
check_array_size "${#CONFIGS[@]}" || exit 1

if [ -z "${TABPFN_TOKEN:-}" ]; then
  echo "ERROR: TABPFN_TOKEN is unset, and every task constructs a TabPFN model."
  echo "       export it on the login node before submitting; sbatch forwards"
  echo "       the submitting environment."
  exit 1
fi

RUN="${CONFIGS[$TASK_ID]}"
echo "=== task=$TASK_ID -> $RUN ==="

DONE="$THERMO_RESULTS/eval/$RUN/config.json"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  $RUN"
  exit 0
fi

if python experiments/run_inference.py --config "configs/eval/${RUN}.yaml"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
