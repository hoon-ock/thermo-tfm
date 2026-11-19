#!/bin/bash
#SBATCH --job-name=tfm_s35rq3f
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --mem=32G
# One task per dataset; the three seeds run inside each.
#SBATCH --array=0-2
#SBATCH --output=logs/slurm-s35rq3f-%A_%a.out
#
# S3.5 Stage C3, RQ3: the frozen Tier 1 TFMs, the toy TFM and the baselines on
# condition extrapolation. The two continued-pretrained TabICLv2 variants are a
# separate script, because `--model-path` applies to every `tabicl` method in a
# config and the two need different checkpoints.
#
# TABPFN_TOKEN IS REQUIRED: this run constructs a TabPFN model and TabPFN
# fetches weights behind a licence acceptance. Checked in seconds rather than
# after hours of other methods.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

DATASETS=(d1 d2 d3)
check_array_size "${#DATASETS[@]}" || exit 1

DS="${DATASETS[$TASK_ID]}"
RUN="s35_rq3_${DS}"

echo "=== task=$TASK_ID dataset=$DS run=$RUN ==="

if [ -z "${TABPFN_TOKEN:-}" ]; then
  echo "ERROR: TABPFN_TOKEN is unset, and this run constructs a TabPFN model."
  echo "       export it on the login node before submitting; sbatch forwards"
  echo "       the submitting environment. See docs/log/2026-11-01-s20-env-smoke.md."
  exit 1
fi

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
