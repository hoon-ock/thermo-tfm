#!/bin/bash
#SBATCH --job-name=tfm_s35eval
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --mem=32G
# One task per synthetic split.
#SBATCH --array=0-11
#SBATCH --output=logs/slurm-s35eval-%A_%a.out
#
# S3.5 Stage C1/C2: every model-form variant on every synthetic split.
#
# One output directory per task, which is not a style choice: S3.4's first
# evaluation ran three seeds concurrently against a config whose `run_name` is
# fixed, they wrote the same directory, and two seeds were lost. `--run-name`
# carries the split here for the same reason.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

SPLITS=(
  synth_fb_nrtl synth_fb_wilson synth_fb_uniquac
  synth_fb_uniquac_rq00 synth_fb_uniquac_rq25
  synth_fb_uniquac_rq50 synth_fb_uniquac_rq75
  synth_fb_nrtl_scale050 synth_fb_nrtl_scale150
  synth_fb_wilson_scale050 synth_fb_wilson_scale150
  synth_fb_three
)
check_array_size ${#SPLITS[@]} || exit 1

SPLIT="${SPLITS[$TASK_ID]}"
RUN="s35_rq4_${SPLIT#synth_fb_}"

echo "=== task=$TASK_ID split=$SPLIT -> $RUN ==="

# config.json is written last by run_inference, after every parquet, so its presence
# means the run finished rather than that it started.
DONE="$THERMO_RESULTS/eval/$RUN/config.json"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  $RUN"
  exit 0
fi

if python experiments/run_inference.py --config configs/eval/s35_rq4.yaml \
     --splits "$SPLIT" --run-name "$RUN"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
