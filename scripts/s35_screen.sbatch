#!/bin/bash
#SBATCH --job-name=tfm_s35screen
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --output=logs/slurm-s35screen-%j.out
#
# S3.5 Stage A gate: the cross-prior model-form screen.
#
# A batch job rather than a login-node run, and not by preference: the first
# attempt ran ~30 min on the login node and was SIGKILLed (exit 137). The
# diagnostic generates 3 priors x 24 batches x 32 Framing B tables and then
# forwards nine checkpoints over them, which is a compute-node workload.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

RUN="s35_crossprior"
DONE="$THERMO_RESULTS/eval/$RUN/config.json"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  $RUN"
  exit 0
fi

echo "=== $RUN ==="
if python experiments/run_inference.py --config "configs/eval/${RUN}.yaml"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
