#!/bin/bash
#SBATCH --job-name=tfm_s26
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --mem=32G
# One task per seed. Three tasks is below any sensible concurrency cap, so
# unlike S3.3 this array runs unthrottled.
#SBATCH --array=0-2
#SBATCH --output=logs/slurm-s26-%A_%a.out
#
# S2.6: the GP baseline, on the one D1 cell the consistency diagnosis lives on.
# CPU only -- this is scikit-learn and frozen-model inference, no training.
#
# WHY THIS IS ON THE CLUSTER AND S3.3's ANALYSIS WAS NOT. Measured locally
# during the smoke test: the dense grid costs the GP **390 s/system**, because
# every system is conditioned twice (base and swapped component order) and each
# conditioning refits a 42-length-scale ARD kernel on 1,000 rows. That is
# 13 hours for 40 systems x 3 seeds, against the 3.8 h the plan had assumed
# from `s23_cost.csv`'s single-fit figure of 114 s. Total ~20.5 h, which is an
# overnight-plus on a laptop and an ordinary CPU job here.
#
#   predictions   GP 114 s/sys x 50 x 3                      4.8 h
#                 the other seven methods                   ~1.0 h
#   consistency   GP 390 s/sys x 40 x 3                     13.0 h
#                 the other seven (53 s/sys measured)        1.8 h
#                                                     total ~20.5 h, ~7 h/seed
#
# 24 h per task is headroom over that 7 h, because the S3.3 array taught that a
# node can be slower than the laptop the estimate came from. Check the
# partition maximum with `sinfo -p ock -o "%l"` and lower this if 24 h is above
# it.
#
# TABPFN_TOKEN IS REQUIRED. This run constructs a TabPFN model, and TabPFN
# fetches weights behind a licence acceptance. `scripts/README.md` says to set
# it before S3.4 *or a Stage 2 re-run*; this is a Stage 2 re-run. The check
# below fails in seconds rather than after the GP has burned five hours.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

SEEDS=(0 1 2)
check_array_size "${#SEEDS[@]}" || exit 1

SEED="${SEEDS[$TASK_ID]}"
RUN="s26_gp_s${SEED}"

echo "=== task=$TASK_ID seed=$SEED run=$RUN cpus=${SLURM_CPUS_PER_TASK:-?} ==="
echo "    results -> $THERMO_RESULTS"

if [ -z "${TABPFN_TOKEN:-}" ]; then
  echo "ERROR: TABPFN_TOKEN is unset, and this run constructs a TabPFN model."
  echo "       export it on the login node before submitting:"
  echo "           export TABPFN_TOKEN=\"<key>\""
  echo "       sbatch forwards the submitting environment, so exporting it"
  echo "       before sbatch is enough. See docs/log/2026-11-01-s20-env-smoke.md."
  exit 1
fi

# Skip work that already succeeded, the S3.3 pattern. `config.json` is written
# last by run_inference, after every parquet is on disk, so its presence means the
# run finished rather than that it started.
DONE="$THERMO_RESULTS/eval/$RUN/config.json"
if [ -f "$DONE" ]; then
  echo "SUMMARY: skipped (already complete)  seed $SEED"
  exit 0
fi

# No --max-systems. It caps the *dataset*, which collapses the cross-system
# context along with it -- the local smoke ran at 17 context rows against the
# configured 1,000. `s26_report.py` refuses such a directory outright.
if python experiments/run_inference.py --config "configs/eval/${RUN}.yaml"; then
  echo "SUMMARY: ok  seed $SEED"
else
  echo "SUMMARY: failed  seed $SEED"; exit 1
fi
