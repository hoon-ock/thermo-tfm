#!/bin/bash
#SBATCH --job-name=tfm_s33
#SBATCH --partition=ock
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --mem=32G
# 6 prior arms x 3 seeds. The %4 caps how many run at once.
#
# THE CAP IS LOAD-BEARING. The first array ran all 18 at once and 13 of them
# never reached even their first 250-step log line in six hours, while the
# two that did finish took 5.84 h each. 18 tasks x 4 threads is far more
# threads than the partition has cores, so they spent the allocation taking
# cores from each other. Fewer at a time finishes sooner in wall clock, not
# later. Raise it only after checking the partition with `sinfo -p ock`.
#SBATCH --array=0-17%4
#SBATCH --output=logs/slurm-s33-%A_%a.out
#
# S3.3: prior ablations on the toy TFM. Deliberately NOT a GPU job.
#
# Measured on this hardware at the configured shape (batch 8, 200-400 rows,
# 42 features): generation 0.12 s/batch, model step 1.39 s on CPU and 0.73 s
# on MPS. So the model dominates, not the prior -- but the absolute cost is
# only ~1.7 h per arm, and 18 CPU tasks running together finish in about the
# wall time one GPU task would spend queueing. A 368k-parameter model does
# not justify 18 accelerators.
#
# Each task is one (arm, seed). Checkpoints land under $THERMO_RESULTS on
# scratch; pull them with rsync afterwards.
#
# SIZING, AND WHY IT CHANGED. The first array was 4 cpus / 6 h, from a local
# measurement of 1.51 s/step. Tasks hit the limit. Two causes, both mine:
# the preamble capped MKL to one thread, which is invisible on the dev
# machine (its torch is built against Accelerate) but throttles every
# training matmul on a Linux node; and 6 h had no headroom for a node slower
# than a laptop. MKL is now uncapped, cpus doubled, and the limit raised --
# check `sinfo -p ock -o "%l"` for the partition maximum and lower this if
# 24 h is above it.
#
# Measured on the cluster, from the first array's own logs: 21019 s for 4000
# steps = 5.25 s/step, against 1.51 s/step here. The MKL fix should close
# much of that gap; 24 h is headroom until a log says otherwise.
#
# A task that still runs out of time is no longer a total loss: the config
# sets checkpoint_at_eval, so model.pt is rewritten every 250 steps.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

ARMS=(fb_ratio000 fb_ratio025 fb_ratio050 fb_ratio100 fb_nrtl fb_three)
SEEDS=(0 1 2)
check_array_size $(( ${#ARMS[@]} * ${#SEEDS[@]} )) || exit 1

ARM="${ARMS[$(( TASK_ID / ${#SEEDS[@]} ))]}"
SEED="${SEEDS[$(( TASK_ID % ${#SEEDS[@]} ))]}"

echo "=== task=$TASK_ID arm=$ARM seed=$SEED cpus=${SLURM_CPUS_PER_TASK:-?} ==="
echo "    results -> $THERMO_RESULTS"

if python experiments/s13_pretrain.py \
     --config "configs/pretrain/${ARM}.yaml" --seeds "$SEED"; then
  echo "SUMMARY: ok  $ARM seed $SEED"
else
  echo "SUMMARY: failed  $ARM seed $SEED"; exit 1
fi
