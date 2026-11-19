#!/bin/bash
#SBATCH --job-name=tfm_s34bench
#SBATCH --partition=ock
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:40:00
#SBATCH --mem=48G
#SBATCH --output=logs/slurm-s34bench-%j.out
#
# S3.4 stage 0: how fast is a TabICL step on this GPU?
#
# max_steps is otherwise a guess. TabICL's own recipe is batch 512 x 60k
# steps, which is far out of reach here; a continued-pretraining run is much
# shorter, but how much shorter depends on a number nobody has measured on
# this hardware. Run this, read s/step, then choose max_steps from a
# wall-clock budget rather than inventing one.
#
# Also the first thing that downloads the released checkpoint, so it warms
# HF_HOME for every later stage.

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

STEPS="${STEPS:-50}"
BATCH="${BATCH:-32}"
PRIOR="$THERMO_RESULTS/s34_bench_prior"

echo "=== S3.4 benchmark: $STEPS steps, batch $BATCH, 1 GPU ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "HF_HOME=$HF_HOME"

rm -rf "$PRIOR"
echo "--- generating $STEPS prior files"
python experiments/archive/s34_make_prior.py --arm thermo --seed 0 \
  --start 0 --count "$STEPS" --out "$PRIOR" --steps-total "$STEPS" --batch-size "$BATCH" || exit 1

echo "--- training"
START=$(date +%s)
python experiments/archive/s34_train.py --prior-dir "$PRIOR" --out "$THERMO_RESULTS/s34_bench_ckpt" \
  --max-steps "$STEPS" --batch-size "$BATCH" --seed 0 || exit 1
END=$(date +%s)

ELAPSED=$((END - START))
python - "$ELAPSED" "$STEPS" <<'PY'
import sys
elapsed, steps = int(sys.argv[1]), int(sys.argv[2])
per = elapsed / steps
print(f"\n=== RESULT ===")
print(f"  {elapsed} s for {steps} steps  ->  {per:.2f} s/step")
print(f"  wall-clock budget -> max_steps:")
for hours in (2, 4, 8, 12):
    print(f"    {hours:2d} h  ->  {int(hours*3600/per):6d} steps")
print("\n  Pick one, set MAX_STEPS in s34_prior.sbatch and s34_pretrain.sbatch,")
print("  and remember the prior directory must hold at least that many files.")
PY
