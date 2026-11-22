#!/bin/bash
# The two prediction runs that are not the main grid.
#
# `ood` asks a different question from the k ladder -- shots on one side of a
# cutoff, scored rows on the other -- and selects a different population for
# it, so it cannot be a slice of the grid.
#
# `variant` scores the continued-pretrained TabICL against its matched
# control. Both arms are the same config with a different `--model-path`, and
# they are separate from the grid because adding two methods to every cell
# would price a supplementary comparison into all 54.
#
# Needs the S3.4 checkpoints under $THERMO_RESULTS/s34_ckpt/{thermo,general}_s<seed>/.
#SBATCH --job-name=tfm_predict_extra
#SBATCH --partition=ock
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=16:00:00
#SBATCH --mem=48G
#SBATCH --array=0-8
#SBATCH --output=logs/slurm-predict-extra-%A_%a.out

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_preamble.inc" || exit 1

DATASETS=(d1 d2 d3)
KINDS=(ood variant_thermo variant_general)
check_array_size "$(( ${#DATASETS[@]} * ${#KINDS[@]} ))" || exit 1

DS="${DATASETS[$(( TASK_ID % ${#DATASETS[@]} ))]}"
KIND="${KINDS[$(( TASK_ID / ${#DATASETS[@]} ))]}"

if [ -z "${TABPFN_TOKEN:-}" ]; then
  echo "ERROR: TABPFN_TOKEN is unset, and the ood runs construct a TabPFN model."
  exit 1
fi

case "$KIND" in
  ood)
    RUN="ood_${DS}"; CONFIG="configs/eval/ood_${DS}.yaml"; EXTRA=()
    ;;
  variant_*)
    ARM="${KIND#variant_}"
    RUN="variant_${ARM}_${DS}_n1000"; CONFIG="configs/eval/variant_${DS}.yaml"
    # Latest step, as the continued-pretraining eval did: the checkpoint the
    # run names is the one it scores, and the resolved config records it.
    CKPT_DIR="$THERMO_RESULTS/s34_ckpt/${ARM}_s0"
    CKPT=$(ls -1 "$CKPT_DIR"/step-*.ckpt 2>/dev/null | sort -t- -k2 -n | tail -1)
    [ -n "$CKPT" ] || { echo "ERROR: no checkpoint in $CKPT_DIR"; exit 1; }
    echo "    checkpoint $CKPT"
    EXTRA=(--model-path "$CKPT")
    ;;
esac

echo "=== task=$TASK_ID kind=$KIND dataset=$DS -> $RUN ==="

DEVICE="${THERMO_DEVICE:-cuda}"

if python experiments/run_inference.py --config "$CONFIG" --run-name "$RUN" \
     --n-context 1000 --device "$DEVICE" "${EXTRA[@]}" --check-current; then
  echo "SUMMARY: skipped (already complete)  $RUN"; exit 0
fi

if [ "$DEVICE" = "cuda" ] && ! python -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)'; then
  echo "SUMMARY: failed  $RUN (asked for cuda, torch sees no GPU on this node)"; exit 1
fi

if python experiments/run_inference.py --config "$CONFIG" \
     --run-name "$RUN" --n-context 1000 --device "$DEVICE" "${EXTRA[@]}"; then
  echo "SUMMARY: ok  $RUN"
else
  echo "SUMMARY: failed  $RUN"; exit 1
fi
