#!/bin/bash
# The process-modelling pipeline, steps 1 and 2, in the two environments they
# need (PROCESS_MODELING_MEMO section 6b).
#
#   bash scripts/run_process_steps.sh            # all steps, in order
#   bash scripts/run_process_steps.sh 1          # selection only
#   bash scripts/run_process_steps.sh 2          # design agreement only
#   bash scripts/run_process_steps.sh 3          # reference designs only
#   bash scripts/run_process_steps.sh 4           # step 4's dry run
#   bash scripts/run_process_steps.sh 4b          # score + report step 4's grids
#   bash scripts/run_process_steps.sh 5           # step 5's MESH check of the reference
#
# Step 4's inference does NOT run here -- it belongs on the cluster
# (scripts/process_s4_predict.sbatch). What "4" runs is the dry run, which
# builds every context and query and calls no model.
#
# Run from a second checkout, export PYTHONPATH=$PWD/src first: an editable
# install names one checkout by path, and these scripts write where the
# imported package lives.
#
# Step 1 runs in the frozen environment, which has the project's dependencies
# and produced every committed Stage 2-3 number. Step 2 runs in a separate
# design environment, because thermosteam needs Python >= 3.12 (it uses a
# backslash inside an f-string expression) and because a column solve is not
# worth disturbing the environment the published results came from.
#
#   conda create -y -n thermo-tfm-design python=3.13
#   "$HOME/miniconda3/envs/thermo-tfm-design/bin/pip" install biosteam
#
# `thermotfm.process` imports neither torch nor rdkit, so PYTHONPATH is enough
# in the design environment and the package need not be installed there.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

FROZEN="${THERMO_FROZEN_PYTHON:-$HOME/miniconda3/envs/thermo-tfm-frozen/bin/python}"
DESIGN="${THERMO_DESIGN_PYTHON:-$HOME/miniconda3/envs/thermo-tfm-design/bin/python}"
WHICH="${1:-all}"

die () { printf '\033[31mFAIL\033[0m %s\n' "$*" >&2; exit 1; }
step () { printf '\n\033[1m== %s\033[0m\n' "$*"; }

[ -x "$FROZEN" ] || die "no frozen python at $FROZEN (set THERMO_FROZEN_PYTHON)"

if [ "$WHICH" = all ] || [ "$WHICH" = 1 ]; then
  step "step 1: select and freeze the D1 systems  [frozen env]"
  "$FROZEN" experiments/select_process_systems.py
fi

if [ "$WHICH" = all ] || [ "$WHICH" = 2 ]; then
  [ -x "$DESIGN" ] || die "no design python at $DESIGN -- see the header for how to build it"
  [ -f data/splits/process_d1.json ] || die "step 1 has not run: data/splits/process_d1.json is missing"
  step "step 2: design, and check it against BioSTEAM  [design env]"
  # BioSTEAM's vessel-sizing warnings are expected on these laboratory-scale
  # flows and drown everything else, so they are filtered rather than silenced
  # at the source.
  PYTHONPATH=src "$DESIGN" experiments/check_design_agreement.py 2>&1 \
    | grep -v -e DesignWarning -e RuntimeWarning -e 'warn(' -e 'return method' -e '_register'
  # After step 2, not after step 1: it reads step 2's design table. It ran
  # first for as long as that table was already on disk from an earlier run.
  step "step 2b: mark the industrially significant subset  [frozen env]"
  "$FROZEN" experiments/select_tier_a.py
fi

if [ "$WHICH" = all ] || [ "$WHICH" = 3 ]; then
  [ -f data/splits/process_d1.json ] || die "step 1 has not run"
  [ -f reports/tables/process/design_agreement.csv ] \
    || die "step 2 has not run: the degenerate-spec exclusion comes from it"
  step "step 3: model-free reference designs and their bootstrap  [frozen env]"
  "$FROZEN" experiments/build_reference_designs.py
fi

if [ "$WHICH" = all ] || [ "$WHICH" = 4 ]; then
  [ -f data/splits/process_d1_reference.json ] || die "step 3 has not run"
  step "step 4 dry run: build every context and query, call no model  [frozen env]"
  "$FROZEN" experiments/predict_process_curves.py \
    --config configs/eval/process_s4.yaml --dry-run | tail -5
fi

# Not in "all": it needs the cluster's grids, which only exist after step 4a.
if [ "$WHICH" = 4b ]; then
  ls results/process/process_s4/grids_*.parquet >/dev/null 2>&1 \
    || die "no grids in results/process/process_s4 -- step 4a runs on the cluster
       (sbatch scripts/process_s4_predict.sbatch), then copy them back"
  step "step 4b: design and score from the saved grids  [frozen env]"
  "$FROZEN" experiments/score_process_designs.py --run process_s4
  [ -x "$DESIGN" ] || die "no design python at $DESIGN"
  step "step 5: the same designs in a rigorous MESH column  [design env]"
  # The tag is the one the report scripts read (`--tag process_tiera`);
  # without it this writes `mesh_methods.csv`, which nothing downstream opens.
  PYTHONPATH=src "$DESIGN" experiments/verify_process_designs.py --methods \
    --tier-a-only --tag process_tiera 2>&1 \
    | grep -v -e DesignWarning -e RuntimeWarning -e 'warn(' -e 'return method' -e '_register'
fi

if [ "$WHICH" = all ] || [ "$WHICH" = 5 ]; then
  [ -x "$DESIGN" ] || die "no design python at $DESIGN -- see the header"
  [ -f data/splits/process_d1_reference.json ] || die "step 3 has not run"
  step "step 5: run the reference designs in a rigorous MESH column  [design env]"
  # Only the reference designs here. Adding --methods simulates step 4's
  # designs too, which needs step 4 to have run on the cluster first.
  PYTHONPATH=src "$DESIGN" experiments/verify_process_designs.py 2>&1 \
    | grep -v -e DesignWarning -e RuntimeWarning -e 'warn(' -e 'return method' -e '_register'
fi

step "done"
echo "artifacts: reports/tables/process/"
