#!/bin/bash
# The process-modelling pipeline, steps 1 and 2, in the two environments they
# need (PROCESS_MODELING_MEMO section 6b).
#
#   bash scripts/run_process_steps.sh            # both steps
#   bash scripts/run_process_steps.sh 1          # selection only
#   bash scripts/run_process_steps.sh 2          # design agreement only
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
  step "step 1: select and freeze the D2 systems  [frozen env]"
  "$FROZEN" experiments/select_process_systems.py
fi

if [ "$WHICH" = all ] || [ "$WHICH" = 2 ]; then
  [ -x "$DESIGN" ] || die "no design python at $DESIGN -- see the header for how to build it"
  [ -f data/splits/process_d2.json ] || die "step 1 has not run: data/splits/process_d2.json is missing"
  step "step 2: design, and check it against BioSTEAM  [design env]"
  # BioSTEAM's vessel-sizing warnings are expected on these laboratory-scale
  # flows and drown everything else, so they are filtered rather than silenced
  # at the source.
  PYTHONPATH=src "$DESIGN" experiments/check_design_agreement.py 2>&1 \
    | grep -v -e DesignWarning -e RuntimeWarning -e 'warn(' -e 'return method' -e '_register'
fi

step "done"
echo "artifacts: reports/tables/process/"
