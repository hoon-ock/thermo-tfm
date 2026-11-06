#!/bin/bash
# Build the conda environment this repo needs on HCC.
#
#   bash scripts/make_env.sh              # create or update, then verify
#   bash scripts/make_env.sh --dry-run    # print the plan, touch nothing
#
# Run on a LOGIN node: it downloads several GB and compute nodes have no
# network. Idempotent -- re-running updates an existing env rather than
# failing.
#
# WHERE IT INSTALLS, AND WHY NOT HOME. The env carries CUDA torch and four TFM
# packages and runs to several GB. A home quota is exactly where that fails at
# 90% with a confusing error, which is the same reason this project keeps
# HF_HOME and the prior spill off home. `conda activate` takes a path, so
# nothing downstream cares.
#
#   THERMO_ENV   where to build        (default /work/$USER/envs/thermo-tfm)
#   PYVER        python version        (default 3.11, matching the dev machine)
#
# TWO NOTES FOR LATER, BOTH DELIBERATE:
#
#  * `tabpfn` needs a licence acceptance and a TABPFN_TOKEN, but only when a
#    model is *instantiated* and weights are fetched -- never to install. S3.3
#    does not construct one. Deal with the token when S3.4 or a Stage 2 re-run
#    needs it.
#  * pyproject documents an OpenMP collision for xgboost. That is an Apple
#    Silicon problem. On Linux the pip wheel is fine; do not copy the macOS
#    workaround here.
set -o pipefail

DRY_RUN=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1

ENV_PATH="${THERMO_ENV:-/work/$USER/envs/thermo-tfm}"
PYVER="${PYVER:-3.11}"
ROOT="${THERMO_ROOT:-$PWD}"

[ -f "$ROOT/pyproject.toml" ] || {
  echo "ERROR: $ROOT is not the repository root (no pyproject.toml)."
  echo "       Run this from the repo root, or set THERMO_ROOT."
  exit 1; }

say () { echo "  $*"; }
run () {
  if [ "$DRY_RUN" = 1 ]; then echo "  [dry-run] $*"; else
    echo "  + $*"; "$@" || { echo "ERROR: command failed: $*"; exit 1; }
  fi
}

echo "=== thermo-tfm environment ==="
say "repo        $ROOT"
say "env path    $ENV_PATH"
say "python      $PYVER"
say "extras      frozen, pretrain, dev"
echo

command -v conda >/dev/null 2>&1 || {
  echo "ERROR: conda not on PATH. Run 'module load anaconda' first."; exit 1; }

# `conda run`/`activate` inside a non-interactive shell needs the hook.
eval "$(conda shell.bash hook)" || exit 1

if [ -d "$ENV_PATH" ]; then
  say "env exists -- updating in place"
else
  run conda create -y -p "$ENV_PATH" "python=$PYVER"
fi

run conda activate "$ENV_PATH"
run python -m pip install --upgrade pip
# Everything, from pyproject -- no second list to drift from it.
run python -m pip install -e "$ROOT[frozen,pretrain,dev]"

if [ "$DRY_RUN" = 1 ]; then
  echo; echo "dry run complete; nothing was changed."; exit 0
fi

# Verify rather than assume. An install that "succeeded" but cannot import is
# the failure this exists to catch, and it is silent otherwise.
echo
echo "=== verifying ==="
python - <<'PY' || { echo "ERROR: environment does not import cleanly."; exit 1; }
import importlib.metadata as md
import thermotfm, torch  # noqa: F401

print(f"  thermotfm imports OK   (python {__import__('sys').version.split()[0]})")
for pkg in ("torch", "numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "rdkit",
            "thermo", "chemicals", "schedulefree",
            "tabpfn", "tabicl", "causilo", "tabdpt", "xgboost",
            "wandb", "transformers", "pytest"):
    try:
        print(f"  {pkg:14s} {md.version(pkg)}")
    except Exception:
        print(f"  {pkg:14s} MISSING")
print(f"  cuda available         {torch.cuda.is_available()}")
PY

cat <<'MSG'

=== next ===
  conda activate ENVPATH
  python -m pytest tests/ -q            # should match the dev machine
  sbatch --array=0 scripts/s33_ablations.sbatch   # ONE task first
  # only once that task reports "SUMMARY: ok":
  sbatch scripts/s33_ablations.sbatch

  tabpfn needs TABPFN_TOKEN only when a TabPFN model is constructed.
  S3.3 never does; set it before S3.4 or a Stage 2 re-run.
MSG
echo "  (ENVPATH = $ENV_PATH)"
