# Build the conda environment this repo needs. SOURCE this, do not run it:
#
#   source scripts/make_env.sh              # create or update, then activate
#   source scripts/make_env.sh --dry-run    # print the plan, touch nothing
#
# `bash scripts/make_env.sh` also works but cannot leave the env active in
# your shell -- a script run that way is a subshell and its `conda activate`
# dies with it. That is exactly how the first attempt here ended up running
# pytest under the system Python 3.9 and seeing 19 missing modules, so the
# script now detects which way it was started and says the right thing.
#
# Run on a LOGIN node: it downloads several GB and compute nodes have no
# network. Idempotent -- re-running updates an existing env.
#
#   THERMO_ENV   where to build   (default: see scripts/_env_path.inc)
#   PYVER        python version   (default 3.11, matching the dev machine)
#
# TWO NOTES, BOTH DELIBERATE:
#  * `tabpfn` needs a licence acceptance and TABPFN_TOKEN only when a model is
#    *instantiated* and weights are fetched -- never to install. S3.3 never
#    constructs one; deal with the token before S3.4.
#  * pyproject documents an OpenMP workaround for xgboost. That is an Apple
#    Silicon problem; on Linux the pip wheel is fine. Do not copy it here.

_sourced=0
(return 0 2>/dev/null) && _sourced=1

if [ "$_sourced" = 1 ]; then
  _this="${BASH_SOURCE[0]}"
else
  _this="$0"
fi
source "$(cd "$(dirname "$_this")" && pwd)/_env_path.inc"

_dry=0
[ "${1:-}" = "--dry-run" ] && _dry=1
PYVER="${PYVER:-3.11}"

_die () { echo "ERROR: $*" >&2; if [ "$_sourced" = 1 ]; then return 1; else exit 1; fi; }
_run () {
  if [ "$_dry" = 1 ]; then echo "  [dry-run] $*"; return 0; fi
  echo "  + $*"; "$@" || { _die "command failed: $*"; return 1; }
}

echo "=== thermo-tfm environment ==="
echo "  repo        $THERMO_ROOT"
echo "  env path    $THERMO_ENV_PATH"
echo "  python      $PYVER"
echo "  extras      frozen, pretrain, dev"
echo "  started by  $([ "$_sourced" = 1 ] && echo 'source (env will stay active)' || echo 'bash (env will NOT stay active)')"
echo

[ -f "$THERMO_ROOT/pyproject.toml" ] || _die "no pyproject.toml at $THERMO_ROOT; run from the repo root or set THERMO_ROOT"
command -v conda >/dev/null 2>&1 || _die "conda not on PATH -- run 'module load anaconda' first"

eval "$(conda shell.bash hook)" || _die "could not initialise conda"

if [ -d "$THERMO_ENV_PATH" ]; then
  echo "  env exists -- updating in place"
else
  _run conda create -y -p "$THERMO_ENV_PATH" "python=$PYVER" || return 1 2>/dev/null || exit 1
fi
_run conda activate "$THERMO_ENV_PATH" || return 1 2>/dev/null || exit 1
_run python -m pip install --upgrade pip
# Everything from pyproject, so there is no second dependency list to drift.
_run python -m pip install -e "$THERMO_ROOT[frozen,pretrain,dev]"

if [ "$_dry" = 1 ]; then
  echo; echo "dry run complete; nothing was changed."
else
  echo
  echo "=== verifying ==="
  # An install that "succeeded" but cannot import is the silent failure this
  # catches. Also assert the interpreter really came from the env.
  python - "$THERMO_ENV_PATH" <<'PY'
import importlib.metadata as md
import sys

import thermotfm, torch  # noqa: F401

env = sys.argv[1]
print(f"  python        {sys.executable}")
print(f"  version       {sys.version.split()[0]}")
print(f"  from env      {sys.executable.startswith(env)}")
assert sys.executable.startswith(env), "interpreter is not from the env"
for p in ("torch", "numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "rdkit",
          "thermo", "chemicals", "schedulefree", "tabpfn", "tabicl", "causilo",
          "tabdpt", "xgboost", "wandb", "transformers", "pytest"):
    try:
        print(f"  {p:14s} {md.version(p)}")
    except Exception:
        print(f"  {p:14s} MISSING")
print(f"  cuda available {torch.cuda.is_available()}")
PY
fi

echo
echo "=== next ==="
if [ "$_sourced" = 1 ]; then
  echo "  the env is active in this shell. Continue with:"
else
  echo "  THIS SHELL HAS NO ENV ACTIVE -- you ran it with bash, not source."
  echo "  Either re-run as 'source scripts/make_env.sh', or paste this line:"
  echo
  echo "      conda activate $THERMO_ENV_PATH"
  echo
fi
echo "  bash scripts/check_env.sh"
echo "  python -m pytest tests/ -q                       # expect 420 passed, 1 skipped"
echo "  sbatch --array=0 scripts/s33_ablations.sbatch    # ONE task first"
unset _sourced _this _dry
