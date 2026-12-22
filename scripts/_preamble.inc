# Sourced by every SLURM job here, immediately after the #SBATCH block.
# Not executable. A SLURM job's $0 is a spooled copy, so BASH_SOURCE cannot
# locate the repo; SLURM_SUBMIT_DIR can, and THERMO_ROOT overrides it.

set -o pipefail

module load anaconda

source "${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/_env_path.inc"

[ -f "$THERMO_ROOT/pyproject.toml" ] || {
  echo "ERROR: $THERMO_ROOT is not the repository root (no pyproject.toml)."
  echo "       Submit from the root, or set THERMO_ROOT=/path/to/repo."
  exit 1; }
cd "$THERMO_ROOT" || exit 1

eval "$(conda shell.bash hook)" || exit 1
conda activate "$THERMO_ENV_PATH" || {
  echo "ERROR: could not activate the env at $THERMO_ENV_PATH"
  echo "       Build it on a LOGIN node (compute nodes have no network):"
  echo "           source scripts/make_env.sh"
  echo "       Then:  bash scripts/check_env.sh"
  exit 1; }

# Assert the interpreter is really the env's. `conda activate` can land in
# base without failing, and the job would then die many import errors later
# instead of here with a usable message -- which is precisely how the first
# attempt at this surfaced, as 19 pytest collection errors under the system
# Python 3.9.
_py="$(command -v python)"
case "$_py" in
  "$THERMO_ENV_PATH"/*) : ;;
  *) echo "ERROR: python is $_py, which is not under $THERMO_ENV_PATH."
     echo "       The env did not activate. Run: bash scripts/check_env.sh"
     exit 1 ;;
esac
python -c 'import sys; assert sys.version_info[:2] >= (3, 10), sys.version' || {
  echo "ERROR: python $(python -V 2>&1) is older than this project supports."
  exit 1; }
# This checkout's code, whatever the env was installed from. The env holds an
# *editable* install, which points at one checkout by path; a job submitted
# from a second clone would otherwise import the first clone's code without a
# word, and write results nobody can attribute.
export PYTHONPATH="$THERMO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
python -c "import thermotfm, torch" || {
  echo "ERROR: thermotfm/torch not importable from $_py"
  echo "       Re-run: source scripts/make_env.sh"
  exit 1; }
python - "$THERMO_ROOT" <<'PYROOT' || exit 1
import pathlib, sys, thermotfm
root = pathlib.Path(sys.argv[1]).resolve()
here = pathlib.Path(thermotfm.__file__).resolve()
if root not in here.parents:
    sys.exit(f"ERROR: thermotfm is imported from {here}, not from {root}/src.")
print(f"  code: {root}")
PYROOT

# Compute nodes cap per-user threads (RLIMIT_NPROC) and OpenBLAS blows past
# it, so numpy's backend stays at one thread. That part is load-bearing.
#
# MKL is NOT capped, and that is a correction. These caps were copied from a
# numpy-heavy inference job, where throttling every BLAS was right. torch on
# Linux ships linked against MKL, so MKL_NUM_THREADS=1 throttled the training
# matmuls to a single thread -- and it was invisible on the dev machine,
# whose torch is built against Accelerate (BLAS_INFO=accelerate) and ignores
# the variable entirely. The S3.3 array hitting its 6 h limit is the symptom.
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

# Self-report, so a slow node says so in its own log instead of being
# inferred from a wall-clock timeout three hours later.
python - <<'PYDIAG'
import time

import torch

x = torch.randn(2048, 2048)
torch.mm(x, x)                       # warm up
t0 = time.perf_counter()
for _ in range(5):
    torch.mm(x, x)
dt = (time.perf_counter() - t0) / 5
print(f"  threads: torch={torch.get_num_threads()} interop={torch.get_num_interop_threads()}")
print(f"  2048^2 matmul: {dt*1e3:.0f} ms  ({2*2048**3/dt/1e9:.1f} GFLOP/s)")
PYDIAG

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"

# Results go to the repo's own results/, which is gitignored. No special
# scratch path: the checkout is expected to live on /work already, and the
# earlier /work/$USER default was simply wrong for this cluster's
# /work/<group>/<user> layout.
export THERMO_RESULTS="${THERMO_RESULTS:-$THERMO_ROOT/results}"
mkdir -p "$THERMO_RESULTS" || exit 1

# The released TabICL checkpoint is ~1.4 GB and HuggingFace caches to
# $HOME/.cache by default. S3.1 never hit this because the dev machine
# already had it; on a cluster it downloads into a home quota. Park it beside
# the env instead, so every stage shares one copy.
export HF_HOME="${HF_HOME:-$(dirname "$THERMO_ENV_PATH")/hf_cache}"
mkdir -p "$HF_HOME" || exit 1

# Every submitted index must address a cell that exists. A *subset* is fine
# and common -- rerunning the six cells a bug cost should not mean resubmitting
# all fifty-four -- so what this refuses is an index with nothing behind it,
# not a range narrower than the sweep.
check_array_size () {  # expected
  local want="$1" have
  [ -z "${SLURM_ARRAY_TASK_MAX:-}" ] && return 0
  if [ "$SLURM_ARRAY_TASK_MAX" -ge "$want" ]; then
    echo "ERROR: this sweep has $want cells (indices 0-$(( want - 1 ))), but"
    echo "       the array reaches $SLURM_ARRAY_TASK_MAX. Those tasks address"
    echo "       nothing. Update the --array line and the cell lists together."
    return 1
  fi
  have=$(( SLURM_ARRAY_TASK_MAX - SLURM_ARRAY_TASK_MIN + 1 ))
  if [ "$have" -ne "$want" ]; then
    echo "NOTE: running $have of $want cells (indices" \
         "$SLURM_ARRAY_TASK_MIN-$SLURM_ARRAY_TASK_MAX)."
  fi
  return 0
}
