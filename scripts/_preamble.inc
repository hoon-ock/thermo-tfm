# Sourced by every SLURM job here, immediately after the #SBATCH block.
# Not executable. Modelled on the fc_group_release preamble, which exists
# because a SLURM job's $0 is a spooled copy: BASH_SOURCE cannot locate the
# repo, SLURM_SUBMIT_DIR can, and THERMO_ROOT overrides it for a manual run.

set -o pipefail

module load anaconda

# Default to the on-/work env scripts/make_env.sh builds, since a full env is
# several GB and a home quota is where that fails confusingly. Fall back to a
# plain name so an existing named env still works, and let THERMO_ENV override
# either way -- `conda activate` accepts a path or a name.
if [ -n "${THERMO_ENV:-}" ]; then
  _env="$THERMO_ENV"
elif [ -d "/work/$USER/envs/thermo-tfm" ]; then
  _env="/work/$USER/envs/thermo-tfm"
else
  _env="thermo-tfm-frozen"
fi
conda activate "$_env" || {
  echo "ERROR: could not activate conda env '$_env'."
  echo "       Build it on a LOGIN node (compute nodes have no network):"
  echo "           bash scripts/make_env.sh"
  echo "       Or point THERMO_ENV at an existing env."
  exit 1; }

ROOT="${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
[ -f "$ROOT/pyproject.toml" ] || {
  echo "ERROR: $ROOT is not the repository root (no pyproject.toml)."
  echo "       Submit from the root, or set THERMO_ROOT=/path/to/repo."
  exit 1; }
cd "$ROOT" || exit 1

python -c "import thermotfm, torch, numpy" || {
  echo "ERROR: thermotfm not importable in this env (python=$(command -v python))"
  exit 1; }

# Compute nodes cap per-user threads (RLIMIT_NPROC) and OpenBLAS blows past
# it. Load-bearing, not decoration -- the same note the reference scripts
# carry. torch gets the cores instead, via --cpus-per-task.
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"

# Outputs go to scratch, never home: checkpoints across 18 tasks exceed a
# typical home quota, and the failure mode is a job dying at 90% with a
# confusing error. THERMO_RESULTS is read by the experiment scripts.
export THERMO_RESULTS="${THERMO_RESULTS:-/work/$USER/thermo-tfm/results}"
mkdir -p "$THERMO_RESULTS" || exit 1

check_array_size () {  # expected
  local want="$1" have
  have=$(( ${SLURM_ARRAY_TASK_MAX:-0} - ${SLURM_ARRAY_TASK_MIN:-0} + 1 ))
  [ -z "${SLURM_ARRAY_TASK_MAX:-}" ] && return 0
  [ "$have" -eq "$want" ] && return 0
  echo "ERROR: this sweep is $want tasks, but '#SBATCH --array' declares $have."
  echo "       Update the --array line and the check together."
  return 1
}
