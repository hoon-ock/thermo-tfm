#!/bin/bash
# Say where we are. Run this first whenever anything looks wrong.
#
#   bash scripts/check_env.sh
#
# Exists because a missing activation surfaced as 19 pytest import errors
# rather than one usable message. Paste this output and the cause is visible
# instead of inferred.
set -o pipefail
cd "${THERMO_ROOT:-$PWD}" 2>/dev/null || true
source "$(dirname "${BASH_SOURCE[0]}")/_env_path.inc"

ok ()   { printf '  \033[32m OK \033[0m %s\n' "$*"; }
bad ()  { printf '  \033[31mFAIL\033[0m %s\n' "$*"; }
note () { printf '       %s\n' "$*"; }

echo "=== thermo-tfm environment check ==="
note "repo          $THERMO_ROOT"
note "env expected  $THERMO_ENV_PATH"
[ -n "${WORK:-}" ] && note "\$WORK         $WORK" || note "\$WORK         (unset)"
echo

if [ -f "$THERMO_ROOT/pyproject.toml" ]; then ok "repo root looks right"
else bad "no pyproject.toml at $THERMO_ROOT -- run from the repo root"; fi

if [ -d "$THERMO_ENV_PATH" ]; then
  ok "env directory exists"
  [ -x "$THERMO_ENV_PATH/bin/python" ] && ok "env has a python" \
    || bad "env directory exists but has no bin/python -- a failed create; re-run make_env.sh"
else
  bad "no env at $THERMO_ENV_PATH"
  note "build it with:  source scripts/make_env.sh"
fi
echo

PY="$(command -v python || true)"
if [ -z "$PY" ]; then bad "no python on PATH (module load anaconda?)"; else
  note "python        $PY"
  note "version       $(python -V 2>&1)"
  case "$PY" in
    "$THERMO_ENV_PATH"/*) ok "python comes from the project env" ;;
    *) bad "python is NOT from the project env"
       note "this is the failure that looks like 19 missing modules."
       note "fix:  conda activate $THERMO_ENV_PATH" ;;
  esac
fi
echo

python - <<'PY' 2>/dev/null || echo "  FAIL thermotfm/torch do not import in this interpreter"
import importlib.metadata as md
import thermotfm, torch  # noqa: F401
print("   OK  thermotfm and torch import")
for p in ("torch", "numpy", "pandas", "pyarrow", "rdkit", "thermo",
          "schedulefree", "tabicl", "xgboost", "pytest"):
    try:
        print(f"       {p:14s} {md.version(p)}")
    except Exception:
        print(f"       {p:14s} MISSING")
PY
echo
NPROC="$(ulimit -Su 2>/dev/null || echo '?')"
note "nproc limit   $NPROC (per-user threads, RLIMIT_NPROC)"
echo

echo "=== next ==="
echo "  source scripts/make_env.sh      # only if pyproject.toml changed (source, not bash)"
echo
echo "  # The thread caps are NOT optional on a login node. Without them pyarrow"
echo "  # and torch size their pools from the machine, blow past the per-user"
echo "  # thread cap reported above, and die as 'Failed to launch worker thread'"
echo "  # or SIGFPE -- which reads as broken code rather than as a limit, and is"
echo "  # load-dependent, so one file can pass alone and fail in the full run."
echo "  # Jobs get these caps from scripts/_preamble.inc; a shell does not."
echo "  OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 \\"
echo "    python -m pytest tests/ -q    # ~580 tests, 5 skipped; what matters is 0 failed"
