# Resolve where this project's conda env lives. Sourced by make_env.sh,
# check_env.sh and _preamble.inc so the three cannot disagree.
#
# Sets THERMO_ROOT and THERMO_ENV_PATH. Needs THERMO_ROOT or a sensible $PWD.
#
# The first version of this hardcoded /work/$USER, which is wrong here: HCC
# lays out /work/<group>/<user>, so on this account the repo is at
# /work/ock/hoon/thermo-tfm and /work/hoon/ does not exist. Deriving the
# location from the repo itself needs no knowledge of the group name and
# lands in whatever filesystem the checkout is already on -- which is the
# right one by construction, because the user put it there.

THERMO_ROOT="${THERMO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"

if [ -n "${THERMO_ENV:-}" ]; then
  THERMO_ENV_PATH="$THERMO_ENV"
elif [ -n "${WORK:-}" ]; then
  THERMO_ENV_PATH="$WORK/envs/thermo-tfm"
elif [ -d "$(dirname "$THERMO_ROOT")" ]; then
  THERMO_ENV_PATH="$(dirname "$THERMO_ROOT")/envs/thermo-tfm"
else
  THERMO_ENV_PATH="$HOME/envs/thermo-tfm"
fi
