#!/usr/bin/env bash
#
# run_dld.sh — compile + run one DLD solve. Same flow and logging as ../run_trsv.sh.
#
# Usage: ./run_dld.sh S [compile_dld.py flags...]
#   ./run_dld.sh 8  --preset tiny --local                  # Perlmutter SDK container (source ../sdk_tools/env.sh)
#   ./run_dld.sh 8  --preset tiny --val-seed 1 --local     # non-binary values
#   ./run_dld.sh 8  --general lap2d:30 --local             # general sparse factor
#   ./run_dld.sh 32 --preset small                         # appliance (needs the SDK client venv)
# DLD_SOLVES=10 adds repeated (x H2D, solve, y D2H) timing; DLD_BARRIER=1 the pre-launch barrier;
# DLD_EMULATE=1 compares with the host emulator bit for bit (small grids, local runs only).
# DLD_IO=nb|block|legacy: the per-solve calls (default nb: queued nonblocking); DLD_BATCH=K: solves queued per wait;
# DLD_MODES='nb:1,nb:3,block,bar,legacy': several sequences in one run, interleaved.
# DLD_WORK=<dir>: compile output + artifact_path.json go there (default: this dir).
set -e -o pipefail
if [[ -z "$1" || "$1" == "-h" || "$1" == "--help" ]]; then sed -n '3,14p' "$0"; exit 0; fi
S=$1; shift
SD=$(cd "$(dirname "$0")" && pwd)
mkdir -p "${DLD_WORK:-$SD}" && cd "${DLD_WORK:-$SD}"
LOCAL=0; NAME=out
for ((i=1; i<=$#; i++)); do
  [[ "${!i}" == "--local" ]] && LOCAL=1
  [[ "${!i}" == "--name" ]] && { j=$((i+1)); NAME="${!j}"; }
done
EXTRA=(); [[ -n ${DLD_SOLVES:-} ]] && EXTRA+=(--solves "$DLD_SOLVES"); [[ ${DLD_BARRIER:-0} == 1 ]] && EXTRA+=(--barrier)
[[ ${DLD_EMULATE:-0} == 1 ]] && EXTRA+=(--emulate)
[[ -n ${DLD_IO:-} ]] && EXTRA+=(--io "$DLD_IO"); [[ -n ${DLD_BATCH:-} ]] && EXTRA+=(--batch "$DLD_BATCH")
[[ -n ${DLD_MODES:-} ]] && EXTRA+=(--modes "$DLD_MODES")
# DLD_ARGS: more driver / launcher options, split on spaces (e.g. "--prof-cp")
[[ -n ${DLD_ARGS:-} ]] && read -r -a _da <<< "$DLD_ARGS" && EXTRA+=("${_da[@]}")
LOGDIR="${LOGS:-$HOME/kakuro/logs}"; mkdir -p "$LOGDIR"
LOG="$LOGDIR/dld_S${S}${DLD_TAG:+_$DLD_TAG}_$(date +%Y%m%d_%H%M%S).log"
echo "logging to $LOG"
{
  echo "== compile: S=$S $*"
  echo "== work dir: $(pwd)"
  python3 "$SD/compile_dld.py" --S "$S" "$@"
  if (( LOCAL )); then
    echo "== run (local simulator via ${CS_PYTHON:-cs_python})"
    ${CS_PYTHON:-cs_python} "$SD/run_dld_test.py" --name "$NAME" ${EXTRA[@]+"${EXTRA[@]}"}
  else
    echo "== launch"
    python3 "$SD/launch_dld.py" ${EXTRA[@]+"${EXTRA[@]}"}
  fi
} 2>&1 | tee "$LOG"
