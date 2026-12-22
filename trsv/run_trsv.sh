#!/usr/bin/env bash
#
# run_trsv.sh — compile + run one triangular-solve test on the CS-3 (appliance mode).
#
# Usage: ./run_trsv.sh S [compile_trsv.py flags...]
#   ./run_trsv.sh 32  --preset small                 # ~120k nodes, quick smoke test
#   ./run_trsv.sh 128 --preset medium                # ~1M nodes / ~11M edges
#   ./run_trsv.sh 256 --preset large                 # ~3M nodes / ~34M edges
#   ./run_trsv.sh 755 --preset chr21 --chunk 1024    # chr21-sized synthetic, full square grid
#   ./run_trsv.sh 755 --file $DATA/chr21_adj.npz     # real GRG adjacency (CSR .npz)
#   ./run_trsv.sh 8   --preset tiny --sim            # appliance simulator
#   ./run_trsv.sh 8   --preset tiny --local          # local SDK container (Perlmutter: source sdk_tools/env.sh first)
#
# Appliance: needs the SDK client venv activated (cerebras_sdk 2.10.0). Use tmux for the big ones.
# Local: needs `cslc` and `cs_python` on PATH (or $CSLC / $CS_PYTHON), host python with numpy+scipy.
# TRSV_SOLVES=10 ./run_trsv.sh ...   also times 10 repeated (x H2D, solve, y D2H) rounds (Experiment 2).
# TRSV_WORK=<dir>: compile output + artifact_path.json go there (default: this dir), so several sizes
#                  can wait in the compile queue at once; use absolute --file/--cutoffs paths with it.
set -e -o pipefail
if [[ -z "$1" || "$1" == "-h" || "$1" == "--help" ]]; then
  sed -n '3,16p' "$0"; exit 0
fi
S=$1; shift
SD=$(cd "$(dirname "$0")" && pwd)
mkdir -p "${TRSV_WORK:-$SD}" && cd "${TRSV_WORK:-$SD}"
LOCAL=0; NAME=out
for ((i=1; i<=$#; i++)); do
  [[ "${!i}" == "--local" ]] && LOCAL=1
  [[ "${!i}" == "--name" ]] && { j=$((i+1)); NAME="${!j}"; }
done
# Same log capture as testing/run_grg_matrix.sh: everything the launcher prints
# (the worker's stdout comes back through launcher.run(), or inside its error)
# is tee'd to $LOGS/trsv_<stamp>.log.
LOGDIR="${LOGS:-$HOME/kakuro/logs}"; mkdir -p "$LOGDIR"
LOG="$LOGDIR/trsv_S${S}${TRSV_TAG:+_$TRSV_TAG}_$(date +%Y%m%d_%H%M%S).log"
echo "logging to $LOG"
{
  echo "== compile: S=$S $*"
  echo "== work dir: $(pwd)"
  python3 "$SD/compile_trsv.py" --S "$S" "$@"
  if (( LOCAL )); then
    CSP=${CS_PYTHON:-cs_python}
    echo "== run (local simulator via $CSP)"
    $CSP "$SD/run_trsv_test.py" --name "$NAME" ${TRSV_SOLVES:+--solves $TRSV_SOLVES}
  else
    echo "== launch"
    python3 "$SD/launch_trsv.py" ${TRSV_SOLVES:+--solves $TRSV_SOLVES}
  fi
} 2>&1 | tee "$LOG"
