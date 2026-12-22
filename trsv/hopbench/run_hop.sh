#!/usr/bin/env bash
# run_hop.sh — compile + launch the hop benchmark, log to $LOGS/hop_<stamp>.log
# Usage: ./run_hop.sh [--sim|--local] [--W 32] [--nmax 256] [-- launch args e.g. --ns 1 --reps 1]
#   --local: local cslc + cs_python (SDK container, e.g. Perlmutter) instead of appliance jobs
set -e -o pipefail
cd "$(dirname "$0")"
COMPILE_ARGS=(); LAUNCH_ARGS=(); LOCAL=0
while [[ $# -gt 0 ]]; do
  if [[ "$1" == "--" ]]; then shift; LAUNCH_ARGS=("$@"); break; fi
  [[ "$1" == "--local" ]] && LOCAL=1
  COMPILE_ARGS+=("$1"); shift
done
LOGDIR="${LOGS:-$HOME/kakuro/logs}"; mkdir -p "$LOGDIR"
LOG="$LOGDIR/hop_$(date +%Y%m%d_%H%M%S).log"
echo "logging to $LOG"
{
  python3 compile_hop.py "${COMPILE_ARGS[@]}"
  if (( LOCAL )); then
    W=$(python3 -c "import json; print(json.load(open('artifact_path.json'))['W'])")
    KS=$(python3 -c "W=$W; print(','.join(str(k) for k in sorted({*(2**i for i in range(20) if 2**i < W), W-1})))")
    ${CS_PYTHON:-cs_python} run_hop.py --name out --ks "$KS" "${LAUNCH_ARGS[@]}"
  else
    python3 launch_hop.py "${LAUNCH_ARGS[@]}"
  fi
} 2>&1 | tee "$LOG"
