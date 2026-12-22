#!/usr/bin/env bash
# run_io.sh — memcpy bandwidth vs channels. Usage: ./run_io.sh [--sim|--local] [W H N] [channels list]
#   ./run_io.sh                        # hardware: 64x64, N=4096, channels 1 4 8 16
#   ./run_io.sh --sim 8 8 1024 1       # appliance simulator smoke test
#   ./run_io.sh --local 8 8 1024 1 4   # Perlmutter SDK container (source ../sdk_tools/env.sh)
# Simulator GB/s are not hardware numbers (the simulator models the fabric, not the host link).
# Env: IOWORK=<dir>  compile output + artifact_path.json go there (default: this dir), so several
#                    runs can wait in the compile queue at once;  REPS=<n> (default 5).
set -e -o pipefail
SD=$(cd "$(dirname "$0")" && pwd)
mkdir -p "${IOWORK:-$SD}" && cd "${IOWORK:-$SD}"
SIM=""; if [[ "$1" == "--sim" || "$1" == "--local" ]]; then SIM="$1"; shift; fi
W=${1:-64}; H=${2:-64}; N=${3:-4096}; shift 3 2>/dev/null || true
CH=("$@"); [[ ${#CH[@]} -eq 0 ]] && CH=(1 4 8 16)
LOGDIR="${LOGS:-$HOME/kakuro/logs}"; mkdir -p "$LOGDIR"
LOG="$LOGDIR/iobench_${W}x${H}_N${N}_ch$(IFS=-; echo "${CH[*]}")_$(date +%Y%m%d_%H%M%S).log"
echo "logging to $LOG"
for c in "${CH[@]}"; do
  if (( c > H )); then echo "skip channels=$c > H=$H"; continue; fi
  {
    echo "=== channels=$c"
    python3 "$SD/compile_io.py" --W "$W" --H "$H" --N "$N" --channels "$c" $SIM
    python3 "$SD/launch_io.py" --reps "${REPS:-5}" --try16
  } 2>&1 | tee -a "$LOG"
done
grep -h "^RESULT," "$LOG"
