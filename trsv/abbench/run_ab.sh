#!/usr/bin/env bash
#
# run_ab.sh — Experiment 2b: memcpy time for A (solve tables) and b (x) at real sizes,
# swept over channel counts (one compile each). Logs to $LOGS/abbench_<stamp>.log.
#
# Usage: ./run_ab.sh S "<channels>" [compile_ab.py matrix flags...]
#   ./run_ab.sh 8   "1"       --preset tiny --sim
#   ./run_ab.sh 320 "1 8 16"  --preset chr21 --chunk 2048
#   ./run_ab.sh 755 "8 16"    --file ../chr1.merged.igd.final_A.npz --cutoffs ../chr1.merged.igd.final_cutoffs.npy --chunk 2048
set -e -o pipefail
S=$1; CH=$2; shift 2
cd "$(dirname "$0")"
LOGDIR="${LOGS:-$HOME/kakuro/logs}"; mkdir -p "$LOGDIR"
LOG="$LOGDIR/abbench_S${S}_$(date +%Y%m%d_%H%M%S).log"
echo "logging to $LOG"
for c in $CH; do
  {
    echo "=== channels=$c"
    python3 compile_ab.py --S "$S" --channels "$c" "$@"
    python3 launch_ab.py --reps 3
  } 2>&1 | tee -a "$LOG"
done
grep -h "^RESULT_AB," "$LOG"
