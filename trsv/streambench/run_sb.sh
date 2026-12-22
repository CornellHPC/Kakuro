#!/usr/bin/env bash
# run_sb.sh — streambench on the Neocortex usernode: appliance-simulator smoke test (8x8), then, only if it
# passes, the 755x755 / 16-channel hardware run. Both compiles are SDK 2.10 appliance jobs (MEMCPY_IDS=1).
#   tmux new -s sb 'bash $REPO/trsv/streambench/run_sb.sh'
# Env: SB_SIM_TESTS / SB_HW_TESTS (run_sb.py --tests; default smoke / default), SB_WORK (default $WORK/sb), SB_REPS (5), SB_HW_ONLY=1 skips the simulator.
set -u -o pipefail
source "${SDK_VENV:-$HOME/sdk_venv}/bin/activate"
SD=$(cd "$(dirname "$0")" && pwd)
WORK=${SB_WORK:-${WORK:-$HOME/kakuro/work}/sb}
LOGDIR="${LOGS:-$HOME/kakuro/logs}"; mkdir -p "$LOGDIR" "$WORK"
STAMP=$(date +%Y%m%d_%H%M%S)
if [[ ${SB_HW_ONLY:-0} != 1 ]]; then
  LOG=$LOGDIR/streambench_sim8_$STAMP.log
  echo "sim smoke -> $LOG"
  mkdir -p "$WORK/sim8" && cd "$WORK/sim8"
  { python3 "$SD/compile_sb.py" --W 8 --H 8 --N 64 --channels 1 --sim &&
    python3 "$SD/launch_sb.py" --tests "${SB_SIM_TESTS:-smoke}" --reps 2; } > "$LOG" 2>&1
  echo "sim exit=$? $(date -u +%FT%TZ)"
  grep -h -E "^RESULT_SB|MISMATCH|STAT |streambench (PASS|FAIL)|error|Error" "$LOG" | head -60
  grep -q "streambench PASS" "$LOG" || { echo "simulator did not pass: no hardware run"; exit 1; }
fi
LOG=$LOGDIR/streambench_hw755_ch16_$STAMP.log
echo "hardware -> $LOG"
mkdir -p "$WORK/hw755" && cd "$WORK/hw755"
{ python3 "$SD/compile_sb.py" --W 755 --H 755 --N 2304 --channels 16 &&
  timeout 3h python3 "$SD/launch_sb.py" --tests "${SB_HW_TESTS:-default}" --reps "${SB_REPS:-5}"; } > "$LOG" 2>&1
echo "hw exit=$? $(date -u +%FT%TZ)"
grep -h -E "^RESULT_SB|MISMATCH|STAT |empty launch|streambench (PASS|FAIL)" "$LOG"
