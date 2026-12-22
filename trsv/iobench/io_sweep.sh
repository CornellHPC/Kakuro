#!/usr/bin/env bash
# io_sweep.sh — iobench over many (grid, channels) configurations. Each configuration runs
# run_io.sh in its own work dir, PAR at a time, so several compile jobs can wait in the
# appliance queue together and run in the same healthy window of the coordinator node.
#
#   ./io_sweep.sh                                   # hardware sweep below (N=2048, REPS=3, PAR=4)
#   MODE=--local IOCONFIGS="8 8 1;8 8 4" N=256 PAR=2 ./io_sweep.sh     # Perlmutter simulator check
#
# Default configurations (W H channels), large grids first:
#   755x1170 = full usable wafer (the SpMV grid), 755x755 = largest trsv grid: channels 1 4 8 16
#   512x512, 320x320, 128x128: channels 1 and 16 (bandwidth vs grid size)
# N=2048 u32 words/PE keeps N*W*H < 2^31 even at 755x1170 (memcpy element limit: N <= 2431 there).
# Logs: one $LOGS/iobench_*.log per configuration (run_io.sh) plus <IOROOT>/<cfg>.out.
set -u -o pipefail
SD=$(cd "$(dirname "$0")" && pwd)
export N=${N:-2048} REPS=${REPS:-3} MODE=${MODE:-}
PAR=${PAR:-4}
DEFAULT="755 1170 16;755 755 16;755 1170 1;755 755 1;755 1170 8;755 755 8;755 1170 4;755 755 4;\
512 512 16;320 320 16;128 128 16;512 512 1;320 320 1;128 128 1"
IOCONFIGS=${IOCONFIGS:-$DEFAULT}
export IOROOT=${IOROOT:-$SD/sweep_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$IOROOT"
echo "io_sweep: N=$N REPS=$REPS PAR=$PAR MODE=${MODE:-hardware} work dirs under $IOROOT"
echo "configs (W H channels): $IOCONFIGS"

run_one() {
  local W H C tag
  read -r W H C <<< "$1"
  tag="${W}x${H}_ch${C}"
  echo "start $tag $(date -u +%H:%M:%S)"
  IOWORK="$IOROOT/$tag" "$SD/run_io.sh" $MODE "$W" "$H" "$N" "$C" > "$IOROOT/$tag.out" 2>&1
  echo "done  $tag exit=$? $(date -u +%H:%M:%S)"
}
export -f run_one
export SD

tr ';' '\n' <<< "$IOCONFIGS" | sed '/^ *$/d' | xargs -P "$PAR" -I{} bash -c 'run_one "{}"'
echo "=== RESULT lines"
grep -h "^RESULT" "$IOROOT"/*.out | awk '!seen[$0]++' || echo "no RESULT lines (see $IOROOT/*.out)"
echo "=== failures"
grep -l -E "Traceback|error:|FAIL|MISMATCH" "$IOROOT"/*.out || echo "none"
