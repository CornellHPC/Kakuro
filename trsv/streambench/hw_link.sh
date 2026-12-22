#!/usr/bin/env bash
# hw_link.sh — the link tests (run_sb.py --tests link,pipe) on the CS-3, one job per channel count, with LOCAL
# builds: the SDK container on the usernode compiles for the full wafer in under a minute, so no compile job and no
# coordinator queue. Each launch runs under launch_wd.sh.
#   tmux new -s sblink 'CSLC=/path/to/cslc bash trsv/streambench/hw_link.sh'
# Env: CSLC (SDK container cslc wrapper; required), SB_WORK (default $WORK/sb), SB_CH ("16 8"),
#      SB_TESTS ("link,pipe"), SB_REPS (5), SB_WD (watchdog seconds per job incl. queue wait, 3600), SB_N (2304)
#      SB_W (kernel width, 755), SB_WBUF / SB_EBUF (cslc buffer columns; they need SB_W <= 755 - both), SB_TAG
#      SB_BANDS ("h0,h1,..." channel band heights for compile_sb.py --bands; more than 16 channels: cslc_x)
set -u -o pipefail
source "${SDK_VENV:-$HOME/sdk_venv}/bin/activate"
SD=$(cd "$(dirname "$0")" && pwd)
: "${CSLC:?set CSLC to the SDK container cslc wrapper}"
export CSLC
WORK=${SB_WORK:-${WORK:-$HOME/kakuro/work}/sb}
LOGDIR="${LOGS:-$HOME/kakuro/logs}"; mkdir -p "$LOGDIR" "$WORK"
for ch in ${SB_CH:-16 8}; do
  tag=hw${SB_W:-755}_ch$ch${SB_TAG:+_$SB_TAG}
  d=$WORK/$tag; mkdir -p "$d"; cd "$d" || exit 1
  LOG=$LOGDIR/streambench_${tag}_$(date +%Y%m%d_%H%M%S).log
  echo "ch $ch -> $LOG"
  rm -rf out artifact_path.json cs_*.tar.gz
  { python3 "$SD/compile_sb.py" --W "${SB_W:-755}" --H 755 --N "${SB_N:-2304}" --channels "$ch" --local-hw --memcpy-ids 1 \
           --west-buf "${SB_WBUF:-0}" --east-buf "${SB_EBUF:-0}" ${SB_BANDS:+--bands "$SB_BANDS"} &&
    python3 "$SD/../sdk_tools/package_artifact.py" --work . --src "$SD" &&
    bash "$SD/../launch_wd.sh" "${SB_WD:-3600}" python3 "$SD/launch_sb.py" --tests "${SB_TESTS:-link,pipe}" \
         --reps "${SB_REPS:-5}"; } > "$LOG" 2>&1
  echo "ch $ch exit=$? $(date -u +%FT%TZ)"
  grep -h -E "^RESULT_|MISMATCH|STAT |WATCHDOG|empty launch|channel bands|streambench (PASS|FAIL)|Traceback|Error" "$LOG" | cut -c1-220
done
