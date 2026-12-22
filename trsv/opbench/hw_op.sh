#!/usr/bin/env bash
# hw_op.sh — opbench on the CS-3 from a LOCAL build (the SDK container on the usernode: no compile job), one execute
# job under launch_wd.sh; OP_SIM=1 runs the same modes on the container's simulator instead (no job).
#   CSLC=/path/to/cslc OP_MODES=45,40,41,42,43,44,46 OP_NS=256,1024 OP_MS=32,128,512 bash hw_op.sh
# Env: CSLC (required), CS_PYTHON (OP_SIM=1), OP_WORK (default $WORK/opbench), OP_TAG, OP_REPS (3),
#      OP_WD (watchdog incl. queue wait, 7200 s), OP_WD_RUN (limit from the job's start, 900 s)
set -u -o pipefail
source "${SDK_VENV:-$HOME/sdk_venv}/bin/activate"
SD=$(cd "$(dirname "$0")" && pwd)
: "${CSLC:?set CSLC to the SDK container cslc wrapper}"
export CSLC
MODES=${OP_MODES:-45,40,41,42,43,44,46}
NS=${OP_NS:-256,1024}
MS=${OP_MS:-32,128,512}
REPS=${OP_REPS:-3}
SLOW=${OP_SLOW:-4}
tag=op${OP_SIM:+_sim}${OP_TAG:+_$OP_TAG}
WORK=${OP_WORK:-${WORK:-$HOME/kakuro/work}/opbench}/$tag
LOGDIR="${LOGS:-$HOME/kakuro/logs}"; mkdir -p "$LOGDIR" "$WORK"
cd "$WORK" || exit 1
LOG=$LOGDIR/opbench_${tag}_$(date +%Y%m%d_%H%M%S).log
echo "$tag -> $LOG"
rm -rf out artifact_path.json cs_*.tar.gz
{
  echo "hw_op.sh: modes $MODES ns $NS ms $MS reps $REPS slow $SLOW  commit $(git -C "$SD" rev-parse --short HEAD 2>/dev/null || echo none)  $(date -u +%FT%TZ)"
  if [[ -n ${OP_SIM:-} ]]; then
    : "${CS_PYTHON:?set CS_PYTHON for OP_SIM=1}"
    python3 "$SD/compile_op.py" --local &&
    "$CS_PYTHON" "$SD/run_op.py" --name out --modes "$MODES" --ns "$NS" --ms "$MS" --reps "$REPS" --slow "$SLOW"
  else
    python3 "$SD/compile_op.py" --local-hw &&
    python3 "$SD/../sdk_tools/package_artifact.py" --work . --src "$SD" &&
    WD_RUN=${OP_WD_RUN:-900} bash "$SD/../launch_wd.sh" "${OP_WD:-7200}" python3 "$SD/launch_op.py" --modes "$MODES" \
        --ns "$NS" --ms "$MS" --reps "$REPS" --slow "$SLOW"
  fi
} > "$LOG" 2>&1
echo "exit=$? $(date -u +%FT%TZ)"
grep -h -E "^mode|^RESULT_|BAD|WATCHDOG|Traceback|Error|error" "$LOG" | cut -c1-330
