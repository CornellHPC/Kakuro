#!/usr/bin/env bash
# sweep_trsv.sh — several triangular-solve runs, each in its own work dir (TRSV_WORK), PAR at a
# time, so their compile jobs can wait in the appliance queue together.
#
#   ./sweep_trsv.sh                                    # hardware: the plan's size series (below)
#   TRSV_CONFIGS="S8_tiny|run_trsv.sh 8 --preset tiny" MODE=--local ./sweep_trsv.sh   # simulator
#
# A config is "TAG|script args" (script = run_trsv.sh or run_real.sh, relative to this dir);
# configs are separated by ';'. Default series (TRSV_SOLVES=10 adds the per-solve I/O timing):
#   S32 small (122k nodes) -> S128 medium (1M) -> S320 chr21-size synthetic, CHUNK 2048
#   -> S755 chr21-size synthetic, CHUNK 1024 -> S755 real chr1 (33M nodes, 310M edges), CHUNK 2048
# Per-run output: <TRSV_ROOT>/<TAG>.out, plus the usual $LOGS/trsv_S*_<TAG>_*.log.
set -u -o pipefail
SD=$(cd "$(dirname "$0")" && pwd)
PAR=${PAR:-3}
export TRSV_SOLVES=${TRSV_SOLVES:-10} MODE=${MODE:-} SD
CHR1_GRG=${CHR1_GRG:-${DATA:-$HOME/kakuro/data}/chr1.merged.igd.final.grg}
DEFAULT="S32_small|run_trsv.sh 32 --preset small;\
S128_medium|run_trsv.sh 128 --preset medium;\
S320_chr21|run_trsv.sh 320 --preset chr21 --chunk 2048;\
S755_chr21|run_trsv.sh 755 --preset chr21 --chunk 1024;\
S755_chr1|run_real.sh $CHR1_GRG 755 --chunk 2048"
TRSV_CONFIGS=${TRSV_CONFIGS:-$DEFAULT}
export TRSV_ROOT=${TRSV_ROOT:-$SD/runs/sweep_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$TRSV_ROOT"
echo "sweep_trsv: PAR=$PAR TRSV_SOLVES=$TRSV_SOLVES MODE=${MODE:-hardware} root=$TRSV_ROOT"
echo "configs: $TRSV_CONFIGS"

run_one() {
  local tag=${1%%|*} cmd=${1#*|}
  echo "start $tag $(date -u +%H:%M:%S)"
  # shellcheck disable=SC2086
  TRSV_WORK="$TRSV_ROOT/$tag" TRSV_TAG="$tag" "$SD"/$cmd $MODE > "$TRSV_ROOT/$tag.out" 2>&1
  echo "done  $tag exit=$? $(date -u +%H:%M:%S)"
}
export -f run_one

tr ';' '\n' <<< "$TRSV_CONFIGS" | sed '/^ *$/d' | xargs -P "$PAR" -I{} bash -c 'run_one "{}"'
echo "=== RESULT lines"
grep -h -E "^RESULT(_IO)?," "$TRSV_ROOT"/*.out | awk '!seen[$0]++' || echo "none (see $TRSV_ROOT/*.out)"
echo "=== verify lines"
grep -H "verify:" "$TRSV_ROOT"/*.out || true
echo "=== failures"
grep -l -E "Traceback|error:|-> FAIL" "$TRSV_ROOT"/*.out || echo "none"
