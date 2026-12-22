#!/usr/bin/env bash
# sim_prof.sh [filter] — simulator check of the event log with phase markers (kernel ev 14) and of the compact log
# format (--prof-words 1), local SDK container:
#   export CSLC=<cslc wrapper> CS_PYTHON=<python wrapper>
#   bash sim_prof.sh              # cases sq12w2 / sq12w1 (single solve, run_dld_test.py --prof-cp --prof-save),
#                                 # mp8w2 / mp8w1 (mirror + PCA + Lanczos: run_mirror.py --prof-save, run_pca.py
#                                 # --prof-steps op,pca:3,lz:8), mp8tw (the same build without the log: results only)
# Per case: the driver's own checks (float64, emulator), then prof_cp.py --phases on every saved log (marker
# sequences per PE, entries per PE, times in order). The simulator's clocks are not usable across PEs:
# this checks the mechanics, not the times.
# Env: SIM_OUT (default $WORK/sim/prof); SIM_PCA_RUNS=none skips the power-iteration run (12 of a
# case's 20 minutes) when only the log is being checked.
set -u -o pipefail
SD=$(cd "$(dirname "$0")" && pwd)
OUT=${SIM_OUT:-${WORK:-$HOME/kakuro/work}/sim/prof}; mkdir -p "$OUT"
: "${CSLC:?set CSLC}" "${CS_PYTHON:?set CS_PYTHON}"
export CSLC
FILTER=${1:-.}
AL="--align 2.55,2.14"
sq() {   # tag S words
  local tag=$1 S=$2 PW=$3
  [[ $tag =~ $FILTER ]] || return 0
  local W=$OUT/$tag; rm -rf "$W"; mkdir -p "$W"; cd "$W" || return 1
  # shellcheck disable=SC2086
  python3 "$SD/compile_dld.py" --S "$S" --preset tiny --b-sources --x-homes balanced --y-homes balanced --packnz 1 \
    --combine 1 --autozero 1 --colbuf 2 --chunk 64 --prof 300 --prof-words "$PW" $AL --local > "$W/compile.log" 2>&1 \
    || { echo "$tag: compile FAILED"; tail -8 "$W/compile.log"; return 1; }
  "$CS_PYTHON" "$SD/run_dld_test.py" --name out --barrier --prof-cp --prof-save > "$W/run.log" 2>&1
  local rc=$?
  echo "$tag exit=$rc $(grep -h '^RESULT,' "$W/run.log" | tail -1 | cut -c1-200)"
  grep -h "event logs\|PROFCP_SUM\|PROFCP_LOG\|Traceback\|Error\|assert" "$W/run.log" | cut -c1-260 | sed 's/^/    /' | head -8
  python3 "$SD/prof_cp.py" --phases "$W/prof_events.npz" 2>&1 | grep -v PROFPH_EV | cut -c1-260 | sed 's/^/    /'
}
mp() {   # tag S words prof [same-as tag: the logs must equal that case's]
  local tag=$1 S=$2 PW=$3 PF=$4 SAME=${5:-}
  [[ $tag =~ $FILTER ]] || return 0
  local W=$OUT/$tag; rm -rf "$W"; mkdir -p "$W"; cd "$W" || return 1
  local pa=""
  [[ $PF -gt 0 ]] && pa="--prof $PF --prof-words $PW"
  # shellcheck disable=SC2086
  python3 "$SD/compile_dld.py" --S "$S" --K 1500 --leaves 150 --levels 10 --fused-scale counts:3 --mirror --b-sources \
    --x-homes balanced --y-homes balanced --packnz 1 --combine 1 --autozero 1 --colbuf 2 --trim 1 \
    --classes tail --chunk 64 --pca 40 $pa $AL --local > "$W/compile.log" 2>&1 \
    || { echo "$tag: compile FAILED"; tail -8 "$W/compile.log"; return 1; }
  "$CS_PYTHON" "$SD/run_mirror.py" --name out --solves 2 --emulate --modes legacy,bar --prof-save > "$W/run_mirror.log" 2>&1
  echo "$tag mirror exit=$? $(grep -h '^RESULT_MIRROR,' "$W/run_mirror.log" | tail -1)"
  grep -h "^MIRROR_SOLVE\|^PROFSTEP\|Traceback\|Error" "$W/run_mirror.log" | cut -c1-260 | sed 's/^/    /' | head -6
  "$CS_PYTHON" "$SD/run_pca.py" --name out --npc 3 --runs "${SIM_PCA_RUNS:-200:1e-6}" --lanczos 39:1e-6:16 --check --emulate \
    --prof-steps op,pca:3,lz:8 > "$W/run_pca.log" 2>&1
  echo "$tag pca exit=$? $(grep -h '^RESULT_PCA_ALL' "$W/run_pca.log" | tail -1)"
  grep -h "^RESULT_PCA_STEP\|^RESULT_PCA,\|^RESULT_LANCZOS\|^PROFSTEP\|Traceback\|Error" "$W/run_pca.log" \
    | cut -c1-300 | sed "s/^/    /" | head -30
  for f in "$W"/prof_*.npz; do
    [[ -f $f ]] || continue
    echo "    -- $(basename "$f")"
    python3 "$SD/prof_cp.py" --phases "$f" 2>&1 | grep -v PROFPH_EV | cut -c1-260 | sed 's/^/    /'
    [[ -n $SAME && -f $OUT/$SAME/$(basename "$f") ]] && \
      python3 "$SD/prof_cp.py" --same "$OUT/$SAME/$(basename "$f")" "$f" 2>&1 | cut -c1-260 | sed 's/^/    /'
  done
}
sq sq12w2 12 2
sq sq12w1 12 1
mp mp8w2 8 2 700
mp mp8w1 8 1 700
mp mp8tw 8 2 0
# the window (kernel prof_window): a buffer of 150 entries, the steps put together from several launches; the logs
# must hold the same events as mp8w1's (run that case first)
mp mp8win 8 1 150 mp8w1
