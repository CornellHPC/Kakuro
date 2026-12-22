#!/usr/bin/env bash
# launch_offqueue.sh <build dir>... — launch off-queue builds (sdk_tools/offqueue_all.sh output,
# copied to the usernode and path-rebased) one after another: there is one CS-3, so execute jobs
# run in sequence anyway. The launch script is chosen from the dir name:
#   io_*  -> iobench/launch_io.py --reps $REPS [--try16 unless IO_TRY16=0] [--barrier if IO_BARRIER=1]
#   trsv_* -> launch_trsv.py --solves $TRSV_SOLVES [--barrier if TRSV_BARRIER=1] [--rhs $TRSV_RHS]
#   dld_*  -> dld/launch_dld.py, same flags (TRSV_SOLVES, TRSV_BARRIER, TRSV_RHS; DLD_RHS overrides TRSV_RHS)
#   ab_*  -> abbench/launch_ab.py --reps $REPS               hop*   -> hopbench/launch_hop.py
#   op_* -> opbench/launch_op.py --reps $REPS
#   spmv_* -> ../testing/launch.py --file <matrix> --reps $REPS --barrier (unless SPMV_BARRIER=0) $SPMV_ARGS (our SpMV; a --stream build
#             runs run_stream_test.py: --barrier once between the A copy and arm(); also --serial/--x-order/--y-order)
#   hs_*   -> ../experiments/spmv_compare/run_hypersparse.py --launch-only --matrix <matrix> (Cerebras' SpMV, WSE-3 port)
#   <matrix> = matrix.npz in the build dir, else artifact_path.json "file" (ours) / "matrix" (theirs)
# Each launch runs in its build dir (artifact_path.json + cs_<sha>.tar.gz) and logs to
# $LOGS/offq_<dir>_<stamp>.log. Prints one start/done line per dir and the RESULT lines.
set -u -o pipefail
SD=$(cd "$(dirname "$0")" && pwd)
LOGDIR="${LOGS:-$HOME/kakuro/logs}"; mkdir -p "$LOGDIR"
REPS=${REPS:-3}; TRSV_SOLVES=${TRSV_SOLVES:-10}
TRSV_EXTRA=(); [[ ${TRSV_BARRIER:-0} == 1 ]] && TRSV_EXTRA=(--barrier)   # trsv_*: pre-launch D2H barrier
[[ -n ${TRSV_RHS:-} ]] && TRSV_EXTRA+=(--rhs "$(realpath "$TRSV_RHS")")    # trsv_*: real b from grg_rhs.py
DLD_EXTRA=(); [[ ${TRSV_BARRIER:-0} == 1 ]] && DLD_EXTRA=(--barrier)
_drhs=${DLD_RHS:-${TRSV_RHS:-}}; [[ -n $_drhs ]] && DLD_EXTRA+=(--rhs "$(realpath "$_drhs")")   # dld_*: binary GRG only
IO_EXTRA=(); [[ ${IO_TRY16:-1} == 1 ]] && IO_EXTRA+=(--try16); [[ ${IO_BARRIER:-0} == 1 ]] && IO_EXTRA+=(--barrier)
for d in "$@"; do
  d=$(cd "$d" && pwd); tag=$(basename "$d")
  case $tag in
    io_*)   cmd=(python3 "$SD/iobench/launch_io.py" --reps "$REPS" ${IO_EXTRA[@]+"${IO_EXTRA[@]}"}) ;;
    trsv_*) cmd=(python3 "$SD/launch_trsv.py" --solves "$TRSV_SOLVES" ${TRSV_EXTRA[@]+"${TRSV_EXTRA[@]}"}) ;;
    dld_*)  cmd=(python3 "$SD/dld/launch_dld.py" --solves "$TRSV_SOLVES" ${DLD_EXTRA[@]+"${DLD_EXTRA[@]}"}) ;;
    ab_*)   cmd=(python3 "$SD/abbench/launch_ab.py" --reps "$REPS") ;;
    hop*)   cmd=(python3 "$SD/hopbench/launch_hop.py") ;;
    op_*)   cmd=(python3 "$SD/opbench/launch_op.py" --reps "$REPS") ;;
    spmv_*|hs_*)   # matrix: matrix.npz in the build dir, else the path recorded in artifact_path.json
      key=file; [[ $tag == hs_* ]] && key=matrix
      mf=matrix.npz
      [[ -f $d/matrix.npz ]] || mf=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]])" \
                                       "$d/artifact_path.json" "$key")
      read -ra _spa <<< "${SPMV_ARGS:-}"   # e.g. SPMV_ARGS="--x-order col --serial" (stream builds)
      _bar=(--barrier); [[ ${SPMV_BARRIER:-1} == 0 ]] && _bar=()   # SPMV_BARRIER=0: no barrier
      if [[ $tag == spmv_* ]]; then cmd=(python3 "$SD/../testing/launch.py" --file "$mf" --reps "$REPS" ${_bar[@]+"${_bar[@]}"} \
                                         ${_spa[@]+"${_spa[@]}"})
      else cmd=(python3 "$SD/../experiments/spmv_compare/run_hypersparse.py" --launch-only --matrix "$mf" --reps "$REPS"); fi ;;
    *) echo "skip $tag (unknown kind)"; continue ;;
  esac
  if [[ ! -f $d/artifact_path.json ]] || ! ls "$d"/cs_*.tar.gz > /dev/null 2>&1; then
    echo "skip $tag (no artifact)"; continue
  fi
  log=$LOGDIR/offq_${tag}_$(date +%Y%m%d_%H%M%S).log
  echo "start $tag $(date -u +%H:%M:%S) -> $log"
  (cd "$d" && "${cmd[@]}") > "$log" 2>&1
  rc=$?
  echo "done  $tag exit=$rc $(date -u +%H:%M:%S)"
  grep -h -E "^RESULT|^mode |verify:|device checksum|MISMATCH|Traceback|PASS: y|FAIL" "$log" | awk '!seen[$0]++' | cut -c1-200 | sed 's/^/    /'
done
