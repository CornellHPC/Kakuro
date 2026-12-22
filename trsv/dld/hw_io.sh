#!/usr/bin/env bash
# hw_io.sh <name> <matrix prefix> <schedule.npz | -> <rhs.npz | -> "<compile_dld flags>" — one DLD build for the
# per-solve I/O study on the CS-3, built LOCALLY with the SDK container on the usernode (no compile job),
# packaged, and launched under the watchdog with several per-solve sequences in one job.
#   <matrix prefix>: <prefix>_A.npz, <prefix>_cutoffs.npy, <prefix>_outputs.npy
#   common flags (the kernel of record): --S 755 --b-sources --combine 1 --autozero 1 --colbuf 2 --chunk 1024 --packnz 1
#   the variant's own flags come last and win, e.g. "--x-homes balanced --y-homes balanced --x-cols 16 --balance-io"
# Env: CSLC (SDK container cslc wrapper; trsv/streambench/mk_cslc_x.sh's cslc_x for --channels > 16), IO_WORK
#      (default $WORK/hw), IO_MODES (default nb:1,block,nb:8,bar), IO_SOLVES (30), IO_WD (watchdog
#      seconds, 3600), IO_BUILD_ONLY=1, IO_LAUNCH_ONLY=1 (relaunch the build that is there), DLD_LAUNCH_MEM_GB
#      (GiB the job asks for on the worker; the SDK's default 67 ends a driver that plans 1 B nonzeros), IO_BARRIER=1
#      (--barrier: the legacy sequence times as the old driver did).
#   CSLC=/path/to/cslc bash hw_io.sh c21_bal $D/chr21_red32_c9 sched.npz $D/chr21_red32_rhs.npz \
#        "--x-homes balanced --y-homes balanced"
set -u -o pipefail
source "${SDK_VENV:-$HOME/sdk_venv}/bin/activate"
SD=$(cd "$(dirname "$0")" && pwd)
name=$1; M=$2; sched=$3; rhs=$4; flags=${5:-}
: "${CSLC:?set CSLC to the SDK container cslc wrapper}"
export CSLC
W=${IO_WORK:-${WORK:-$HOME/kakuro/work}/hw}/dld_S755_$name
LOGDIR="${LOGS:-$HOME/kakuro/logs}"; mkdir -p "$LOGDIR" "$W"; cd "$W" || exit 1
stamp=$(date +%Y%m%d_%H%M%S)
if [[ ${IO_LAUNCH_ONLY:-0} != 1 ]]; then
  rm -rf out artifact_path.json cs_*.tar.gz
  sf=(); [[ $sched != - ]] && sf=(--schedule "$sched")
  t0=$(date +%s)
  # shellcheck disable=SC2086
  python3 -u "$SD/compile_dld.py" --S 755 --file "${M}_A.npz" --cutoffs "${M}_cutoffs.npy" --outputs "${M}_outputs.npy" \
    --b-sources --combine 1 --autozero 1 --colbuf 2 --chunk 1024 --packnz 1 ${sf[@]+"${sf[@]}"} $flags --local-hw \
    > compile.log 2>&1 || { echo "$name: compile FAILED (see $W/compile.log)"; tail -5 compile.log; exit 1; }
  python3 "$SD/../sdk_tools/package_artifact.py" --work . --src "$SD" --no-recurse >> compile.log 2>&1 \
    || { echo "$name: packaging FAILED"; tail -5 compile.log; exit 1; }
  echo "$name: built in $(( $(date +%s) - t0 )) s; $(grep -h 'homes per PE' compile.log | head -1 | sed 's/^ *//')"
  grep -h "balance-io\|device bytes/PE" compile.log | sed 's/^ */    /' | cut -c1-260
fi
[[ ${IO_BUILD_ONLY:-0} == 1 ]] && exit 0
# threaded host pack / unpack for the worker (dld_io.py loads it when staged)
[[ $SD/io_native.so -nt $SD/io_native.c ]] || bash "$SD/build_io_native.sh" > /dev/null 2>&1 || echo "$name: io_native.so not built (numpy fallback)"
L=$LOGDIR/offq_dld_S755_${name}_$stamp.log
rf=(); [[ $rhs != - ]] && rf=(--rhs "$rhs")
[[ ${IO_BARRIER:-0} == 1 ]] && rf+=(--barrier)        # the legacy sequence then includes the barrier, as recorded
[[ -n ${IO_ARGS:-} ]] && read -r -a _ia <<< "$IO_ARGS" && rf+=("${_ia[@]}")   # more launcher options (--prof-cp ...)
bash "$SD/../launch_wd.sh" "${IO_WD:-3600}" python3 -u "$SD/launch_dld.py" --solves "${IO_SOLVES:-30}" \
  --modes "${IO_MODES:-nb:1,block,nb:8,bar}" ${rf[@]+"${rf[@]}"} > "$L" 2>&1
echo "$name: launch exit $? $(date -u +%H:%M:%S) -> $L"
grep -h -E "^RESULT|WATCHDOG|Traceback|MISMATCH|per-solve I/O regions|x in :|y out:" "$L" | cut -c1-420 | sed 's/^/    /'
