#!/usr/bin/env bash
# hw_pca.sh <name> <matrix prefix> <schedule.npz> "<compile_dld flags>" "<run_pca.py args>" — the PCA on the wafer
# (compile_dld.py --fused --same-homes --pca NPC) on the CS-3: built LOCALLY with the SDK container cslc on the usernode
# (no compile job), packaged, and launched under the watchdog with run_pca.py (launch_dld.py --pca).
#   <matrix prefix>: <prefix>_A.npz, <prefix>_cutoffs.npy, <prefix>_outputs.npy
#   common flags: --S 755 --b-sources --combine 1 --autozero 1 --colbuf 2 --chunk 1024 --packnz 1 --x-homes balanced
#                 --y-homes balanced --fused --same-homes (the variant's flags come last and win)
#   <schedule.npz>: fused_gate.py --same-homes (the fused rung's placement, rounds UP then DOWN, same homes)
# Env: CSLC (SDK container cslc wrapper), PCA_WORK (default $WORK/hw), PCA_WD (watchdog seconds, 5400),
#      PCA_BUILD_ONLY=1, PCA_LAUNCH_ONLY=1, DLD_LAUNCH_MEM_GB (GiB for the driver on the worker), PCA_OUT (components).
#   CSLC=/path/to/cslc bash hw_pca.sh c21_pca_std $D/chr21_red128_c8 sched.npz \
#        "--fused-scale std.npy --valp 1 --pca 32 --channels 16" "--npc 30 --m 8 --check --ref ref.npz --time-iters 64"
set -u -o pipefail
source "${SDK_VENV:-$HOME/sdk_venv}/bin/activate"
SD=$(cd "$(dirname "$0")" && pwd)
name=$1; M=$2; sched=$3; flags=${4:-}; pargs=${5:-}
: "${CSLC:?set CSLC to the SDK container cslc wrapper}"
export CSLC
W=${PCA_WORK:-${WORK:-$HOME/kakuro/work}/hw}/dld_S755_$name
LOGDIR="${LOGS:-$HOME/kakuro/logs}"; mkdir -p "$LOGDIR" "$W"; cd "$W" || exit 1
stamp=$(date +%Y%m%d_%H%M%S)
# PCA_MIRROR=1: the graph stored once (compile_dld.py --mirror; <schedule.npz> = the UP placement of the rung,
# dld_place.py, not a fused one)
FUSE="--fused --same-homes"
[[ ${PCA_MIRROR:-0} == 1 ]] && FUSE="--mirror"
if [[ ${PCA_LAUNCH_ONLY:-0} != 1 ]]; then
  rm -rf out artifact_path.json cs_*.tar.gz
  t0=$(date +%s)
  # shellcheck disable=SC2086
  python3 -u "$SD/compile_dld.py" --S 755 --file "${M}_A.npz" --cutoffs "${M}_cutoffs.npy" --outputs "${M}_outputs.npy" \
    --b-sources --combine 1 --autozero 1 --colbuf 2 --chunk 1024 --packnz 1 --x-homes balanced --y-homes balanced \
    $FUSE --schedule "$sched" $flags --local-hw \
    > compile.log 2>&1 || { echo "$name: compile FAILED (see $W/compile.log)"; tail -5 compile.log; exit 1; }
  python3 "$SD/../sdk_tools/package_artifact.py" --work . --src "$SD" --no-recurse >> compile.log 2>&1 \
    || { echo "$name: packaging FAILED"; tail -5 compile.log; exit 1; }
  echo "$name: built in $(( $(date +%s) - t0 )) s"
  grep -h "device bytes/PE\|homes per PE" compile.log | sed 's/^ */    /' | cut -c1-260
fi
[[ ${PCA_BUILD_ONLY:-0} == 1 ]] && exit 0
# threaded host pack / unpack for the worker (dld_io.py loads it when staged; without it the Ritz gather is numpy)
[[ $SD/io_native.so -nt $SD/io_native.c ]] || bash "$SD/build_io_native.sh" > /dev/null 2>&1 || echo "$name: io_native.so not built (numpy fallback)"
L=$LOGDIR/pca_dld_S755_${name}_$stamp.log
# PCA_DRIVER=mirror: run_mirror.py (solves of a --mirror build against float64, cycles per solve) instead of run_pca.py
DRV="--pca"
[[ ${PCA_DRIVER:-pca} == mirror ]] && DRV="--mirror-run"
# PCA_OUT=<file.npz>: download the verified components of the job's last run (launch_dld.py --pca-output)
OUTA=()
[[ -n ${PCA_OUT:-} && ${PCA_DRIVER:-pca} != mirror ]] && OUTA=(--pca-output "$PCA_OUT")
bash "$SD/../launch_wd.sh" "${PCA_WD:-5400}" python3 -u "$SD/launch_dld.py" $DRV "$pargs" ${OUTA[@]+"${OUTA[@]}"} > "$L" 2>&1
echo "$name: launch exit $? $(date -u +%H:%M:%S) -> $L"
grep -h -E "^RESULT|^PCARES|^MIRROR_SOLVE|WATCHDOG|Traceback|Error" "$L" | cut -c1-300 | sed 's/^/    /'
