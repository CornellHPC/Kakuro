#!/bin/bash
# params_only.sh <label> <compile_dld.py arguments ...> — the UNCHANGED compile_dld.py with --params-only (plan, device
# parameters, its own H2D / memory checks, no cslc) from a scratch directory: it writes artifact_path.json into the
# current directory, so nothing lands in the repo. Log: $GEN_WORK/po/<label>.log; prints the exit code and the last lines.
#   bash params_only.sh pf_tail --file $W/parabolic_fem_A.npz --cutoffs $W/parabolic_fem_cutoffs.npy --classes tail
#   bash params_only.sh lap300_tail --general lap2d:300 --classes tail
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
W=${GEN_WORK:-${WORK:-$HOME/kakuro/work}/gen}
L=$1; shift
mkdir -p "$W/po/$L" && cd "$W/po/$L" || exit 1
python3 "$HERE/../../compile_dld.py" --params-only --S "${GEN_S:-755}" --name "po_$L" "$@" > "$W/po/$L.log" 2>&1
rc=$?
echo "== $L: exit $rc"
grep -E "^plan \(DLD\)|device bytes/PE|ERROR|WARNING|Error|assert|^Done" "$W/po/$L.log" | cut -c1-260
exit $rc
