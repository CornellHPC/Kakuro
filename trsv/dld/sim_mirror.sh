#!/usr/bin/env bash
# sim_mirror.sh [filter] — simulator check of the single-storage fused operator (compile_dld.py --mirror, kernel
# MIRROR: DOWN on UP's tables over the perpendicular routes), local SDK container:
#   export CSLC=<cslc wrapper> CS_PYTHON=<python wrapper>
#   bash sim_mirror.sh            # cases m16 (S = 16, counts weights, TRIM 1), m12 (S = 12, D = 1, TRIM 0),
#                                 # m8 (S = 8, counts), m10v (S = 10, valued graph, counts)
# Per case: compile_dld.py --mirror --local on a synthetic GRG, then run_mirror.py --solves 3 --emulate: the first
# solve bit for bit against dld_mirror.emulate_mirror and against float64 G D G^T, then the per-application I/O
# sequences (MIR_MODES, default legacy,bar,nbr:1,opr:1,plr:2), every result checked bit for bit.
# Env: SIM_OUT (default $WORK/sim/mir), MIR_CARGS (extra compile_dld.py arguments).
set -u -o pipefail
SD=$(cd "$(dirname "$0")" && pwd)
OUT=${SIM_OUT:-${WORK:-$HOME/kakuro/work}/sim/mir}; mkdir -p "$OUT"
: "${CSLC:?set CSLC}" "${CS_PYTHON:?set CS_PYTHON}"
export CSLC
FILTER=${1:-.}
one() {   # tag S K leaves weights trim extra modes
  local tag=$1 S=$2 KK=$3 LV=$4 WS=$5 TR=$6 EX=${7:-} MD=${8:-${MIR_MODES:-legacy,bar,nbr:1,opr:1,plr:2}}
  [[ $tag =~ $FILTER ]] || return 0
  local W=$OUT/$tag; rm -rf "$W"; mkdir -p "$W"; cd "$W" || return 1
  local wsa=""
  [[ $WS != one ]] && wsa="--fused-scale $WS"
  # shellcheck disable=SC2086
  python3 "$SD/compile_dld.py" --S "$S" --K "$KK" --leaves "$LV" --levels 10 $wsa $EX --mirror --b-sources \
    --x-homes balanced --y-homes balanced --packnz 1 --combine 1 --autozero 1 --colbuf 2 --trim "$TR" \
    --classes tail --chunk 64 --local ${MIR_CARGS:-} > "$W/compile.log" 2>&1 \
    || { echo "$tag: compile FAILED"; tail -8 "$W/compile.log"; return 1; }
  "$CS_PYTHON" "$SD/run_mirror.py" --name out --solves 3 --emulate --modes "$MD" > "$W/run.log" 2>&1
  local rc=$?
  echo "$tag exit=$rc $(grep -h '^RESULT_MIRROR' "$W/run.log" | tail -1)"
  grep -h "^MIRROR_SOLVE\|^RESULT_MIRROR_IO\|Traceback\|Error\|error" "$W/run.log" | cut -c1-240 | sed 's/^/    /' | head -12
}
one m16  16 3000 150 counts:3 1
one m12  12 2000 100 one      0
one m8   8  1500 40  counts:3 1
one m10v 10 2000 80  counts:3 1 "--val-seed 1 --valp 1"
# batched and iterated launches on the mirror build (--batch 4: dld_batch, dld_iter with w_out's blocks)
one m16b 16 3000 150 counts:3 1 "--batch 4" "bar,nbr:1,btr:1,itr:2,itar:3,itr:4"
# PCA + Lanczos on a mirror build with several samples per PE (S = 8, 150 samples: up to 3 per PE): run_pca.py
# --check --emulate (single steps bit for bit against the emulators, components against dense float64)
onepca() {   # tag S K leaves weights npcb
  local tag=$1 S=$2 KK=$3 LV=$4 WS=$5 NB=$6
  [[ $tag =~ $FILTER ]] || return 0
  local W=$OUT/$tag; rm -rf "$W"; mkdir -p "$W"; cd "$W" || return 1
  local wsa=""
  [[ $WS != one ]] && wsa="--fused-scale $WS"
  # shellcheck disable=SC2086
  python3 "$SD/compile_dld.py" --S "$S" --K "$KK" --leaves "$LV" --levels 10 $wsa --mirror --b-sources \
    --x-homes balanced --y-homes balanced --packnz 1 --combine 1 --autozero 1 --colbuf 2 --trim 1 \
    --classes tail --chunk 64 --pca "$NB" --local ${MIR_CARGS:-} > "$W/compile.log" 2>&1 \
    || { echo "$tag: compile FAILED"; tail -8 "$W/compile.log"; return 1; }
  "$CS_PYTHON" "$SD/run_pca.py" --name out --npc 3 --runs 200:1e-6 --lanczos "$((NB - 1)):1e-6:16" --check --emulate \
    > "$W/run.log" 2>&1
  local rc=$?
  echo "$tag exit=$rc $(grep -h '^RESULT_PCA_ALL' "$W/run.log" | tail -1)"
  grep -h "^RESULT_PCA_STEP\|^RESULT_PCA,\|^RESULT_LANCZOS\|samples per PE\|per PE at most\|Traceback\|Error" "$W/run.log" \
    | cut -c1-240 | sed 's/^/    /' | head -10
}
onepca mp8 8 1500 150 counts:3 40
