#!/usr/bin/env bash
# sim_pca.sh [case] — simulator check of the PCA on the wafer (kernel NPC > 0: dld_pca, pca_project, pca_store),
# local SDK container:
#   export CSLC=<cslc wrapper> CS_PYTHON=<python wrapper>     (SDK 2.10 container on the usernode, or Perlmutter 1.4.0)
#   bash sim_pca.sh            # cases pca16 (S = 16, counts weights) and pca12s (S = 12, standardized weights)
# Per case: fused_gate.py --same-homes (the schedule), compile_dld.py --fused --same-homes --pca 8 --local, then
# run_pca.py --check --emulate: single steps against float64 and the solve bit for bit against the host emulator,
# then the components against the dense float64 eigenpairs of P K P, and the step timing (PCARES_STEPS).
# Env: SIM_OUT (default $WORK/sim/pca), PCA_CARGS (extra compile_dld.py arguments, e.g. "--qrole 1"),
#      PCA_NPC (components, default 3), PCA_ITERS (default 60), PCA_M (8),
#      PCA_NPCB (the build's NPC, default 8; Lanczos needs the basis size), PCA_ARGS (run_pca.py arguments instead of the
#      default ones, e.g. "--npc 4 --runs none --lanczos 50:1e-6:8 --check --emulate"), PCA_PROBE (--probe sequence).
set -u -o pipefail
SD=$(cd "$(dirname "$0")" && pwd)
OUT=${SIM_OUT:-${WORK:-$HOME/kakuro/work}/sim/pca}; mkdir -p "$OUT"
: "${CSLC:?set CSLC}" "${CS_PYTHON:?set CS_PYTHON}"
export CSLC
FILTER=${1:-.}
BD="--x-homes balanced --y-homes balanced"
K="--combine 1 --autozero 1 --colbuf 2"
one() {   # tag S K leaves weights
  local tag=$1 S=$2 KK=$3 LV=$4 WS=$5
  [[ $tag =~ $FILTER ]] || return 0
  local W=$OUT/$tag; rm -rf "$W"; mkdir -p "$W/sched"; cd "$W" || return 1
  local ws=$WS
  if [[ $WS == std ]]; then
    # standardized weights from mutation counts (dld_pca.std_weights) on the case's UP system
    python3 - "$SD" "$KK" "$LV" "$W" <<'EOF' > "$W/weights.log" 2>&1 || { echo "$tag: weights FAILED"; return 1; }
import sys, numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[1] + "/..")
from dld_matrix import build_system
import dld_pca
K1, lv, W = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
base = dict(preset=None, K=K1, levels=10, leaves=lv, b1=28.0, file=None, cutoffs=None, seed=0, val_seed=None,
            general=None, contract=False, val_lo=0.5, val_hi=1.5, diag_lo=1.0, diag_hi=2.0)
s = build_system(base)
rng = np.random.default_rng(3)
cnt = np.where(rng.random(s["K"]) < 0.75, 1.0, rng.integers(2, 7, s["K"]).astype(float))
w, info = dld_pca.std_weights(s, cnt)
np.save(W + "/std_weights.npy", w)
print(info)
EOF
    ws=$W/std_weights.npy
  fi
  python3 "$SD/fused_gate.py" --K "$KK" --leaves "$LV" --levels 10 --S "$S" --classes tail $BD --same-homes \
    --chunks 64 --fused-chunks 64 --work "$W/sched" > "$W/gate.log" 2>&1 || { echo "$tag: gate FAILED"; tail -3 "$W/gate.log"; return 1; }
  # shellcheck disable=SC2086
  python3 "$SD/compile_dld.py" --S "$S" --K "$KK" --leaves "$LV" --levels 10 $K $BD --fused --fused-scale "$ws" \
    --valp 1 --packnz 1 --schedule "$W/sched/fused_schedule.npz" --same-homes --chunk 64 --pca "${PCA_NPCB:-8}" --local ${PCA_CARGS:-} \
    > "$W/compile.log" 2>&1 || { echo "$tag: compile FAILED"; tail -5 "$W/compile.log"; return 1; }
  if [[ -n ${PCA_ARGS:-} ]]; then
    # shellcheck disable=SC2086
    "$CS_PYTHON" "$SD/run_pca.py" --name out $PCA_ARGS > "$W/run.log" 2>&1
  elif [[ -n ${PCA_PROBE:-} ]]; then
    "$CS_PYTHON" "$SD/run_pca.py" --name out --probe "$PCA_PROBE" > "$W/run.log" 2>&1
  else
    "$CS_PYTHON" "$SD/run_pca.py" --name out --npc "${PCA_NPC:-3}" --iters "${PCA_ITERS:-60}" --m "${PCA_M:-8}" \
      --tol 1e-6 --check --emulate --time-iters 16 > "$W/run.log" 2>&1
  fi
  local rc=$?
  echo "$tag exit=$rc $(grep -h '^RESULT_PCA,\|^RESULT_LANCZOS,' "$W/run.log" | tail -1)"
  grep -h "^RESULT_PCA_STEP\|^PCARES_PC\|^PROBE\|^RESULT_LANCZOS\|^RESULT_PCA_ALL" "$W/run.log" | cut -c1-240 | sed 's/^/    /'
}
one pca16  16 3000 150 counts:3
one pca12s 12 2000 100 std
one pca8   8  1500 40  counts:3
