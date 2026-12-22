#!/usr/bin/env bash
#
# run_official.sh — OFFICIAL run of the real chr21 matrix (200k x 2,502,559,
# 5.28B nnz) on the CS-3 via a K-pass balanced column split.
#
#   y = A x = sum_k A_k x_k   (A_k = balanced column blocks)
#
# The full matrix is too big to fit all-resident, so split_matrix.py writes K
# balanced blocks; each is run at the full wafer (755x1170) and self-verifies
# (scipy A_k x_k on the host vs the device). By linearity, all blocks PASS =>
# full result correct. The per-pass TSC cycles are SUMMED = the WSE-3 SpMV time
# for the whole matrix, for the CPU/GPU comparison.
#
# Usage:  ./run_official.sh [path-to-real-matrix.npz]
# Heavy: the split needs tens of GB RAM/minutes; each block is ~20 GB to stage.
# Run in tmux.

set -e

REAL="${1:-${DATA:-$HOME/kakuro/data}/chr21_200k.npz}"
# Binding constraint: memcpy uses 32-bit element counts, so max_nnz * n_pes < 2^31
# -> max_nnz < ~2431 at the full wafer. K=3 with columns-only balancing straddled
# it (max_nnz ~2419-2478 -> some blocks segfaulted). K=4 is the safe default
# (max_nnz ~1808). But adding --balance-rows scatters the real matrix's row
# clustering, which may pull K=3's max_nnz under 2431 -> try:  OFFICIAL_K=3 ./run_official.sh
# (compile.py checks the 2^31 limit and errors early if it still doesn't fit).
W=755; H=1170; K="${OFFICIAL_K:-4}"; SEED=42
OUTDIR="${DATA:-$HOME/kakuro/data}/matrices/official"
BLOCKDIR="$OUTDIR/K$K"          # per-K subdir so K=3 and K=4 splits coexist on disk
RESULTS_DIR="${LOGS:-$HOME/kakuro/logs}"; CSV="$RESULTS_DIR/grg_results.csv"
mkdir -p "$RESULTS_DIR/logs" "$BLOCKDIR"

[[ -f "$REAL" ]] || { echo "MISSING real matrix: $REAL"; exit 3; }

# 1) Split once per K, into its own subdir. Only re-splits if THIS K's blocks are
# missing — other K's splits are left untouched.
if [[ ! -f "$BLOCKDIR/official_k$((K-1)).npz" ]]; then
  echo "=== Splitting $REAL into K=$K balanced column blocks -> $BLOCKDIR (heavy; run in tmux) ==="
  rm -f "$BLOCKDIR"/official_k*.npz     # clear a partial K=$K split only
  python3 split_matrix.py --file "$REAL" --W "$W" --K "$K" --outdir "$BLOCKDIR"
fi

# 2) Run each block at full wafer, summing every per-pass stat across the K passes
# (they run back-to-back). The headline whole-matrix SpMV time = sum of each pass's
# T_total MAX (each pass's critical path). All nine stats are summed and recorded so
# nothing depends on the human-readable log blocks, which the egress stream can drop.
slmn=0; slm=0; slx=0; srmn=0; srm=0; srx=0; stmn=0; stm=0; stx=0; fail=0
for k in $(seq 0 $((K-1))); do
  F="$BLOCKDIR/official_k${k}.npz"
  [[ -f "$F" ]] || { echo "MISSING $F — did the split finish?"; exit 3; }
  log="$RESULTS_DIR/logs/official_k${k}_$(date +%Y%m%d_%H%M%S).log"
  echo "=== OFFICIAL pass $((k+1))/$K  grid ${W}x${H} ($((W*H)) PEs)  $(basename "$F") ==="
  set +e
  # (rows/cols here are placeholders; --file makes compile.py use the block's real shape)
  ./run.sh "$W" "$H" 200000 "$((2502559 / K))" 0.9894 "$SEED" \
      --file "$F" --balance-cols --balance-rows --K 1 2>&1 | tee "$log"
  set -e
  res=$(grep '^RESULT,' "$log" | tail -1)
  if [[ -z "$res" ]]; then echo "  pass $k: NO RESULT"; fail=1; continue; fi
  # RESULT,max_nnz,{tl,tr,tt}x{min,mean,max},status
  IFS=',' read -r _ mx tlmn tlm tlx trmn trm trx ttmn ttm ttx st <<< "$res"
  [[ "$st" == "PASS" ]] || fail=1
  read slmn slm slx srmn srm srx stmn stm stx < <(python3 -c \
    "print($slmn+$tlmn,$slm+$tlm,$slx+$tlx,$srmn+$trmn,$srm+$trm,$srx+$trx,$stmn+$ttmn,$stm+$ttm,$stx+$ttx)")
  echo "  pass $k: max_nnz=$mx T_local_max=$tlx T_reduce_max=$trx T_total_max=$ttx status=$st"
done

ts=$(date +"%Y-%m-%dT%H:%M:%S%z")
status=$([[ $fail -eq 0 ]] && echo PASS || echo FAIL)
# record the summed official result. Column layout matches run_grg_matrix.sh:
# ...,seed,max_nnz,{tl,tr,tt}x{min,mean,max},status,note. All nine sums recorded;
# the *_max sums are the meaningful critical-path totals.
echo "$ts,official,K=$K,$W,$H,$((W*H)),200000,2502559,0.9894,rows+cols,$SEED,,${slmn},${slm},${slx},${srmn},${srm},${srx},${stmn},${stm},${stx},${status},summed-${K}-passes" >> "$CSV"

echo ""
echo "================ OFFICIAL RESULT (real matrix, $K passes summed) ================"
echo "  Sum T_local_max  = $slx cycles"
echo "  Sum T_reduce_max = $srx cycles"
echo "  Sum T_total_max  = $stx cycles   <- WSE-3 SpMV time for the whole matrix"
echo "  status = $status"
echo "  recorded -> $CSV"
