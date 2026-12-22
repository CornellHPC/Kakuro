#!/usr/bin/env bash
#
# run_grg_matrix.sh — run ONE GRG scaling experiment at a time (so you can pause
# and investigate between runs), loading a PRE-GENERATED matrix, and RECORD each
# result (timestamp + settings + TSC metrics) to $LOGS/grg_results.csv.
#
# First generate the matrices once:  python3 gen_matrices.py
# Then:
#     ./run_grg_matrix.sh strong <alpha>     # fixed proxy, grid = alpha*(755,1170)
#     ./run_grg_matrix.sh weak   <alpha>     # constant per-PE tile, matrix scales
#     ./run_grg_matrix.sh list               # show the alpha grid schedule
#     ./run_grg_matrix.sh official           # real chr21 matrix, K=2 (see note)
#
#   alpha in: 0.25 0.5 0.75 0.9 1.0
#
# GRG rows are uniform, so only columns are balanced (--balance-cols). Results
# (Sum T_local / T_reduce from the TSC blocks) + full logs are saved under
# $LOGS so runs are traceable by date/time and settings.

set -e

MATRIX_DIR="${DATA:-$HOME/kakuro/data}/matrices"
RESULTS_DIR="${LOGS:-$HOME/kakuro/logs}"
CSV="$RESULTS_DIR/grg_results.csv"
SPARSITY=0.9894                 # ignored when loading --file, kept for run.sh signature
SEED=42
STRONG_ROWS=32000; STRONG_COLS=400000
TILE_C=1940; TILE_R=100         # must match gen_matrices.py WEAK_TILE_*

grid() {  # alpha -> "W H" proportional to the full-wafer 755x1170 real-run grid
  python3 -c "import sys;a=float(sys.argv[1]);print(round(755*a),round(1170*a))" "$1"
}

need_file() {
  [[ -f "$1" ]] || { echo "MISSING: $1"; echo "Run 'python3 gen_matrices.py' first."; exit 3; }
}

record_run() {  # exp alpha W H R C file
  local exp="$1" alpha="$2" W="$3" H="$4" R="$5" C="$6" F="$7"
  mkdir -p "$RESULTS_DIR/logs"
  local ts stamp log
  ts=$(date +"%Y-%m-%dT%H:%M:%S%z")
  stamp=$(date +"%Y%m%d_%H%M%S")
  log="$RESULTS_DIR/logs/${exp}_a${alpha}_${stamp}.log"
  [[ -f "$CSV" ]] || echo \
"timestamp,experiment,alpha,W,H,PEs,rows,cols,sparsity,balance,seed,max_nnz,t_local_mean,t_reduce_mean,t_total_mean,t_total_max,status,logfile" \
    > "$CSV"

  echo "=== $exp alpha=$alpha  grid ${W}x${H} ($((W*H)) PEs)  file $(basename "$F") ==="
  echo "    logging to $log"
  set +e
  # Balance both rows and cols for completeness/defensibility. Row balancing is a
  # numeric no-op on GRG's uniform rows (~1% noise) but keeps "perfect balance".
  ./run.sh "$W" "$H" "$R" "$C" "$SPARSITY" "$SEED" \
      --file "$F" --balance-cols --balance-rows --K 1 2>&1 | tee "$log"
  set -e

  local res mx tlmn tlm tlx trmn trm trx ttmn ttm ttx st
  res=$(grep '^RESULT,' "$log" | tail -1)
  if [[ -n "$res" ]]; then
    # RESULT,max_nnz,{tl,tr,tt}x{min,mean,max},status
    IFS=',' read -r _ mx tlmn tlm tlx trmn trm trx ttmn ttm ttx st <<< "$res"
  else
    mx=""; tlmn=""; tlm=""; tlx=""; trmn=""; trm=""; trx=""; ttmn=""; ttm=""; ttx=""; st="NO_RESULT"
  fi
  echo "$ts,$exp,$alpha,$W,$H,$((W*H)),$R,$C,$SPARSITY,rows+cols,$SEED,$mx,$tlmn,$tlm,$tlx,$trmn,$trm,$trx,$ttmn,$ttm,$ttx,$st,$log" >> "$CSV"
  echo "recorded -> $CSV   (status=$st)"
}

exp="${1:-}"; alpha="${2:-}"

case "$exp" in
  strong)
    [[ -z "$alpha" ]] && { echo "give an alpha (0.25 0.5 0.75 0.9 1.0)"; exit 1; }
    read -r W H < <(grid "$alpha")
    F="$MATRIX_DIR/grg_strong.npz"; need_file "$F"
    record_run strong "$alpha" "$W" "$H" "$STRONG_ROWS" "$STRONG_COLS" "$F"
    ;;
  weak)
    [[ -z "$alpha" ]] && { echo "give an alpha (0.25 0.5 0.75 0.9 1.0)"; exit 1; }
    read -r W H < <(grid "$alpha")
    R=$((H * TILE_R)); C=$((W * TILE_C))
    F="$MATRIX_DIR/grg_weak_a${alpha}.npz"; need_file "$F"
    record_run weak "$alpha" "$W" "$H" "$R" "$C" "$F"
    ;;
  list)
    echo "alpha   grid(WxH)      PEs        strong-file            weak-matrix(rows x cols)"
    for a in 0.25 0.5 0.75 0.9 1.0; do
      read -r W H < <(grid "$a")
      printf "%-6s  %4dx%-4d   %9d   grg_strong.npz         %dx%d  (grg_weak_a%s.npz)\n" \
        "$a" "$W" "$H" "$((W*H))" "$((H*TILE_R))" "$((W*TILE_C))" "$a"
    done
    echo "results CSV: $CSV"
    ;;
  official)
    exec "$(dirname "$0")/run_official.sh"
    ;;
  *)
    echo "usage: $0 {strong|weak} <alpha> | list | official"
    echo "  (run 'python3 gen_matrices.py' first to create the matrices)"
    exit 1
    ;;
esac
