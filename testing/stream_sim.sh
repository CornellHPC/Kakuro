#!/usr/bin/env bash
# stream_sim.sh — simulator checks of spmv_stream/ (run from testing/ inside sim_batch.sh).
# usage: stream_sim.sh <logdir> <case>...   cases: c43 c43col c43ser c14 c51 c11 c88 p* (packed), p*x* (multi-row x ingress)
set -o pipefail
LOG=$1; shift
mkdir -p "$LOG"
run() {  # name, compile args..., -- launch args...
  local name=$1; shift
  local cargs=() largs=()
  while [[ $# -gt 0 && $1 != "--" ]]; do cargs+=("$1"); shift; done
  [[ $1 == "--" ]] && shift; largs=("$@")
  local f="$LOG/$name.log"
  echo "== $name  compile: ${cargs[*]}  launch: ${largs[*]}  $(date -u +%FT%TZ)" | tee "$f"
  rm -rf out artifact_path.json
  local t=$(date +%s)
  if python3 compile.py --local --stream ${PACKED:+--packed} "${cargs[@]}" 2>&1 | tee -a "$f" && \
     python3 launch.py "${largs[@]}" 2>&1 | tee -a "$f"; then st=ran; else st=ERROR; fi
  echo "== $name $st in $(( $(date +%s) - t ))s: $(grep -h '^RESULT_STREAM' "$f" | tail -1)" | tee -a "$f" "$LOG/summary.txt"
}
for c in "$@"; do
  case $c in
    c43)    run c43    --W 4 --H 3 --num_rows 50 --num_cols 70 --sparsity 0.95 --seed 1 -- --reps 2 ;;
    c43col) run c43col --W 4 --H 3 --num_rows 50 --num_cols 70 --sparsity 0.95 --seed 1 -- --reps 2 --x-order col --y-order col ;;
    c43ser) run c43ser --W 4 --H 3 --num_rows 50 --num_cols 70 --sparsity 0.95 --seed 1 -- --reps 1 --serial ;;
    c14)    run c14    --W 1 --H 4 --num_rows 30 --num_cols 11 --sparsity 0.8 --seed 2 -- --reps 1 ;;
    c51)    run c51    --W 5 --H 1 --num_rows 9 --num_cols 40 --sparsity 0.8 --seed 3 -- --reps 1 ;;
    c11)    run c11    --W 1 --H 1 --num_rows 7 --num_cols 9 --sparsity 0.7 --seed 4 -- --reps 1 ;;
    c43bar) run c43bar --W 4 --H 3 --num_rows 50 --num_cols 70 --sparsity 0.95 --seed 1 -- --reps 2 --barrier ;;
    c88)    run c88    --W 8 --H 8 --num_rows 2000 --num_cols 8000 --sparsity 0.998 --seed 5 --dist grg --balance-cols -- --reps 2 ;;
    p43)    PACKED=1 run p43    --W 4 --H 3 --num_rows 50 --num_cols 70 --sparsity 0.95 --seed 1 -- --reps 2 --a-modes c1b,c2n,s1b,s3n ;;
    p43esc) PACKED=1 run p43esc --W 4 --H 3 --num_rows 50 --num_cols 70 --sparsity 0.95 --seed 1 --row-bits 14 -- --reps 2 --a-modes c1b,s1b ;;
    p43nb)  PACKED=1 run p43nb  --W 4 --H 3 --num_rows 50 --num_cols 70 --sparsity 0.95 --seed 1 -- --reps 1 --a-modes s2n --no-barrier --x-order col ;;
    p14)    PACKED=1 run p14    --W 1 --H 4 --num_rows 30 --num_cols 11 --sparsity 0.8 --seed 2 -- --reps 1 --a-modes s1b ;;
    p51)    PACKED=1 run p51    --W 5 --H 1 --num_rows 9 --num_cols 40 --sparsity 0.8 --seed 3 -- --reps 1 --a-modes c1b,s1b ;;
    p11)    PACKED=1 run p11    --W 1 --H 1 --num_rows 7 --num_cols 9 --sparsity 0.7 --seed 4 -- --reps 1 --a-modes s1b ;;
    p88)    PACKED=1 run p88    --W 8 --H 8 --num_rows 2000 --num_cols 8000 --sparsity 0.998 --seed 5 --dist grg --balance-cols -- --reps 2 --a-modes c1b,c4n,s1b,s4n ;;
    p88esc) PACKED=1 run p88esc --W 8 --H 8 --num_rows 2000 --num_cols 8000 --sparsity 0.998 --seed 5 --dist grg --balance-cols --row-bits 12 -- --reps 1 --a-modes s4n ;;
    c43b)   run c43b   --W 4 --H 3 --num_rows 50 --num_cols 70 --sparsity 0.95 --seed 1 -- --reps 1 --a-modes c1b,c3n ;;
    p43c)   PACKED=1 run p43c   --W 4 --H 3 --num_rows 50 --num_cols 70 --sparsity 0.95 --seed 1 -- --reps 1 --a-modes c3n ;;
    p88c)   PACKED=1 run p88c   --W 8 --H 8 --num_rows 2000 --num_cols 8000 --sparsity 0.998 --seed 5 --dist grg --balance-cols --row-bits 12 -- --reps 1 --a-modes c4n ;;
    # multi-row x ingress (--x-bands): edge rows (r=0, r=H-1), centre rows (N+S), uneven groups, col order, serial
    p43x2)  PACKED=1 run p43x2  --W 4 --H 3 --num_rows 50 --num_cols 70 --sparsity 0.95 --seed 1 --x-bands 2 -- --reps 2 --a-modes c1b,s1b ;;
    p43x4s) PACKED=1 run p43x4s --W 4 --H 3 --num_rows 50 --num_cols 70 --sparsity 0.95 --seed 1 --x-bands 4 -- --reps 1 --a-modes c1b --serial ;;
    p51x2)  PACKED=1 run p51x2  --W 5 --H 1 --num_rows 9 --num_cols 40 --sparsity 0.8 --seed 3 --x-bands 2 -- --reps 1 --a-modes c1b ;;
    p88x4)  PACKED=1 run p88x4  --W 8 --H 8 --num_rows 2000 --num_cols 8000 --sparsity 0.998 --seed 5 --dist grg --balance-cols --x-bands 4 -- --reps 2 --a-modes c1b ;;
    p88x3c) PACKED=1 run p88x3c --W 8 --H 8 --num_rows 2000 --num_cols 8000 --sparsity 0.998 --seed 5 --dist grg --balance-cols --x-bands 3 -- --reps 2 --a-modes c1b --x-order col --y-order col ;;
    p88x8)  PACKED=1 run p88x8  --W 8 --H 8 --num_rows 2000 --num_cols 8000 --sparsity 0.998 --seed 5 --dist grg --balance-cols --x-bands 8 -- --reps 1 --a-modes s4n ;;
    p175x16) PACKED=1 run p175x16 --W 17 --H 5 --num_rows 120 --num_cols 600 --sparsity 0.97 --seed 6 --x-bands 16 -- --reps 2 --a-modes s1b ;;
    *) echo "unknown case $c" ;;
  esac
done
