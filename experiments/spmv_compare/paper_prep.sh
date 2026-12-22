#!/usr/bin/env bash
# paper_prep.sh — on the Neocortex usernode (where the paper's matrices live, $DATA/matrices): build
# parameters for both SpMV kernels at the paper's strong/weak scaling configurations, without
# compiling (compile on Perlmutter: compile_paper.sh). One dir per kernel and config under $OUT:
#   spmv_<kind>_a<alpha>_ch<C>/artifact_path.json   ours: testing/compile.py --params-only with the
#       paper's flags (--file <matrix> --balance-cols --balance-rows --K 1), full-wafer cslc args
#   hs_<kind>_a<alpha>_ch<C>/artifact_path.json     theirs: run_hypersparse.py --params-only on the
#       same balanced matrix, written once per grid by make_balanced.py to $BAL
# Configs (paper Table 1): grid = round(alpha * (755, 1170)), alpha in 0.25 0.5 0.75 0.9 1.0;
# strong = grg_strong.npz (32,000 x 400,000, 145.1 M nnz); weak = grg_weak_a<alpha>.npz
# (100 x 1,940 per PE). Override with CONFIGS="strong:0.25 weak:1.0 ...", channels with CH.
set -u -o pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
OUT=${OUT:-$REPO/trsv/offq/paper}
MAT=${MAT:-${DATA:-$HOME/kakuro/data}/matrices}
BAL=${BAL:-$MAT/hs_balanced}
CH=${CH:-16}
CONFIGS=${CONFIGS:-"strong:0.25 strong:0.5 strong:0.75 strong:0.9 strong:1.0 weak:0.25 weak:0.5 weak:0.75 weak:0.9 weak:1.0"}
mkdir -p "$OUT" "$BAL"
echo "paper_prep: OUT=$OUT MAT=$MAT BAL=$BAL CH=$CH  $(date -u +%FT%TZ)  $(hostname)"
for cfg in $CONFIGS; do
  kind=${cfg%%:*}; a=${cfg#*:}
  read -r W H < <(python3 -c "import sys;a=float(sys.argv[1]);print(round(755*a),round(1170*a))" "$a")
  if [[ $kind == strong ]]; then M=$MAT/grg_strong.npz; else M=$MAT/grg_weak_a$a.npz; fi
  tag=${kind}_a${a}_ch${CH}
  echo "== $tag  grid ${W}x${H}  matrix $(basename "$M")  $(date -u +%T)"
  # ours
  d=$OUT/spmv_$tag; mkdir -p "$d"
  if (cd "$d" && python3 "$REPO/testing/compile.py" --W "$W" --H "$H" --file "$M" --balance-cols --balance-rows \
        --K 1 --channels "$CH" --local-hw --params-only) > "$d.log" 2>&1 < /dev/null; then
    echo "   ours:   $(grep -o 'max_nnz=[0-9]*' "$d.log" | head -1)"
  else echo "   ours:   FAIL (see $d.log)"; tail -3 "$d.log" | sed 's/^/     /'; fi
  # theirs
  B=$BAL/${kind}_${W}x${H}.npz
  if [[ ! -f $B ]]; then
    python3 "$HERE/make_balanced.py" --matrix "$M" --W "$W" --H "$H" --out "$B" > "$B.log" 2>&1 < /dev/null \
      || { echo "   theirs: FAIL balancing (see $B.log)"; continue; }
  fi
  echo "   balanced: $(grep -o 'max nnz per PE [0-9,]*' "$B.log")"
  d=$OUT/hs_$tag; mkdir -p "$d"
  if (cd "$d" && python3 "$HERE/run_hypersparse.py" --matrix "$B" --W "$W" --H "$H" --channels "$CH" \
        --weight-one --local-hw --params-only --name out_hs) > "$d.log" 2>&1 < /dev/null; then
    echo "   theirs: $(grep -E '^preprocess' "$d.log" | cut -c1-120); $(grep -o 'memory per PE: [0-9,]* B' "$d.log")"
  else echo "   theirs: FAIL (see $d.log)"; tail -3 "$d.log" | sed 's/^/     /'; fi
done
echo "paper_prep done $(date -u +%FT%TZ)"
