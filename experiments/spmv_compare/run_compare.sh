#!/usr/bin/env bash
# run_compare.sh — generate one matrix, run our SpMV and Cerebras' spmv-hypersparse on it, compare.
# Usage: ./run_compare.sh W H rows cols sparsity [grg|uniform] [--sim|--local] [--channels N]
#   REPS (default 1): repeated x on / kernel / y off per driver, A resident (RESULT_E2E lines)
#   --local: local cslc + cs_python (Perlmutter SDK container; source trsv/sdk_tools/env.sh,
#            ./fetch_sdk_examples.sh $HS_REF once)
set -e -o pipefail
W=$1; H=$2; R=$3; C=$4; SP=$5; DIST=${6:-grg}; shift 6 || shift $#
EXTRA=("$@")
cd "$(dirname "$0")"
LOGDIR="${LOGS:-$HOME/kakuro/logs}"; mkdir -p "$LOGDIR"
STAMP=$(date +%Y%m%d_%H%M%S)
M="mat_${R}x${C}_${DIST}_${W}x${H}.npz"
python3 gen_matrix.py --rows "$R" --cols "$C" --sparsity "$SP" --dist "$DIST" --W "$W" --H "$H" --balance --out "$M"
echo "== ours"
REPS=${REPS:-1} ./run_ours.sh "$W" "$H" "$M" "${EXTRA[@]}" 2>&1 | tee "$LOGDIR/spmvcmp_ours_${STAMP}.log"
echo "== hypersparse"
python3 run_hypersparse.py --matrix "$M" --W "$W" --H "$H" --weight-one --reps "${REPS:-1}" "${EXTRA[@]}" 2>&1 | tee "$LOGDIR/spmvcmp_hs_${STAMP}.log"
echo "== compare"
python3 compare.py "$LOGDIR/spmvcmp_ours_${STAMP}.log" "$LOGDIR/spmvcmp_hs_${STAMP}.log" | tee "$LOGDIR/spmvcmp_table_${STAMP}.log"
