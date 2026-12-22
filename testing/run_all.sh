#!/usr/bin/env bash
set -e

# =============================================================================
# run_all.sh — Execute all pre-compiled SpMV tests
# =============================================================================
# Run this on a COMPUTE NODE after compile_all.sh has finished on a login node.
# No container runtime needed — only cs_python (the simulator).
#
# Usage:
#   srun ./run_all.sh                       # run all compiled tests
#   srun ./run_all.sh --build-dir compiled_tests   # custom build dir
# =============================================================================

BUILD_DIR="compiled_tests"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    *)           echo "Unknown arg: $1"; exit 1 ;;
  esac
done

MANIFEST="$BUILD_DIR/manifest.tsv"
if [[ ! -f "$MANIFEST" ]]; then
  echo "ERROR: Manifest not found at $MANIFEST"
  echo "Run compile_all.sh first."
  exit 1
fi

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RESULTS_FILE="correctness_results_${TIMESTAMP}.csv"

echo "W,H,total_PEs,num_rows,num_cols,rows_per_PE,cols_per_PE,sparsity,seed,max_nnz,nnz,density,nnz_min,nnz_max,nnz_mean,load_imbalance,result,max_abs_error,spmv_cycles_min,spmv_cycles_max,spmv_cycles_mean,reduce_cycles_min,reduce_cycles_max,reduce_cycles_mean,total_cycles_min,total_cycles_max,total_cycles_mean,matrix_gen_s,ref_compute_s,partition_s,build_buf_s,h2d_s,kernel_s,d2h_s,total_s" > "$RESULTS_FILE"

PASS=0
FAIL=0
SKIP=0
ERRORS=()

total=$(tail -n +2 "$MANIFEST" | wc -l)

echo "============================================================"
echo " SpMV Test Runner (pre-compiled)"
echo " $total configs from $BUILD_DIR/"
echo " Results: $RESULTS_FILE"
echo "============================================================"
echo ""

while IFS=$'\t' read -r idx W H num_rows num_cols sparsity seed rows_per_PE cols_per_PE max_nnz out_dir; do
  # Skip header
  [[ "$idx" == "idx" ]] && continue

  total_PEs=$((W * H))

  # Check compilation output exists
  if [[ ! -f "$out_dir/out/out.json" ]]; then
    echo "SKIP idx=$idx: $out_dir/out/out.json not found (compilation failed?)"
    SKIP=$((SKIP + 1))
    continue
  fi

  echo "----------------------------------------"
  echo "[$idx] W=$W H=$H (${total_PEs} PEs) ${num_rows}x${num_cols} sp=$sparsity seed=$seed"
  echo "----------------------------------------"

  # Create a working directory for simulator artifacts
  work_dir="$out_dir/sim_work"
  rm -rf "$work_dir"
  mkdir -p "$work_dir"

  # Run the test
  output=$(cd "$work_dir" && \
    cs_python ../../run_test.py \
      --name "../out" \
      --sparsity "$sparsity" \
      --seed "$seed" \
      2>&1) || true

  echo "$output" | tail -20

  # --- Parse results ---
  if echo "$output" | grep -q "PASS: y = A @ x verified"; then
    result="PASS"
    max_abs_error="0"
    PASS=$((PASS + 1))
  else
    result="FAIL"
    max_abs_error=$(echo "$output" | grep -oP 'max abs error:\s+\K[0-9.e+-]+' || echo "N/A")
    FAIL=$((FAIL + 1))
    ERRORS+=("idx=$idx W=$W H=$H ${num_rows}x${num_cols} sp=$sparsity seed=$seed")
  fi

  # Parse metrics
  nnz=$(echo "$output"            | grep -oP 'nnz = \K[0-9]+'             | head -1)
  density=$(echo "$output"        | grep -oP 'density = \K[0-9.]+'        | head -1)
  nnz_min=$(echo "$output"        | grep -oP 'min=\K[0-9]+'               | head -1)
  nnz_max_pe=$(echo "$output"     | grep -oP 'max=\K[0-9]+'               | head -1)
  nnz_mean=$(echo "$output"       | grep -oP 'mean=\K[0-9.]+'             | head -1)
  load_imbalance=$(echo "$output" | grep -oP 'Load imbalance.*: \K[0-9.]+' | head -1)

  # TSC cycles
  spmv_min=$(echo "$output"   | grep -A3 "Local SpMV math" | grep -oP 'Min:\s+\K[0-9]+' | head -1)
  spmv_max=$(echo "$output"   | grep -A3 "Local SpMV math" | grep -oP 'Max:\s+\K[0-9]+' | head -1)
  spmv_mean=$(echo "$output"  | grep -A3 "Local SpMV math" | grep -oP 'Mean:\s+\K[0-9.]+' | head -1)
  red_min=$(echo "$output"    | grep -A3 "Network Reduction" | grep -oP 'Min:\s+\K[0-9]+' | head -1)
  red_max=$(echo "$output"    | grep -A3 "Network Reduction" | grep -oP 'Max:\s+\K[0-9]+' | head -1)
  red_mean=$(echo "$output"   | grep -A3 "Network Reduction" | grep -oP 'Mean:\s+\K[0-9.]+' | head -1)
  tot_min=$(echo "$output"    | grep -A3 "Total compute" | grep -oP 'Min:\s+\K[0-9]+' | head -1)
  tot_max=$(echo "$output"    | grep -A3 "Total compute" | grep -oP 'Max:\s+\K[0-9]+' | head -1)
  tot_mean=$(echo "$output"   | grep -A3 "Total compute" | grep -oP 'Mean:\s+\K[0-9.]+' | head -1)

  # Wall-clock timing
  matrix_gen_s=$(echo "$output"  | grep -oP 'Matrix load/gen:\s+\K[0-9.]+')
  ref_s=$(echo "$output"         | grep -oP 'Dense reference:\s+\K[0-9.]+')
  part_s=$(echo "$output"        | grep -oP 'Partition:\s+\K[0-9.]+'      | tail -1)
  buf_s=$(echo "$output"         | grep -oP 'Build buffers:\s+\K[0-9.]+'  | tail -1)
  h2d_s=$(echo "$output"         | grep -oP 'H2D transfer:\s+\K[0-9.]+'   | tail -1)
  kern_s=$(echo "$output"        | grep -oP 'Kernel launch:\s+\K[0-9.]+'  | tail -1)
  d2h_s=$(echo "$output"         | grep -oP 'D2H \(y_result\):\s+\K[0-9.]+' | tail -1)
  total_s=$(echo "$output"       | grep -oP 'Total Script Time:\s+\K[0-9.]+' | tail -1)

  # Write CSV row
  echo "${W},${H},${total_PEs},${num_rows},${num_cols},${rows_per_PE},${cols_per_PE},${sparsity},${seed},${max_nnz},${nnz:-},${density:-},${nnz_min:-},${nnz_max_pe:-},${nnz_mean:-},${load_imbalance:-},${result},${max_abs_error:-},${spmv_min:-},${spmv_max:-},${spmv_mean:-},${red_min:-},${red_max:-},${red_mean:-},${tot_min:-},${tot_max:-},${tot_mean:-},${matrix_gen_s:-},${ref_s:-},${part_s:-},${buf_s:-},${h2d_s:-},${kern_s:-},${d2h_s:-},${total_s:-}" >> "$RESULTS_FILE"

  echo "  => $result"
  echo ""

done < "$MANIFEST"

echo ""
echo "============================================================"
echo " Results: $PASS passed, $FAIL failed, $SKIP skipped"
echo " CSV: $RESULTS_FILE"
echo "============================================================"

if [[ ${#ERRORS[@]} -gt 0 ]]; then
  echo ""
  echo "Failed configs:"
  for err in "${ERRORS[@]}"; do
    echo "  $err"
  done
  exit 1
fi
