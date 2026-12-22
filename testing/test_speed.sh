#!/usr/bin/env bash

set -e

# =============================================================================
# test_speed.sh — SpMV Strong-Scaling Speed Suite
# =============================================================================
# Tests binary SpMV performance at large matrix sizes (512 to 4096) with
# high sparsity (>= 75%). Grid sizes are chosen to fit within 48KB PE SRAM.
#
# Strong-scaling groups: same matrix size tested at increasing PE counts.
#
# Results saved to timestamped CSV with full timing and load-balance data.
#
# Format: "W H num_rows num_cols sparsity"
# =============================================================================

configs=(
  # =================================================================
  # 512 × 512 — strong scaling (min grid ~5x5 at sp=0.75)
  # =================================================================
  "5  5   512  512  0.75"
  "6  6   512  512  0.75"
  "8  8   512  512  0.75"
  "10 10  512  512  0.75"
  "16 16  512  512  0.75"
  # Sparser → smaller grids feasible
  "3  3   512  512  0.90"
  "4  4   512  512  0.90"
  "6  6   512  512  0.90"
  "8  8   512  512  0.90"
  "2  2   512  512  0.95"
  "4  4   512  512  0.95"
  "8  8   512  512  0.95"
  # Asymmetric grids
  "4  8   512  512  0.90"
  "8  4   512  512  0.90"
  "3  5   512  512  0.85"
  "5  3   512  512  0.85"
  # Odd grids
  "7  7   512  512  0.85"
  "5  7   512  512  0.80"

  # =================================================================
  # 768 × 768 — strong scaling
  # =================================================================
  "8  8   768  768  0.75"
  "10 10  768  768  0.75"
  "12 12  768  768  0.75"
  "16 16  768  768  0.75"
  "6  6   768  768  0.90"
  "8  8   768  768  0.90"
  "12 12  768  768  0.90"
  "4  4   768  768  0.95"
  "6  6   768  768  0.95"
  "8  8   768  768  0.95"
  # Odd grids
  "7  7   768  768  0.85"
  "3  8   768  768  0.90"
  "8  3   768  768  0.90"

  # =================================================================
  # 1024 × 1024 — strong scaling (min ~9x9 at sp=0.75)
  # =================================================================
  "10 10 1024 1024  0.75"
  "12 12 1024 1024  0.75"
  "16 16 1024 1024  0.75"
  "20 20 1024 1024  0.75"
  "8  8  1024 1024  0.90"
  "10 10 1024 1024  0.90"
  "16 16 1024 1024  0.90"
  "4  4  1024 1024  0.95"
  "8  8  1024 1024  0.95"
  "16 16 1024 1024  0.95"
  # Asymmetric
  "8  16 1024 1024  0.90"
  "16  8 1024 1024  0.90"
  # Non-square matrix
  "8  8  1024  512  0.90"
  "8  8   512 1024  0.90"
  # Odd grids
  "7  7  1024 1024  0.90"
  "5  5  1024 1024  0.95"

  # =================================================================
  # 1500 × 1500 — strong scaling
  # =================================================================
  "16 16 1500 1500  0.75"
  "20 20 1500 1500  0.75"
  "10 10 1500 1500  0.90"
  "16 16 1500 1500  0.90"
  "20 20 1500 1500  0.90"
  "6  6  1500 1500  0.95"
  "10 10 1500 1500  0.95"
  "16 16 1500 1500  0.95"
  # Odd grids
  "5  5  1500 1500  0.95"
  "7  7  1500 1500  0.90"

  # =================================================================
  # 2048 × 2048 — strong scaling (min ~17x17 at sp=0.75)
  # =================================================================
  "20 20 2048 2048  0.75"
  "24 24 2048 2048  0.75"
  "32 32 2048 2048  0.75"
  "12 12 2048 2048  0.90"
  "16 16 2048 2048  0.90"
  "20 20 2048 2048  0.90"
  "32 32 2048 2048  0.90"
  "8  8  2048 2048  0.95"
  "12 12 2048 2048  0.95"
  "16 16 2048 2048  0.95"
  "32 32 2048 2048  0.95"
  # Asymmetric
  "16 32 2048 2048  0.90"
  "32 16 2048 2048  0.90"
  # Odd grids
  "7  7  2048 2048  0.95"

  # =================================================================
  # 3072 × 3072 — strong scaling (min ~20x32 at sp=0.75)
  # =================================================================
  "24 32 3072 3072  0.75"
  "32 32 3072 3072  0.75"
  "16 32 3072 3072  0.80"
  "20 32 3072 3072  0.80"
  "32 32 3072 3072  0.80"
  "12 32 3072 3072  0.85"
  "16 32 3072 3072  0.85"
  "32 32 3072 3072  0.85"
  "8  32 3072 3072  0.90"
  "12 32 3072 3072  0.90"
  "16 16 3072 3072  0.90"
  "32 32 3072 3072  0.90"
  "8   8 3072 3072  0.95"
  "16 16 3072 3072  0.95"
  "32 32 3072 3072  0.95"

  # =================================================================
  # 4096 × 4096 — strong scaling (sp=0.75 doesn't fit, start at 0.80)
  # =================================================================
  "32 32 4096 4096  0.80"
  "20 32 4096 4096  0.85"
  "24 32 4096 4096  0.85"
  "32 32 4096 4096  0.85"
  "16 32 4096 4096  0.90"
  "20 32 4096 4096  0.90"
  "32 32 4096 4096  0.90"
  "8  32 4096 4096  0.95"
  "16 16 4096 4096  0.95"
  "16 32 4096 4096  0.95"
  "32 32 4096 4096  0.95"
  # Odd grids
  "7  32 4096 4096  0.95"
)

PASS=0
FAIL=0
ERRORS=()
seed=200

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RESULTS_FILE="speed_results_${TIMESTAMP}.csv"

# CSV header — matches fields parsed below
echo "W,H,total_PEs,num_rows,num_cols,rows_per_PE,cols_per_PE,sparsity,seed,max_nnz,nnz,density,nnz_min,nnz_max,nnz_mean,load_imbalance,result,max_abs_error,matrix_gen_s,ref_compute_s,partition_s,build_buf_s,h2d_s,kernel_launch_s,d2h_y_s,d2h_tsc_s,total_script_s,spmv_cycles_min,spmv_cycles_max,spmv_cycles_mean,reduce_cycles_min,reduce_cycles_max,reduce_cycles_mean,total_cycles_min,total_cycles_max,total_cycles_mean" > "$RESULTS_FILE"

echo "============================================================"
echo " SpMV Strong-Scaling Speed Suite"
echo " ${#configs[@]} configurations, sparsity >= 75%"
echo " Results: $RESULTS_FILE"
echo "============================================================"
echo ""

for cfg in "${configs[@]}"; do
  read -r W H num_rows num_cols sparsity <<< "$cfg"
  total_PEs=$((W * H))
  echo "========================================"
  echo "Testing W=$W H=$H (${total_PEs} PEs) ${num_rows}x${num_cols} sparsity=$sparsity seed=$seed"
  echo "========================================"

  output=$(./run.sh "$W" "$H" "$num_rows" "$num_cols" "$sparsity" "$seed" 2>&1) || true
  echo "$output"

  # ---- Result / correctness ----
  if echo "$output" | grep -q "PASS: y = A @ x verified"; then
    result="PASS"
    max_abs_error="0"
    PASS=$((PASS + 1))
  else
    result="FAIL"
    max_abs_error=$(echo "$output" | grep -oP 'max abs error:\s+\K[0-9.e+-]+' || echo "")
    FAIL=$((FAIL + 1))
    ERRORS+=("W=$W H=$H ${num_rows}x${num_cols} sparsity=$sparsity seed=$seed")
  fi

  # ---- PE config ----
  rows_per_PE=$(echo "$output"    | grep -oP 'rows_per_PE=\K[0-9]+'       | head -1)
  cols_per_PE=$(echo "$output"    | grep -oP 'cols_per_PE=\K[0-9]+'       | head -1)
  max_nnz=$(echo "$output"        | grep -oP 'max_nnz=\K[0-9]+'           | head -1)

  # ---- Matrix stats ----
  nnz=$(echo "$output"            | grep -oP 'nnz = \K[0-9]+'             | head -1)
  density=$(echo "$output"        | grep -oP 'density = \K[0-9.]+'        | head -1)

  # ---- Per-PE nnz stats (from "Per-PE nnz:" line) ----
  nnz_min=$(echo "$output"        | grep 'Per-PE nnz' | grep -oP 'min=\K[0-9]+')
  nnz_max_pe=$(echo "$output"     | grep 'Per-PE nnz' | grep -oP 'max=\K[0-9]+')
  nnz_mean=$(echo "$output"       | grep 'Per-PE nnz' | grep -oP 'mean=\K[0-9.]+')
  load_imbalance=$(echo "$output" | grep -oP 'Load imbalance.*: \K[0-9.]+' | head -1)

  # ---- Wall-clock timing (from "Timing Summary" section) ----
  # Patterns match run_test.py output exactly
  matrix_gen_s=$(echo "$output"   | grep -oP 'Matrix load/gen:\s+\K[0-9.]+')
  ref_compute_s=$(echo "$output"  | grep -oP 'Dense reference:\s+\K[0-9.]+')
  partition_s=$(echo "$output"    | grep -oP 'Partition:\s+\K[0-9.]+' | tail -1)
  build_buf_s=$(echo "$output"    | grep -oP 'Build buffers:\s+\K[0-9.]+' | tail -1)
  h2d_s=$(echo "$output"          | grep -oP 'H2D transfer:\s+\K[0-9.]+' | tail -1)
  kernel_launch_s=$(echo "$output" | grep -oP 'Kernel launch:\s+\K[0-9.]+')
  d2h_y_s=$(echo "$output"        | grep -oP 'D2H \(y_result\):\s+\K[0-9.]+')
  d2h_tsc_s=$(echo "$output"      | grep -oP 'D2H \(timestamps\):\s+\K[0-9.]+')
  total_script_s=$(echo "$output"  | grep -oP 'Total Script Time:\s+\K[0-9.]+')

  # ---- TSC cycles ----
  # run_test.py prints three sections, each with Min/Max/Mean:
  #   "TSC cycles per PE (Local SpMV math):"
  #   "TSC cycles per PE (Network Reduction):"
  #   "TSC cycles per PE (Total compute):"
  # We extract each section's values using the section header as anchor.

  # SpMV math cycles
  spmv_block=$(echo "$output" | grep -A3 'Local SpMV math')
  spmv_cycles_min=$(echo "$spmv_block"  | grep -oP 'Min:\s+\K[0-9]+')
  spmv_cycles_max=$(echo "$spmv_block"  | grep -oP 'Max:\s+\K[0-9]+')
  spmv_cycles_mean=$(echo "$spmv_block" | grep -oP 'Mean:\s+\K[0-9.]+')

  # Network Reduction cycles
  reduce_block=$(echo "$output" | grep -A3 'Network Reduction')
  reduce_cycles_min=$(echo "$reduce_block"  | grep -oP 'Min:\s+\K[0-9]+')
  reduce_cycles_max=$(echo "$reduce_block"  | grep -oP 'Max:\s+\K[0-9]+')
  reduce_cycles_mean=$(echo "$reduce_block" | grep -oP 'Mean:\s+\K[0-9.]+')

  # Total compute cycles
  total_block=$(echo "$output" | grep -A3 'Total compute')
  total_cycles_min=$(echo "$total_block"  | grep -oP 'Min:\s+\K[0-9]+')
  total_cycles_max=$(echo "$total_block"  | grep -oP 'Max:\s+\K[0-9]+')
  total_cycles_mean=$(echo "$total_block" | grep -oP 'Mean:\s+\K[0-9.]+')

  # ---- Write CSV row ----
  echo "${W},${H},${total_PEs},${num_rows},${num_cols},${rows_per_PE:-},${cols_per_PE:-},${sparsity},${seed},${max_nnz:-},${nnz:-},${density:-},${nnz_min:-},${nnz_max_pe:-},${nnz_mean:-},${load_imbalance:-},${result},${max_abs_error:-},${matrix_gen_s:-},${ref_compute_s:-},${partition_s:-},${build_buf_s:-},${h2d_s:-},${kernel_launch_s:-},${d2h_y_s:-},${d2h_tsc_s:-},${total_script_s:-},${spmv_cycles_min:-},${spmv_cycles_max:-},${spmv_cycles_mean:-},${reduce_cycles_min:-},${reduce_cycles_max:-},${reduce_cycles_mean:-},${total_cycles_min:-},${total_cycles_max:-},${total_cycles_mean:-}" >> "$RESULTS_FILE"

  echo "${result}: W=$W H=$H (${total_PEs} PEs) ${num_rows}x${num_cols} sparsity=$sparsity"
  seed=$((seed + 1))
done

echo ""
echo "============================================================"
echo " Results: $PASS passed, $FAIL failed out of ${#configs[@]} configs"
echo " CSV: $RESULTS_FILE"
echo "============================================================"
if [[ ${#ERRORS[@]} -gt 0 ]]; then
  echo "Failed configs:"
  for err in "${ERRORS[@]}"; do
    echo "  $err"
  done
fi

echo ""
echo "Results saved to $RESULTS_FILE"
echo ""
echo "Quick analysis with pandas:"
echo "  import pandas as pd"
echo "  df = pd.read_csv('$RESULTS_FILE')"
echo "  # Strong scaling: fixed matrix size, varying PEs"
echo "  sub = df[(df.num_rows==1024) & (df.num_cols==1024) & (df.sparsity==0.90)]"
echo "  sub.plot(x='total_PEs', y='total_cycles_mean', marker='o')"