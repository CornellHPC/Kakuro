#!/usr/bin/env bash

set -e

# =============================================================================
# test_correctness.sh — SpMV Correctness Suite
# =============================================================================
# Tests binary SpMV (A @ x, A is binary sparse) across matrix sizes from
# 2x2 up to 512x512, with various PE grid shapes and sparsity <= 25%.
#
# All configs are validated to fit within 48KB PE SRAM. gen_matrix.py will
# fail fast if a config exceeds memory.
#
# Results saved to a timestamped CSV with full timing and load-balance data.
#
# Format: "W H num_rows num_cols sparsity"
# =============================================================================

configs=(
  # -----------------------------------------------------------------
  # Tiny (2x2 to 6x6) — edge cases, minimal per-PE work
  # -----------------------------------------------------------------
  "2 2    2    2  0.0"
  "2 2    2    2  0.10"
  "2 2    3    3  0.0"
  "2 2    4    4  0.0"
  "2 2    5    5  0.15"
  "2 3    6    4  0.0"
  "3 2    4    6  0.15"
  "2 2    6    6  0.20"
  "3 3    6    6  0.25"
  "2 2    3    5  0.10"
  "3 2    5    7  0.20"
  "2 3    7    5  0.25"

  # -----------------------------------------------------------------
  # Small (8x8 to 32x32) — all fit on 2x2 easily
  # -----------------------------------------------------------------
  "2 2    8    8  0.0"
  "4 4    8    8  0.10"
  "2 4    8    8  0.20"
  "4 2    8    8  0.25"
  "2 2    8   16  0.0"
  "2 2   16    8  0.15"
  "2 4    8    4  0.10"
  "4 2    4    8  0.20"
  "2 2    9   11  0.10"
  "3 2   10   13  0.20"
  "2 3   13   10  0.15"
  "3 3   11   11  0.25"
  "3 3    9    9  0.0"
  "3 3    9    9  0.25"
  "5 3   15   10  0.10"
  "3 5   10   15  0.20"
  "3 7   21    9  0.15"
  "7 3    9   21  0.25"
  # 16x16
  "2 2   16   16  0.0"
  "4 4   16   16  0.10"
  "2 8   16   16  0.20"
  "8 2   16   16  0.25"
  "4 8   16   16  0.15"
  "8 4   16   16  0.05"
  "3 3   17   19  0.10"
  "5 3   16   17  0.20"
  "3 5   19   16  0.15"
  # 32x32
  "2 2   32   32  0.0"
  "4 4   32   32  0.10"
  "8 4   32   32  0.20"
  "4 8   32   32  0.25"
  "2 2   31   33  0.15"
  "5 3   29   31  0.20"

  # -----------------------------------------------------------------
  # Medium (48 to 128)
  # -----------------------------------------------------------------
  "3 3   48   48  0.0"
  "3 3   48   48  0.25"
  "6 3   48   48  0.10"
  "3 6   48   48  0.15"
  "5 5   50   50  0.20"
  "5 7   35   50  0.10"
  "7 5   50   35  0.25"
  "4 3   47   53  0.15"
  "3 4   53   47  0.20"
  # 64x64
  "2 2   64   64  0.0"
  "4 4   64   64  0.10"
  "8 8   64   64  0.20"
  "8 4   64   64  0.25"
  "4 8   64   64  0.15"
  "3 3   63   65  0.10"
  "7 3   61   67  0.25"
  # 100 range
  "5 5  100  100  0.0"
  "5 5  100  100  0.25"
  "2 5  100   50  0.10"
  "5 2   50  100  0.20"
  "3 7  101   99  0.15"
  # 128x128 (dense needs >=2x3 grid, sp=0.10 needs >=2x2)
  "3 3  128  128  0.0"
  "4 4  128  128  0.10"
  "8 8  128  128  0.20"
  "8 4  128  128  0.25"
  "4 8  128  128  0.15"
  "5 5  127  129  0.20"

  # -----------------------------------------------------------------
  # Larger (192 to 384)
  # -----------------------------------------------------------------
  # 192 (dense sp=0.0 needs ~4x4 grid)
  "4 4  192  192  0.0"
  "6 6  192  192  0.10"
  "8 6  192  192  0.25"
  "6 8  192  192  0.15"
  # 256 (sp=0.0 needs >=3x6, sp=0.10 needs >=2x8)
  "4 6  256  256  0.0"
  "4 8  256  256  0.10"
  "8 8  256  256  0.20"
  "8 4  256  256  0.25"
  "5 5  257  253  0.20"
  # 300
  "5 5  300  300  0.10"
  "6 5  300  300  0.25"
  "5 6  300  300  0.15"
  "8 8  300  300  0.20"
  # 384
  "8 8  384  384  0.0"
  "8 6  384  384  0.25"
  "6 8  384  384  0.10"

  # -----------------------------------------------------------------
  # Large (up to 512) — no sp=0.0 (doesn't fit). sp>=0.10 needs >=8x8
  # -----------------------------------------------------------------
  "8 8  512  512  0.10"
  "8 8  512  512  0.20"
  "8 4  512  512  0.25"
  "4 8  512  512  0.15"
  # Non-square
  "8 4  512  256  0.10"
  "4 8  256  512  0.20"
  # Non-divisible
  "8 8  510  513  0.25"
  "8 8  513  510  0.10"
  "7 7  509  511  0.20"
)

PASS=0
FAIL=0
ERRORS=()
seed=100

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RESULTS_FILE="correctness_results_${TIMESTAMP}.csv"

# CSV header — matches fields parsed below
echo "W,H,total_PEs,num_rows,num_cols,rows_per_PE,cols_per_PE,sparsity,seed,max_nnz,nnz,density,nnz_min,nnz_max,nnz_mean,load_imbalance,result,max_abs_error,matrix_gen_s,ref_compute_s,partition_s,build_buf_s,h2d_s,kernel_launch_s,d2h_y_s,d2h_tsc_s,total_script_s,spmv_cycles_min,spmv_cycles_max,spmv_cycles_mean,reduce_cycles_min,reduce_cycles_max,reduce_cycles_mean,total_cycles_min,total_cycles_max,total_cycles_mean" > "$RESULTS_FILE"

echo "============================================================"
echo " SpMV Correctness Test Suite"
echo " ${#configs[@]} configurations, sparsity <= 25%"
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
  matrix_gen_s=$(echo "$output"    | grep -oP 'Matrix load/gen:\s+\K[0-9.]+')
  ref_compute_s=$(echo "$output"   | grep -oP 'Dense reference:\s+\K[0-9.]+')
  partition_s=$(echo "$output"     | grep -oP 'Partition:\s+\K[0-9.]+' | tail -1)
  build_buf_s=$(echo "$output"     | grep -oP 'Build buffers:\s+\K[0-9.]+' | tail -1)
  h2d_s=$(echo "$output"           | grep -oP 'H2D transfer:\s+\K[0-9.]+' | tail -1)
  kernel_launch_s=$(echo "$output" | grep -oP 'Kernel launch:\s+\K[0-9.]+')
  d2h_y_s=$(echo "$output"         | grep -oP 'D2H \(y_result\):\s+\K[0-9.]+')
  d2h_tsc_s=$(echo "$output"       | grep -oP 'D2H \(timestamps\):\s+\K[0-9.]+')
  total_script_s=$(echo "$output"   | grep -oP 'Total Script Time:\s+\K[0-9.]+')

  # ---- TSC cycles ----
  # run_test.py prints three sections, each with Min/Max/Mean:
  #   "TSC cycles per PE (Local SpMV math):"
  #   "TSC cycles per PE (Network Reduction):"
  #   "TSC cycles per PE (Total compute):"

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
  exit 1
fi