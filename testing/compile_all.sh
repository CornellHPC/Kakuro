#!/usr/bin/env bash
set -e

# =============================================================================
# compile_all.sh — Batch-compile all SpMV test configs
# =============================================================================
# Run this on a LOGIN NODE where cslc's container runtime works.
# It compiles every config and writes metadata so that run_all.sh
# can execute them on a compute node without needing cslc.
#
# Usage:
#   ./compile_all.sh                  # compile all configs
#   ./compile_all.sh --jobs 8         # parallel compilation (8 at a time)
#   ./compile_all.sh --arch wse2      # target architecture (default: wse2)
# =============================================================================

ARCH="wse2"
JOBS=1
LAYOUT_CSL=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --jobs)   JOBS="$2"; shift 2 ;;
    --arch)   ARCH="$2"; shift 2 ;;
    --layout) LAYOUT_CSL="$2"; shift 2 ;;
    *)        echo "Unknown arg: $1"; exit 1 ;;
  esac
done

# Auto-detect layout.csl
if [[ -z "$LAYOUT_CSL" ]]; then
  if [[ -f ../cerebras/layout.csl ]]; then
    LAYOUT_CSL=$(realpath ../cerebras/layout.csl)
  elif [[ -f ./layout.csl ]]; then
    LAYOUT_CSL=$(realpath ./layout.csl)
  else
    echo "ERROR: Cannot find layout.csl. Use --layout <path>"
    exit 1
  fi
fi

echo "Layout CSL: $LAYOUT_CSL"
echo "Architecture: $ARCH"
echo "Parallel jobs: $JOBS"

# ---- Config list (same as test_correctness.sh) ----
configs=(
  # Tiny (2x2 to 6x6)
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
  # Small (8x8 to 32x32)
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
  "2 2   16   16  0.0"
  "4 4   16   16  0.10"
  "2 8   16   16  0.20"
  "8 2   16   16  0.25"
  "4 8   16   16  0.15"
  "8 4   16   16  0.05"
  "3 3   17   19  0.10"
  "5 3   16   17  0.20"
  "3 5   19   16  0.15"
  "2 2   32   32  0.0"
  "4 4   32   32  0.10"
  "8 4   32   32  0.20"
  "4 8   32   32  0.25"
  "2 2   31   33  0.15"
  "5 3   29   31  0.20"
  # Medium (48 to 128)
  "3 3   48   48  0.0"
  "3 3   48   48  0.25"
  "6 3   48   48  0.10"
  "3 6   48   48  0.15"
  "5 5   50   50  0.20"
  "5 7   35   50  0.10"
  "7 5   50   35  0.25"
  "4 3   47   53  0.15"
  "3 4   53   47  0.20"
  "2 2   64   64  0.0"
  "4 4   64   64  0.10"
  "8 8   64   64  0.20"
  "8 4   64   64  0.25"
  "4 8   64   64  0.15"
  "3 3   63   65  0.10"
  "7 3   61   67  0.25"
  "5 5  100  100  0.0"
  "5 5  100  100  0.25"
  "2 5  100   50  0.10"
  "5 2   50  100  0.20"
  "3 7  101   99  0.15"
  "3 3  128  128  0.0"
  "4 4  128  128  0.10"
  "8 8  128  128  0.20"
  "8 4  128  128  0.25"
  "4 8  128  128  0.15"
  "5 5  127  129  0.20"
  # Larger (192 to 384)
  "4 4  192  192  0.0"
  "6 6  192  192  0.10"
  "8 6  192  192  0.25"
  "6 8  192  192  0.15"
  "4 6  256  256  0.0"
  "4 8  256  256  0.10"
  "8 8  256  256  0.20"
  "8 4  256  256  0.25"
  "5 5  257  253  0.20"
  "5 5  300  300  0.10"
  "6 5  300  300  0.25"
  "5 6  300  300  0.15"
  "8 8  300  300  0.20"
  "8 8  384  384  0.0"
  "8 6  384  384  0.25"
  "6 8  384  384  0.10"
  # Large (up to 512)
  "8 8  512  512  0.10"
  "8 8  512  512  0.20"
  "8 4  512  512  0.25"
  "4 8  512  512  0.15"
  "8 4  512  256  0.10"
  "4 8  256  512  0.20"
  "8 8  510  513  0.25"
  "8 8  513  510  0.10"
  "7 7  509  511  0.20"
)

BUILD_DIR="compiled_tests"
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

# Write manifest header
MANIFEST="$BUILD_DIR/manifest.tsv"
echo -e "idx\tW\tH\tnum_rows\tnum_cols\tsparsity\tseed\trows_per_PE\tcols_per_PE\tmax_nnz\tout_dir" > "$MANIFEST"

seed=100
total=${#configs[@]}

echo ""
echo "============================================================"
echo " Compiling $total configs into $BUILD_DIR/"
echo "============================================================"
echo ""

# --- Phase 1: compute max_nnz for all configs (fast, Python only) ---
echo "Phase 1: Computing max_nnz for all configs..."
declare -a compile_cmds=()
idx=0
for cfg in "${configs[@]}"; do
  read -r W H num_rows num_cols sparsity <<< "$cfg"

  rows_per_PE=$(python3 -c "import math; print(math.ceil($num_rows / $H))")
  cols_per_PE=$(python3 -c "import math; print(math.ceil($num_cols / $W))")

  max_nnz=$(python3 gen_matrix.py \
    --num_rows "$num_rows" --num_cols "$num_cols" \
    --W "$W" --H "$H" \
    --sparsity "$sparsity" --seed "$seed" 2>/dev/null) || {
    echo "  SKIP idx=$idx (gen_matrix.py failed): W=$W H=$H ${num_rows}x${num_cols} sp=$sparsity"
    seed=$((seed + 1))
    idx=$((idx + 1))
    continue
  }

  out_dir="$BUILD_DIR/test_$(printf '%03d' $idx)"

  # Record in manifest
  echo -e "${idx}\t${W}\t${H}\t${num_rows}\t${num_cols}\t${sparsity}\t${seed}\t${rows_per_PE}\t${cols_per_PE}\t${max_nnz}\t${out_dir}" >> "$MANIFEST"

  # Fabric dims: memcpy needs padding of 2*4 on x, 2*1 on y
  fabric_w=$(( (2 * 4) + W ))
  fabric_h=$(( (2 * 1) + H ))

  # Build the cslc command
  compile_cmds+=("cslc --arch=${ARCH} ${LAYOUT_CSL} \
    --fabric-dims=${fabric_w},${fabric_h} \
    --fabric-offsets=4,1 \
    --params=W:${W},H:${H},num_rows:${num_rows},num_cols:${num_cols} \
    --params=max_nnz:${max_nnz},rows_per_PE:${rows_per_PE},cols_per_PE:${cols_per_PE} \
    -o ${out_dir}/out --memcpy --channels 1 \
    && echo 'COMPILED idx=${idx} W=${W} H=${H} ${num_rows}x${num_cols} sp=${sparsity}' \
    || echo 'FAILED   idx=${idx} W=${W} H=${H} ${num_rows}x${num_cols} sp=${sparsity}'")

  seed=$((seed + 1))
  idx=$((idx + 1))
done

n_compile=${#compile_cmds[@]}
echo ""
echo "Phase 2: Compiling $n_compile configs (jobs=$JOBS)..."
echo ""

# --- Phase 2: run all cslc compilations ---
if [[ "$JOBS" -eq 1 ]]; then
  # Sequential
  for cmd in "${compile_cmds[@]}"; do
    eval "$cmd"
  done
else
  # Parallel via GNU parallel or xargs
  if command -v parallel &>/dev/null; then
    printf '%s\n' "${compile_cmds[@]}" | parallel -j "$JOBS" --halt never
  else
    # Fallback: background jobs with a semaphore
    running=0
    for cmd in "${compile_cmds[@]}"; do
      eval "$cmd" &
      running=$((running + 1))
      if [[ $running -ge $JOBS ]]; then
        wait -n 2>/dev/null || wait
        running=$((running - 1))
      fi
    done
    wait
  fi
fi

# --- Summary ---
compiled=$(find "$BUILD_DIR" -name "out.json" | wc -l)
echo ""
echo "============================================================"
echo " Compilation complete: $compiled / $n_compile succeeded"
echo " Manifest: $MANIFEST"
echo " Outputs:  $BUILD_DIR/test_NNN/out/"
echo "============================================================"
echo ""
echo "Next step: run tests on a compute node with:"
echo "  salloc -N 1 -q interactive -t 01:00:00 --constraint cpu --account=<acct>"
echo "  srun ./run_all.sh"
