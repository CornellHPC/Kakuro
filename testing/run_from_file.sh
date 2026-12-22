#!/usr/bin/env bash

set -e

if [[ "$1" == "-h" ]] || [[ "$1" == "--help" ]] || [[ -z "$1" ]]; then
  echo "Usage: $0 <matrix_file> <x_file> <out_file> [W] [H] [--debug|--debug-instr]"
  echo "  matrix_file: Path to .npz or .mtx sparse matrix"
  echo "  x_file:      Path to .npy input vector"
  echo "  out_file:    Path to write .npy output vector y = A @ x"
  echo "  W:           PE grid width / columns (default: 2)"
  echo "  H:           PE grid height / rows (default: 2)"
  exit 0
fi

matrix_file="$1"
x_file="$2"
out_file="$3"
W=${4:-2}
H=${5:-2}

if [[ ! -f "$matrix_file" ]]; then echo "Error: file not found: $matrix_file"; exit 1; fi
if [[ ! -f "$x_file" ]];     then echo "Error: file not found: $x_file";     exit 1; fi

# Parse debug flags
for arg in "$@"; do
  if [[ "$arg" == "--debug" ]]; then
    export APPTAINERENV_SIMFABRIC_DEBUG=landing,router
    export SIMFABRIC_DEBUG=landing,router
  elif [[ "$arg" == "--debug-instr" ]]; then
    export APPTAINERENV_SIMFABRIC_DEBUG=landing,router,inst_trace
    export SIMFABRIC_DEBUG=landing,router,inst_trace
  fi
done

rm -rf sim_outputs
mkdir -p sim_outputs

echo "Loading matrix from: $matrix_file"
echo "PE grid: W=$W, H=$H"

# Pre-compile: get max_nnz, num_rows, num_cols from the file
gen_output=$(python3 gen_matrix.py \
  --file "$matrix_file" \
  --W "$W" --H "$H" \
  --print_dims)

max_nnz=$(echo "$gen_output" | sed -n '1p')
num_rows=$(echo "$gen_output" | sed -n '2p')
num_cols=$(echo "$gen_output" | sed -n '3p')

rows_per_PE=$(python3 -c "import math; print(math.ceil($num_rows / $H))")
cols_per_PE=$(python3 -c "import math; print(math.ceil($num_cols / $W))")

echo "  num_rows=$num_rows num_cols=$num_cols"
echo "  rows_per_PE=$rows_per_PE cols_per_PE=$cols_per_PE"
echo "  max_nnz=$max_nnz"

# Compile (output into sim_outputs/out)
cslc --arch=wse2 $(realpath ../cerebras/layout.csl) \
  --fabric-dims=$(( (2 * 4) + $W )),$(( (2 * 1) + $H )) \
  --fabric-offsets=4,1 \
  --params=W:${W},H:${H},num_rows:${num_rows},num_cols:${num_cols} \
  --params=max_nnz:${max_nnz},rows_per_PE:${rows_per_PE},cols_per_PE:${cols_per_PE} \
  --params=MEMCPYH2D_DATA_1_ID:2 \
  --params=MEMCPYH2D_DATA_2_ID:3 \
  --params=MEMCPYD2H_DATA_1_ID:4 \
  -o sim_outputs/out --memcpy --channels 1

# Run production (cd into sim_outputs so simulator artifacts land there)
# Convert relative paths to absolute before cd
matrix_file_abs=$(realpath "$matrix_file")
x_file_abs=$(realpath "$x_file")
out_file_abs=$(realpath "$out_file")

cd sim_outputs
cs_python ../run_production.py --name out --matrix "$matrix_file_abs" --x "$x_file_abs" --out "$out_file_abs"