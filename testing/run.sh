#!/usr/bin/env bash
#
# run.sh — single SpMV run on the Cerebras WSE-3 (appliance mode).
#
# Converted from the old containerized simulator flow (`cslc` + local
# `cs_python`, which don't exist on the appliance node) to the Wafer-Scale
# Cluster flow:  compile.py (remote SdkCompiler, full-wafer --fabric-dims=762,1172)
# then launch.py (SdkLauncher on the real CS-3).  Same argument interface as
# before, so test_speed.sh / test_correctness.sh can call it unchanged; all the
# fields those scripts grep for still appear in stdout (compile.py prints
# rows_per_PE/cols_per_PE/max_nnz; run_test.py prints the timing + TSC blocks).
#
# Usage: ./run.sh W H num_rows num_cols sparsity [seed] [extra flags...]
#   Extra flags after seed are forwarded to BOTH compile.py and launch.py, e.g.:
#     ./run.sh 8 8 2000 10000 0.995 42 --permute
#     ./run.sh 8 8 2000 10000 0.995 42 --permute --permute-trials 20
#   (permute must go to both so max_nnz is sized on the same permuted matrix.)
#   For a SIMULATOR run instead of hardware:
#     python3 compile.py --sim --W .. --H .. --num_rows .. --num_cols .. --sparsity .. --seed ..
#     python3 launch.py --sparsity .. --seed ..

set -e

if [[ "$1" == "-h" ]] || [[ "$1" == "--help" ]]; then
  echo "Usage: $0 W H num_rows num_cols sparsity [seed] [--permute [--permute-trials N] [--permute-seed S]]"
  echo "  Compiles for WSE-3 (--fabric-dims=762,1172) and runs on the CS-3 appliance."
  exit 0
fi

W=${1:-2}
H=${2:-2}
num_rows=${3:-16}
num_cols=${4:-16}
sparsity=${5:-0.9}
seed=${6:-42}
EXTRA=( "${@:7}" )   # forwarded verbatim to compile.py AND launch.py (e.g. --permute)

echo "Config: W=$W H=$H num_rows=$num_rows num_cols=$num_cols sparsity=$sparsity seed=$seed ${EXTRA[*]}"

# 1) Remote compile for real hardware. compile.py computes max_nnz from the
#    matrix, compiles via SdkCompiler with the full WSE-3 fabric dimensions,
#    and writes artifact_path.json for launch.py.
python3 compile.py \
  --W "$W" --H "$H" \
  --num_rows "$num_rows" --num_cols "$num_cols" \
  --sparsity "$sparsity" --seed "$seed" "${EXTRA[@]}"

# 2) Launch on the CS-3 (stages + runs run_test.py on the appliance worker node).
python3 launch.py --sparsity "$sparsity" --seed "$seed" "${EXTRA[@]}"
