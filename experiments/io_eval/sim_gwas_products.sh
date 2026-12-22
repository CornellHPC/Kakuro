#!/usr/bin/env bash
# Run inside the Cerebras SDK simulator image with a small, fresh output directory.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
mkdir "${1:?provide a fresh experiment directory}"
cd "$1"
run=$PWD
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python "$root/experiments/io_eval/check_gwas_products.py" prepare inputs
python "$root/trsv/dld/compile_dld.py" --local --S 4 --chunk 32 --file "$run/inputs/graph.npz" \
    --cutoffs "$run/inputs/cutoffs.npy" --outputs "$run/inputs/outputs.npy" --b-sources > compile.log 2>&1
python "$root/trsv/dld/run_dld_test.py" --name out --up-queries "$run/inputs/query.npz" \
    --query-apply --query-output products.npy > worker.log 2>&1
python "$root/experiments/io_eval/check_gwas_products.py" check products.npy
