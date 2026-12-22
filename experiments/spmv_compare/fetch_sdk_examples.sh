#!/usr/bin/env bash
# Sparse-clone Cerebras/sdk-examples and keep only benchmarks/spmv-hypersparse.
#   ./fetch_sdk_examples.sh            -> sdk-examples/          (master; matches appliance SDK 2.10)
#   ./fetch_sdk_examples.sh v1.4.0     -> sdk-examples-v1.4.0/   (Perlmutter SDK 1.4.0; env.sh sets HS_REF)
set -e
cd "$(dirname "$0")"
REF=${1:-$HS_REF}
DIR=sdk-examples${REF:+-$REF}
if [[ -d $DIR/benchmarks/spmv-hypersparse ]]; then
  echo "$DIR already present"; exit 0
fi
git clone --depth 1 ${REF:+--branch "$REF"} --filter=blob:none --sparse https://github.com/Cerebras/sdk-examples.git "$DIR"
cd "$DIR"
git sparse-checkout set benchmarks/spmv-hypersparse
ls benchmarks/spmv-hypersparse
