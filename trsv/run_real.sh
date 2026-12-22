#!/usr/bin/env bash
#
# run_real.sh — triangular solve on a real GRG: convert .grg -> adjacency (once), then run.
#
# Usage: ./run_real.sh <file.grg> <S> [compile flags...]
#   ./run_real.sh ../chr1.merged.igd.final.grg 755 --chunk 2048
#   TRSV_SOLVES=10 ./run_real.sh ../chr1.merged.igd.final.grg 320 --chunk 4096   # + per-solve I/O timing
#
# The conversion (pygrgl, ~1 us/edge, then height ordering) writes
#   <prefix>_A.npz  <prefix>_cutoffs.npy  <prefix>_meta.npz   next to the .grg
# and is skipped if they already exist. Needs ~10x nnz*8 bytes of RAM (chr1:
# 310 M edges -> ~25 GB); the partition planner then needs ~3x that, so run
# chr1 on the 188 GB usernode, not a laptop.
set -e
GRG=$(realpath "$1"); S=$2; shift 2
PREFIX="${GRG%.grg}"
cd "$(dirname "$0")"
if [[ ! -f "${PREFIX}_A.npz" || ! -f "${PREFIX}_cutoffs.npy" ]]; then
  echo "== converting $GRG -> ${PREFIX}_A.npz (this takes a while)"
  python3 grg_to_adj.py "$GRG" --out "$PREFIX"
fi
echo "== solve: S=$S file=${PREFIX}_A.npz $*"
./run_trsv.sh "$S" --file "${PREFIX}_A.npz" --cutoffs "${PREFIX}_cutoffs.npy" "$@"
