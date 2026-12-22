#!/usr/bin/env python3
"""
predict.py — Predict WSE-3 SpMV cycles and runtime before running the kernel.

Uses the empirically derived model:
    T_total = max_nnz_per_PE * 15 + 37 + rows_per_PE + 6*(W-1)
               └─ local SpMV ──┘  └─┘  └──── reduction ───────┘
                                  overhead

Usage (mirrors run.sh arguments):
    python3 predict.py W H num_rows num_cols sparsity [seed]
    python3 predict.py W H num_rows num_cols sparsity [seed] --file matrix.npz

Examples:
    python3 predict.py 4 4 1024 1024 0.9
    python3 predict.py 8 8 1000 10000 0.9 42 --file ../chr21_small.npz
"""

import sys
import math
import argparse
from spmv_utils import generate_binary_sparse, compute_max_nnz, load_csr_from_file

# Local-SpMV constants, measured on real WSE-3 hardware. They depend on the COMPILER,
# not the chip (experiments/sdk_map_codegen):
#   SDK 2.10 builds (appliance / usernode cslc): T_local = 18*max_nnz + 46, to the cycle on
#     all 17 hardware runs of 2026-07 (strong, weak, real matrix, W=189..755).
#   SDK 1.4.0 builds (Perlmutter cslc):          T_local = 16*max_nnz + 44 on the CS-3
#     (all 10 paper configs + 8x8); 16*n + 46 on both simulators.
# Same 12-instruction @map loop; 2.10 forms both the x and y addresses in the one pointer
# register R6, so the y load waits for its own address after the x load (two
# address->load stalls instead of one). An earlier note blaming WSE-2 + the
# simulator for 16/44 was wrong: both simulators reproduce 16 for 1.4.0 binaries and
# 18 for 2.10 binaries. Use 16/44 to predict an SDK 1.4.0 build.
#   Byte-offset @map (kernel param RCB = 1, compile.py's default; one u32 row*4 | col*4 << 16 per
#     nonzero): T_local = 15*max_nnz + 37 on the CS-3 (SDK 2.10.1 container builds: 8x8 max_nnz 856
#     local max 12,877; weak rho=1 755x1170 max_nnz 2,389 local max 35,872), 15*n + 39 on the 2.10.1 simulator.
#     For an RCB = 0 build use 18 / 46.
CYCLES_PER_NNZ  = 15
MAP_OVERHEAD    = 37       # fixed @map loop setup cost (cycles)
CLOCK_HZ        = 850e6    # WSE-3 assumed clock (same as WSE-2 — unconfirmed)

# T_reduce original model: rows_per_PE + 6*(W-1)
REDUCE_HOP_COST  = 6
REDUCE_ROW_COEFF = 1.0
REDUCE_CONST     = 0.0

# T_reduce fitted model (lstsq over 15 measurements):
#   T_reduce = 0.925*rows_per_PE + 6.446*(W-1) + 47.872
REDUCE_HOP_COST_FIT  = 6.446
REDUCE_ROW_COEFF_FIT = 0.925
REDUCE_CONST_FIT     = 47.872

# T_reduce new model: rows_per_PE + 4*(W-1) + 50
#   hop cost lowered to 4 (pipeline efficiency at large W),
#   +50 constant captures fixed reduction startup overhead
REDUCE_HOP_COST_NEW  = 4
REDUCE_ROW_COEFF_NEW = 1.0
REDUCE_CONST_NEW     = 50


def model_cycles(W, H, num_rows, max_nnz):
    """The model, given only grid + rows + the fullest PE's nnz.

    Returns a dict with T_local, the three T_reduce variants and their totals.
    No matrix needed (max_nnz is given), so analysis scripts can import it.
    """
    rows_per_PE = math.ceil(num_rows / H)
    T_local       = max_nnz * CYCLES_PER_NNZ + MAP_OVERHEAD
    T_reduce_orig = REDUCE_ROW_COEFF     * rows_per_PE + REDUCE_HOP_COST     * (W - 1) + REDUCE_CONST
    T_reduce_fit  = REDUCE_ROW_COEFF_FIT * rows_per_PE + REDUCE_HOP_COST_FIT * (W - 1) + REDUCE_CONST_FIT
    T_reduce_new  = REDUCE_ROW_COEFF_NEW * rows_per_PE + REDUCE_HOP_COST_NEW * (W - 1) + REDUCE_CONST_NEW
    return dict(rows_per_PE=rows_per_PE,
                T_local=T_local,
                T_reduce_orig=T_reduce_orig,
                T_reduce_fit=T_reduce_fit,
                T_reduce_new=T_reduce_new,
                T_total_orig=T_local + T_reduce_orig,
                T_total_fit=T_local + T_reduce_fit,
                T_total_new=T_local + T_reduce_new)


def predict(W, H, num_rows, num_cols, sparsity, seed, matrix_file):
    rows_per_PE = math.ceil(num_rows / H)
    cols_per_PE = math.ceil(num_cols / W)
    num_PEs     = W * H

    # --- Load or generate matrix, compute per-PE nnz stats ---
    if matrix_file:
        print(f"Loading matrix from: {matrix_file}")
        A = load_csr_from_file(matrix_file)
        num_rows_actual = A.shape[0]
        num_cols_actual = A.shape[1]
        total_nnz = A.nnz
        density   = total_nnz / (num_rows_actual * num_cols_actual)
    else:
        print(f"Generating synthetic matrix (sparsity={sparsity}, seed={seed})")
        A = generate_binary_sparse(num_rows, num_cols, sparsity, seed)
        total_nnz = A.nnz
        density   = total_nnz / (num_rows * num_cols)

    max_nnz  = compute_max_nnz(A, num_rows, num_cols, W, H)
    mean_nnz = total_nnz / num_PEs
    imbalance = max_nnz / mean_nnz

    # --- Model ---
    m = model_cycles(W, H, num_rows, max_nnz)
    T_local       = m["T_local"]
    T_reduce_orig = m["T_reduce_orig"]
    T_reduce_fit  = m["T_reduce_fit"]
    T_reduce_new  = m["T_reduce_new"]
    T_total_orig  = m["T_total_orig"]
    T_total_fit   = m["T_total_fit"]
    T_total_new   = m["T_total_new"]

    runtime_orig_us  = T_total_orig / CLOCK_HZ * 1e6
    runtime_fit_us   = T_total_fit  / CLOCK_HZ * 1e6
    runtime_new_us   = T_total_new  / CLOCK_HZ * 1e6
    throughput_gnnz  = total_nnz / (T_total_new / CLOCK_HZ) / 1e9
    throughput_tnnz  = throughput_gnnz / 1e3

    # --- Output ---
    print()
    print("=" * 60)
    print(" WSE-3 SpMV Prediction")
    print("=" * 60)
    print(f"  Grid:           W={W} x H={H} ({num_PEs} PEs)")
    print(f"  Matrix:         {num_rows} x {num_cols}")
    print(f"  Per PE:         {rows_per_PE} rows x {cols_per_PE} cols")
    print(f"  Total nnz:      {total_nnz:,}")
    print(f"  Density:        {density:.4%}")
    print()
    print(f"  Mean nnz/PE:    {mean_nnz:,.1f}")
    print(f"  Max  nnz/PE:    {max_nnz:,}  (imbalance {imbalance:.3f})")
    print()
    print(f"  T_local  = {max_nnz} x {CYCLES_PER_NNZ} + {MAP_OVERHEAD} = {T_local:,} cycles")
    print()
    print(f"  T_reduce (original): {rows_per_PE:.0f} + 6x{W-1} = {T_reduce_orig:.0f} cycles")
    print(f"  T_reduce (new):      {rows_per_PE:.0f} + 4x{W-1} + 50 = {T_reduce_new:.0f} cycles")
    print(f"  T_reduce (fitted):   0.925x{rows_per_PE} + 6.446x{W-1} + 48 = {T_reduce_fit:.1f} cycles")
    print()
    print(f"  {'Model':<12}  {'T_reduce':>10}  {'T_total':>10}  {'Runtime':>10}")
    print(f"  {'-'*12}  {'-'*10}  {'-'*10}  {'-'*10}")
    print(f"  {'Original':<12}  {T_reduce_orig:>10.0f}  {T_total_orig:>10.0f}  {runtime_orig_us:>9.2f}µs")
    print(f"  {'New':<12}  {T_reduce_new:>10.0f}  {T_total_new:>10.0f}  {runtime_new_us:>9.2f}µs")
    print(f"  {'Fitted':<12}  {T_reduce_fit:>10.1f}  {T_total_fit:>10.1f}  {runtime_fit_us:>9.2f}µs")
    print()
    print(f"  Predicted max local SpMV:  {T_local:,} cycles")
    print(f"  Throughput (new):          {throughput_gnnz:.2f} Gnnz/s  ({throughput_tnnz:.4f} Tnnz/s)")
    print()
    print("  Compare against kernel output:")
    print(f"    TSC cycles (Local SpMV) Max  ~= {T_local:,}")
    print(f"    TSC cycles (Total)      Max  ~= {T_total_new:.0f}  (new) / {T_total_orig:.0f}  (original)")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("W",        type=int)
    parser.add_argument("H",        type=int)
    parser.add_argument("num_rows", type=int)
    parser.add_argument("num_cols", type=int)
    parser.add_argument("sparsity", type=float)
    parser.add_argument("seed",     type=int, nargs="?", default=42)
    parser.add_argument("--file",   type=str, default=None,
                        help="Load real matrix from .npz file instead of generating synthetic")
    args = parser.parse_args()

    predict(args.W, args.H, args.num_rows, args.num_cols,
            args.sparsity, args.seed, args.file)


if __name__ == "__main__":
    main()
