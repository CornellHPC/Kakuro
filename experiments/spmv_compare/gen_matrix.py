#!/usr/bin/env python3
"""
gen_matrix.py — one matrix for both SpMV kernels.

Generates a GRG-like (uniform rows, heavy-tailed columns) or uniform binary
matrix, optionally applies the balanced row/column permutation for a W x H
block grid (so both kernels see the identical, already-balanced matrix), checks
the hypersparse kernel's u16 limits, and saves CSR .npz.

  python3 gen_matrix.py --rows 20000 --cols 100000 --sparsity 0.99 --dist grg \
                        --W 16 --H 16 --balance --out mat.npz
"""
import argparse
import math
import os
import sys

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "testing"))
from grg_gen import generate_grg_like, balanced_col_perm, balanced_row_perm   # noqa: E402
from spmv_utils import generate_binary_sparse, compute_max_nnz                 # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, required=True)
ap.add_argument("--cols", type=int, required=True)
ap.add_argument("--sparsity", type=float, default=0.99)
ap.add_argument("--dist", choices=["grg", "uniform"], default="grg")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--W", type=int, required=True)
ap.add_argument("--H", type=int, required=True)
ap.add_argument("--balance", action="store_true", help="balanced row+col permutation for the grid")
ap.add_argument("--out", required=True)
args = ap.parse_args()

if args.dist == "grg":
    A = generate_grg_like(args.rows, args.cols, density=1.0 - args.sparsity, seed=args.seed)
else:
    A = generate_binary_sparse(args.rows, args.cols, args.sparsity, args.seed)
A = A.tocsr().astype(np.float32)
if args.balance:
    A = A[balanced_row_perm(A.getnnz(axis=1), args.H), :]
    A = A[:, balanced_col_perm(A.getnnz(axis=0), args.W)]
    A = A.tocsr()
A.sort_indices()

max_nnz = compute_max_nnz(A, args.rows, args.cols, args.W, args.H)
bx = math.ceil(args.cols / args.W)
by = math.ceil(args.rows / args.H)
print(f"matrix {args.rows}x{args.cols} nnz={A.nnz:,} dist={args.dist} balance={args.balance}")
print(f"grid {args.W}x{args.H}: block {by}x{bx}, max nnz/PE={max_nnz}, mean={A.nnz/(args.W*args.H):.1f}")
# hypersparse memory model (their memory_usage.py), with exact per-PE counts of
# touched local columns/rows (vectorised): 6 B/nnz + 6 B/nz-col + 20 B x-buffers
# + 26 B/nz-row + 4 B dense y; must be < 46 KB
coo = A.tocoo()
pe = (coo.col // bx) * args.H + (coo.row // by)
nzcols = np.unique(pe.astype(np.int64) * args.cols + coo.col).size and \
    np.bincount(np.unique(pe.astype(np.int64) * args.cols + coo.col) // args.cols, minlength=args.W * args.H).max()
nzrows = np.bincount(np.unique(pe.astype(np.int64) * args.rows + coo.row) // args.rows, minlength=args.W * args.H).max()
lv = math.ceil(bx / args.H); lo = math.ceil(by / args.W)
hs_mem = 6 * max_nnz + 6 * nzcols + 20 * lv + 2 * nzrows + 24 * nzrows + 4 * lo
print(f"hypersparse memory/PE: {hs_mem:,} B of 47,104 (nz-cols {nzcols}, nz-rows {nzrows});  ours: {8*max_nnz:,} B indices")
bad = []
if hs_mem >= 46 * 1024:
    bad.append(f"hypersparse memory estimate {hs_mem:,} B >= 46 KB: use a larger grid or fewer nnz (~<4k nnz/PE)")
if args.H < 4:
    bad.append("hypersparse kernel needs prows (H) >= 4")
if bx >= 65535 or by >= 65535:
    bad.append(f"hypersparse u16 block limit: bx={bx} by={by} must be < 65535")
if max_nnz >= 65535:
    bad.append(f"hypersparse u16 local nnz limit: max_nnz={max_nnz}")
if max_nnz * args.W * args.H >= 2 ** 31:
    bad.append("our kernel: max_nnz*W*H >= 2^31 memcpy limit")
for b in bad:
    print("WARNING:", b)
sp.save_npz(args.out, A)
print("saved", args.out)
