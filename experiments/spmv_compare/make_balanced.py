#!/usr/bin/env python3
"""
make_balanced.py — the matrix our SpMV actually runs on, written out for Cerebras' kernel.

Our driver (testing/compile.py, run_test.py with --balance-rows --balance-cols, K=1, as in the
paper) never materializes the balanced matrix: it remaps indices with grg_gen.balanced_row_perm
(H groups, row degrees) and balanced_col_perm (W groups, column degrees). spmv-hypersparse has no
balancing, so it gets the same balanced matrix as a file: B = A[rp][:, cp]. Both kernels then see
the same per-PE blocks (same nnz per PE).

  python3 make_balanced.py --matrix $DATA/matrices/grg_strong.npz --W 189 --H 292 --out B.npz

Writes CSC, sorted, int8 values (all 1: the matrices are binary), uncompressed npz. Prints the
per-block max nnz (equals our max_nnz) as a cross-check.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "testing"))
from grg_gen import balanced_col_perm, balanced_row_perm   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", required=True)
    ap.add_argument("--W", type=int, required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.perf_counter()
    A = sp.load_npz(a.matrix).tocsr()
    m, n = A.shape
    print(f"{a.matrix}: {m}x{n} nnz={A.nnz:,} ({time.perf_counter()-t0:.0f}s)", flush=True)
    rp = balanced_row_perm(A.getnnz(axis=1), a.H)
    cp = balanced_col_perm(A.getnnz(axis=0), a.W)
    B = A[rp]                                   # rows: new row i = old row rp[i]
    del A
    col_map = np.empty(n, dtype=np.int32)
    col_map[cp] = np.arange(n, dtype=np.int32)  # columns: new col j = old col cp[j]
    B.indices = col_map[B.indices]
    B.data = np.ones(B.nnz, dtype=np.int8)
    B.has_sorted_indices = False
    C = B.tocsc()
    del B
    C.sort_indices()
    # per-block nnz with the kernels' partition (ceil-sized blocks)
    bx, by = math.ceil(n / a.W), math.ceil(m / a.H)
    mx = 0
    for cb in range(a.W):
        s, e = C.indptr[cb * bx], C.indptr[min(n, (cb + 1) * bx)]
        if e > s:
            mx = max(mx, int(np.bincount(C.indices[s:e] // by, minlength=a.H).max()))
    sp.save_npz(a.out, C, compressed=False)
    print(f"wrote {a.out}: CSC int8, {os.path.getsize(a.out)/1e9:.2f} GB; grid {a.W}x{a.H}, block {by}x{bx}, "
          f"max nnz per PE {mx:,} ({time.perf_counter()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
