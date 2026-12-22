#!/usr/bin/env python3
"""
test_preprocess_fast.py — preprocess_fast must reproduce Cerebras' preprocess.py exactly.

  python3 test_preprocess_fast.py

Random and GRG-like matrices, ragged block sizes, empty rows/columns/blocks, values and binary,
both memory layouts. Every array of every case must be identical (np.array_equal, padding included).
"""
import os
import sys

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "testing"))
from preprocess import preprocess              # noqa: E402  Cerebras' original
from preprocess_fast import preprocess_fast    # noqa: E402

KEYS = ["mat_vals_buf", "mat_rows_buf", "mat_col_loc_buf", "mat_col_len_buf", "mat_col_idx_buf",
        "y_rows_init_buf", "local_nnz", "local_nnz_cols", "local_nnz_rows"]


def check(A, fabx, faby, binary, lwh, name):
    A = A.tocsr().astype(np.float32); A.sort_indices()
    if binary:
        A.data[:] = 1.0
    nrows, ncols = A.shape
    Ac = A.tocsc(); Ac.sort_indices()
    ref = preprocess(nrows, ncols, A.nnz, fabx, faby, A.indptr, A.indices, Ac.indptr, Ac.indices, Ac.data)
    got = preprocess_fast(nrows, ncols, fabx, faby, Ac.indptr, Ac.indices,
                          vals=None if binary else Ac.data, lwh=lwh)
    bad = []
    for k in ("max_local_nnz", "max_local_nnz_cols", "max_local_nnz_rows"):
        if int(ref[k]) != int(got[k]):
            bad.append(f"{k} {ref[k]} != {got[k]}")
    for k in KEYS:
        a, b = np.asarray(ref[k]), np.asarray(got[k])
        if a.shape != b.shape or a.dtype != b.dtype or not np.array_equal(a, b):
            n = int((a != b).sum()) if a.shape == b.shape else -1
            bad.append(f"{k}: shape {a.shape}/{b.shape} dtype {a.dtype}/{b.dtype} differing {n}")
    print(f"{'PASS' if not bad else 'FAIL'}  {name}: {nrows}x{ncols} nnz={A.nnz} grid {fabx}x{faby} "
          f"binary={binary} lwh={lwh}" + ("".join("\n    " + x for x in bad)))
    return not bad


def main():
    rng = np.random.default_rng(7)
    ok = True
    cases = []
    for (m, n, d, fx, fy) in [(37, 53, 0.10, 4, 5), (60, 60, 0.05, 6, 4), (101, 997, 0.02, 7, 9),
                              (16, 16, 0.5, 4, 4), (200, 3000, 0.01, 8, 8), (5, 40, 0.3, 4, 4)]:
        cases.append((f"uniform d={d}", sp.random(m, n, density=d, random_state=rng, format="csr"), fx, fy))
    # empty rows, columns and whole blocks
    A = sp.random(80, 120, density=0.08, random_state=rng, format="lil")
    A[10:30, :] = 0; A[:, 50:90] = 0
    cases.append(("holes", A.tocsr(), 6, 5))
    cases.append(("all-zero", sp.csr_matrix((24, 36), dtype=np.float32), 4, 4))
    try:
        from grg_gen import generate_grg_like
        cases.append(("grg-like", generate_grg_like(400, 5000, density=0.0106, seed=3), 10, 8))
        cases.append(("grg-like 2", generate_grg_like(375 * 4, 3000 * 4, density=0.0005, seed=1), 4, 4))
    except Exception as e:   # noqa: BLE001
        print(f"(grg_gen unavailable: {e})")
    for name, A, fx, fy in cases:
        for binary in (False, True):
            for lwh in (False, True):
                ok &= check(A, fx, fy, binary, lwh, name)
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
