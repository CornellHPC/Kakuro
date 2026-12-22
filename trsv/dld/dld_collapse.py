#!/usr/bin/env python3
"""
dld_collapse.py — collapse the top levels of a GRG adjacency into one level (host only; the kernel is unchanged).

With (I - A)^{-1} = I + A + ... + A^(L-1), the last levels are thin, so replace them by
their reachability block. Rows above level `cut` then read only rows at or below `cut`:
    N = [[N_bb, 0], [N_tb, N_tt]]   (b = rows of level <= cut, t = rows above)
    y_t = (I - N_tt)^{-1} (N_tb y_b + b_t)        ->   N'_tb = (I - N_tt)^{-1} N_tb,  N'_tt = 0
Exact when b is zero on the top rows (GRG: b only on the sample rows, the planner's --b-sources). All top rows become
level cut + 1, so the solve needs cut + 2 rounds instead of L. The price is fill: N'_tb counts paths, so it is denser
than N_tb + N_tt, and its entries are path counts (1 everywhere only if paths between two rows are unique).

  python3 dld_collapse.py --file A.npz --cutoffs c.npy --study                  # nnz and path counts for every cut
  python3 dld_collapse.py --file A.npz --cutoffs c.npy --cut 12 --out pfx      # writes pfx_A.npz, pfx_cutoffs.npy
"""
import argparse
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)


def collapse(N, cut_rows, cut):
    """N: CSR with rows sorted by level, cut_rows: level cutoffs (len L + 1). Returns (N', cutoffs', info)."""
    K = N.shape[0]
    L = len(cut_rows) - 1
    assert 0 <= cut < L - 1
    a = int(cut_rows[cut + 1])                     # first top row
    Ntb = N[a:, :a].tocsr().astype(np.int64)
    Ntt = N[a:, a:].tocsr().astype(np.int64)
    nt = K - a
    X = sp.csr_matrix((nt, a), dtype=np.int64)
    # level by level: X[rows of level l] = Ntb[rows] + Ntt[rows, lower top rows] @ X
    for l in range(cut + 1, L):
        r0, r1 = int(cut_rows[l]) - a, int(cut_rows[l + 1]) - a
        if r1 == r0:
            continue
        blk = Ntb[r0:r1] + Ntt[r0:r1] @ X
        X = sp.vstack([X[:r0], blk, sp.csr_matrix((nt - r1, a), dtype=np.int64)]).tocsr()
    X.sum_duplicates()
    X.eliminate_zeros()
    before = int(Ntb.nnz + Ntt.nnz)
    info = dict(top_rows=nt, nnz_before=before, nnz_after=int(X.nnz), max_paths=int(X.data.max()) if X.nnz else 0,
                multi=int((X.data > 1).sum()), nnz_total_before=int(N.nnz), nnz_total_after=int(N.nnz - before + X.nnz),
                max_row=int(np.diff(X.indptr).max()) if X.nnz else 0)
    top = sp.hstack([X, sp.csr_matrix((nt, nt), dtype=np.int64)]).tocsr()
    Nn = sp.vstack([N[:a].astype(np.int64), top]).tocsr()
    cuts = np.r_[np.asarray(cut_rows[:cut + 2], dtype=np.int64), K]
    return Nn, cuts, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", required=True)
    ap.add_argument("--cutoffs", required=True)
    ap.add_argument("--cut", type=int, default=None, help="last level kept as is")
    ap.add_argument("--study", action="store_true")
    ap.add_argument("--min-cut", type=int, default=4)
    ap.add_argument("--out", default=None, help="prefix: writes <prefix>_A.npz and <prefix>_cutoffs.npy")
    a = ap.parse_args()
    N = sp.load_npz(a.file).tocsr()
    N.sum_duplicates()
    cut_rows = np.load(a.cutoffs).astype(np.int64)
    L = len(cut_rows) - 1
    sizes = np.diff(cut_rows)
    print(f"{a.file}: {N.shape[0]:,} rows, {N.nnz:,} nonzeros, {L} levels")
    if a.study:
        print("cut  rounds  top rows   top nnz before -> after   (x)    total nnz (x)    max paths  entries > 1  widest row")
        for cut in range(L - 2, a.min_cut - 1, -1):
            t = time.perf_counter()
            _, _, i = collapse(N, cut_rows, cut)
            print(f"{cut:3d}  {cut + 2:6d}  {i['top_rows']:8,}  {i['nnz_before']:12,} -> {i['nnz_after']:12,} "
                  f"({i['nnz_after'] / max(1, i['nnz_before']):5.2f})  {i['nnz_total_after']:12,} "
                  f"({i['nnz_total_after'] / i['nnz_total_before']:.3f})  {i['max_paths']:9d}  {i['multi']:11,}  "
                  f"{i['max_row']:10,}   [{time.perf_counter() - t:.0f}s]", flush=True)
            if i["nnz_total_after"] > 3 * i["nnz_total_before"]:
                print("  (stopping: more than 3x the nonzeros)")
                break
    if a.cut is not None and a.out:
        Nn, cuts, i = collapse(N, cut_rows, a.cut)
        valued = i["max_paths"] > 1
        data = Nn.data.astype(np.float32) if valued else np.ones(Nn.nnz, dtype=np.int8)
        sp.save_npz(a.out + "_A.npz", sp.csr_matrix((data, Nn.indices, Nn.indptr), shape=Nn.shape))
        np.save(a.out + "_cutoffs.npy", cuts)
        print(f"wrote {a.out}_A.npz ({Nn.nnz:,} nonzeros, {len(cuts) - 1} levels, {'path counts' if valued else 'binary'}) "
              f"and {a.out}_cutoffs.npy; info {i}")


if __name__ == "__main__":
    main()
