#!/usr/bin/env python3
"""
split_matrix.py — Split a large matrix into K balanced column blocks for a K-pass
SpMV (the real chr21 matrix is too big to fit all-resident on the WSE-3).

y = A x = sum_k  A_k x_k    where A_k are column blocks.

Columns are first balanced across W*K groups (heavy-tailed columns), then grouped
into K contiguous blocks so each block is ~equal nnz (block-level balance) and its
columns are in balanced order. Each block is saved as its own .npz that
`run.sh --file` runs like any other matrix; sum the per-pass TSC cycles for the
full-matrix time.

Usage:
  python3 split_matrix.py --file $DATA/chr21_200k.npz --W 755 --K 2 --outdir $DATA/matrices/official

NOTE: loading + splitting a multi-billion-nnz matrix is heavy (tens of GB RAM,
minutes). Run on the usernode (188 GB) inside tmux.
"""

import argparse
import math
import os

import numpy as np  # noqa: F401  (imported for parity / possible dtype use)
import scipy.sparse as sp
from grg_gen import balanced_col_perm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True, help="Source matrix (.npz)")
    ap.add_argument("--W", type=int, required=True, help="PE-grid width (col-PEs)")
    ap.add_argument("--K", type=int, default=2, help="Number of column-split passes")
    ap.add_argument("--outdir", default=os.path.join(os.environ.get("DATA", os.path.expanduser("~/kakuro/data")), "matrices/official"))
    ap.add_argument("--prefix", default="official")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    print(f"loading {args.file} ...", flush=True)
    A = sp.load_npz(args.file).tocsr()
    m, n = A.shape
    print(f"  shape {m} x {n}   nnz = {A.nnz:,}", flush=True)

    # Balance columns across W*K groups, then take K contiguous blocks of W groups
    # each -> equal-nnz, per-block-balanced.
    perm = balanced_col_perm(A.getnnz(axis=0), args.W * args.K)
    bs = math.ceil(n / args.K)

    print("converting to CSC for efficient column selection ...", flush=True)
    Acsc = A.tocsc()
    del A

    for k in range(args.K):
        cols_k = perm[k * bs: min((k + 1) * bs, n)]
        blk = Acsc[:, cols_k].tocsr()
        out = os.path.join(args.outdir, f"{args.prefix}_k{k}.npz")
        sp.save_npz(out, blk)
        print(f"  [ok] {out}  {blk.shape[0]} x {blk.shape[1]}  nnz={blk.nnz:,}  "
              f"{os.path.getsize(out)/1e9:.1f} GB", flush=True)

    print("done. run each block with:  ./run.sh W H rows cols 0.9894 seed "
          "--file <block> --balance-cols --K 1")


if __name__ == "__main__":
    main()
