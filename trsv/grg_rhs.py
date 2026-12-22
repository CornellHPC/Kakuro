#!/usr/bin/env python3
"""
grg_rhs.py — real right-hand sides for the GRG solve, with the GRG's own answer.

In the GRG, b = S^T w puts a per-sample value w on the sample (leaf) nodes and 0 everywhere else. Then
y = (I - A)^{-1} b holds, at every node, the sum of w over the samples below it, and y at a mutation's
node is (X^T w)[mutation] (X = genotype matrix). pygrgl computes the same quantity by its own graph
traversal (`matmul(..., UP, emit_all_nodes=True)`), independent of our A export and of our solver, so
it is the reference the device result is checked against.

Writes <prefix>_rhs.npz (read by run_trsv_test.py --rhs):
  labels          one name per right-hand side
  w               (n_rhs, N) float32, per-sample values
  sample_new_ids  (N,) int32, row of each sample in A (level order)
  y_grg           (n_rhs, K) float64, pygrgl's per-node values, in A's (level) order
  mut_node_new    (M,) int32, row of each mutation's node in A (-1: no node)

Right-hand sides: "ones" (y at a mutation = its derived allele count, exact in float32) and "normal"
(w ~ N(0,1), seed --seed: a GWAS-style X^T w with a phenotype-like w).

  python3 grg_rhs.py ../chr1.merged.igd.final.grg --prefix ../chr1.merged.igd.final [--check]

--check also solves with our level-ordered A on the host (trsv_gen.reference_solve, float64) and
compares with pygrgl at every node; this proves the A export (orientation, ordering, path counting)
before any device run.
"""
import argparse
import time

import numpy as np


def log(msg, t0):
    print(f"[{time.perf_counter()-t0:7.1f}s] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grg")
    ap.add_argument("--prefix", required=True, help="prefix of _A.npz/_cutoffs.npy/_meta.npz (grg_to_adj.py)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    import pygrgl

    t0 = time.perf_counter()
    g = pygrgl.load_immutable_grg(args.grg)
    K, N, M = int(g.num_nodes), int(g.num_samples), int(g.num_mutations)
    log(f"loaded {args.grg}: K={K:,} nodes, N={N:,} samples, M={M:,} mutations", t0)
    meta = np.load(args.prefix + "_meta.npz")
    perm = meta["perm"].astype(np.int64)                   # new -> original GRG id
    sample_new_ids = meta["sample_new_ids"].astype(np.int32)
    mut_node_new = meta["mut_node_new"].astype(np.int32)
    assert len(perm) == K and len(sample_new_ids) == N and len(mut_node_new) == M, "meta does not match the GRG"

    labels = ["ones", "normal"]
    w = np.stack([np.ones(N, np.float32),
                  np.random.default_rng(args.seed).standard_normal(N).astype(np.float32)])
    y_nodes = pygrgl.matmul(g, w.astype(np.float64), pygrgl.TraversalDirection.UP, emit_all_nodes=True)
    assert y_nodes.shape == (len(labels), K), y_nodes.shape
    y_grg = y_nodes[:, perm]                               # original ids -> A's level order
    log(f"pygrgl matmul (all nodes) done: y_grg {y_grg.shape}", t0)

    # mutation outputs: X^T w from pygrgl must equal the per-node values at the mutations' nodes
    xtw = pygrgl.matmul(g, w.astype(np.float64), pygrgl.TraversalDirection.UP)
    ok = mut_node_new >= 0
    d = np.abs(y_grg[:, mut_node_new[ok]] - xtw[:, ok]).max()
    log(f"mutation check: {int(ok.sum()):,}/{M:,} mutations have a node; max |y_grg[node] - X^T w| = {d:.3e}; "
        f"mutations without a node: X^T w max |.| = {np.abs(xtw[:, ~ok]).max() if (~ok).any() else 0:.3e}", t0)
    assert d < 1e-9 * max(1.0, np.abs(xtw).max()), "pygrgl per-node and per-mutation outputs disagree"
    for r, lab in enumerate(labels):
        log(f"  rhs {lab}: y range [{y_grg[r].min():.6g}, {y_grg[r].max():.6g}], X^T w range "
            f"[{xtw[r].min():.6g}, {xtw[r].max():.6g}]", t0)

    if args.check:
        import scipy.sparse as sp
        from trsv_gen import reference_solve
        A = sp.load_npz(args.prefix + "_A.npz")
        cut = np.load(args.prefix + "_cutoffs.npy")
        log(f"A: {A.shape[0]:,} x {A.shape[1]:,}, nnz {A.nnz:,}, {len(cut)-1} levels", t0)
        for r, lab in enumerate(labels):
            b = np.zeros(K, np.float64); b[sample_new_ids] = w[r]
            y = reference_solve(A, cut, b)
            err = np.abs(y - y_grg[r]) / np.maximum(1.0, np.abs(y_grg[r]))
            log(f"  host check rhs {lab}: reference_solve(A, b) vs pygrgl at all {K:,} nodes: max rel err "
                f"{err.max():.3e} -> {'PASS' if err.max() < 1e-9 else 'FAIL'}", t0)
            assert err.max() < 1e-9, "our A does not reproduce the GRG's own computation"

    out = args.prefix + "_rhs.npz"
    np.savez(out, labels=np.array(labels), w=w, sample_new_ids=sample_new_ids, y_grg=y_grg,
             mut_node_new=mut_node_new)
    log(f"wrote {out}", t0)


if __name__ == "__main__":
    main()
