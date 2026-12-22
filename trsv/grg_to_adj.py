#!/usr/bin/env python3
"""
grg_to_adj.py — export a GRG (.grg) to the level-ordered adjacency matrix the
solve needs, following the paper (Mikado §4.2): nodes ordered by height
(longest path to a leaf), ties broken by the GRG's own node id (its
postorder-DFS labelling), so A[i, j] = 1 for every GRG edge i -> j (i parent,
j child) is strictly lower triangular with contiguous height levels.

Output next to --out prefix:
  prefix_A.npz        scipy CSR (uint8 ones, int32 indices), rows = new ids
  prefix_cutoffs.npy  level cutoffs c_0 .. c_{H+1}
  prefix_meta.npz     perm (new -> original GRG node id), inv (original -> new),
                      num_samples, sample_new_ids, mut_node_new (per mutation,
                      the new id of its node), heights (new order)

Memory-lean: edges are extracted straight into CSR form in GRG order (ids are
topological: children < parents, verified), heights are computed by vectorised
passes over the CSR, and the permutation is applied as a row gather + column
relabel (no COO, no sort). chr1 of sim-200k (33 M nodes, 310 M edges): ~5 min,
~7 GB peak.

  python3 grg_to_adj.py ../chr1.merged.igd.final.grg --out ../chr1.merged.igd.final
"""
import argparse
import os
import sys
import time

import numpy as np
import scipy.sparse as sp


def log(msg, t0):
    print(f"[{time.perf_counter()-t0:7.1f}s] {msg}", flush=True)


def extract_csr(g, K, t0, chunk=500_000):
    """CSR of A in GRG order: indptr over parents (= all nodes), indices = children."""
    counts = np.zeros(K + 1, dtype=np.int64)
    parts = []
    nE = 0
    for start in range(0, K, chunk):
        stop = min(K, start + chunk)
        lists = [g.get_down_edges(i) for i in range(start, stop)]
        counts[start + 1:stop + 1] = [len(l) for l in lists]
        flat = [c for l in lists for c in l]
        if flat:
            parts.append(np.asarray(flat, dtype=np.int32))
            nE += len(flat)
        if (stop // chunk) % 10 == 0 or stop == K:
            log(f"  extracted {stop:,}/{K:,} nodes, {nE:,} edges", t0)
    indptr = np.cumsum(counts)
    indices = np.concatenate(parts) if parts else np.zeros(0, np.int32)
    assert indptr[-1] == len(indices)
    return indptr, indices


def heights_topo(indptr, indices, K, t0):
    """height[i] = 1 + max height of children (0 for leaves); ids are
    topological (children < parents) so repeated vectorised passes converge in
    H+1 iterations."""
    deg = np.diff(indptr)
    has = deg > 0
    starts = indptr[:-1][has]
    h = np.zeros(K, dtype=np.int32)
    h[has] = -1                         # unknown
    it = 0
    while True:
        child_h = h[indices]            # int32, nnz
        # max over each non-empty segment; -1 (unknown child) poisons the max
        seg_max = np.maximum.reduceat(child_h, starts)
        new = np.where(seg_max >= 0, seg_max + 1, -1).astype(np.int32)
        changed = int(np.count_nonzero(new != h[has]))
        h[has] = new
        it += 1
        log(f"  height pass {it}: {changed:,} nodes updated", t0)
        if changed == 0:
            break
        if it > 10_000:
            raise RuntimeError("height computation did not converge (cycle?)")
    assert (h >= 0).all()
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grg")
    ap.add_argument("--out", required=True, help="output prefix")
    args = ap.parse_args()
    import pygrgl   # noqa: E402

    t0 = time.perf_counter()
    g = pygrgl.load_immutable_grg(args.grg)
    K = int(g.num_nodes); S = int(g.num_samples)
    log(f"loaded {args.grg}: {K:,} nodes, {S:,} samples, {g.num_mutations:,} mutations, "
        f"{g.num_edges:,} edges, nodes_are_ordered={g.nodes_are_ordered}", t0)
    assert g.nodes_are_ordered, "expected topologically ordered node ids"

    indptr, indices = extract_csr(g, K, t0)
    # topological check: every child id < parent id
    parents = np.repeat(np.arange(K, dtype=np.int32), np.diff(indptr))
    assert (indices < parents).all(), "found an edge to a node with id >= parent"
    del parents
    log(f"CSR built: {len(indices):,} edges", t0)

    h = heights_topo(indptr, indices, K, t0)
    L = int(h.max()) + 1
    sizes = np.bincount(h, minlength=L)
    log(f"heights done: {L} levels; sizes head {sizes[:6].tolist()} ... tail {sizes[-4:].tolist()}", t0)

    # permutation: stable sort by height, ties by GRG id (= postorder-DFS label)
    perm = np.argsort(h, kind="stable").astype(np.int64)        # new -> old
    inv = np.empty(K, dtype=np.int32); inv[perm] = np.arange(K, dtype=np.int32)
    hs = h[perm]
    cutoffs = np.searchsorted(hs, np.arange(L + 1), side="left").astype(np.int64)

    # relabel: new row r = old node perm[r]; gather its child segment, map children
    deg = np.diff(indptr)
    new_deg = deg[perm]
    new_indptr = np.zeros(K + 1, dtype=np.int64); new_indptr[1:] = np.cumsum(new_deg)
    nnz = int(new_indptr[-1])
    src_off = np.repeat(indptr[:-1][perm] - new_indptr[:-1], new_deg) + np.arange(nnz, dtype=np.int64)
    new_indices = inv[indices[src_off]]
    del src_off, indices
    log("relabelled to level order", t0)
    rows_new = np.repeat(np.arange(K, dtype=np.int32), new_deg)
    assert (new_indices < rows_new).all(), "not strictly lower triangular after reorder"
    del rows_new

    A = sp.csr_matrix((np.ones(nnz, dtype=np.uint8), new_indices, new_indptr), shape=(K, K))
    sp.save_npz(args.out + "_A.npz", A, compressed=False)
    np.save(args.out + "_cutoffs.npy", cutoffs)
    log(f"wrote {args.out}_A.npz ({os.path.getsize(args.out + '_A.npz')/1e9:.2f} GB), _cutoffs.npy", t0)

    # meta for the selector matrices
    # get_node_mutation_pairs() yields (node_id, mutation_id); it is an iterator, not a list
    mut_node_new = np.full(int(g.num_mutations), -1, dtype=np.int32)
    nodes_l, muts_l = [], []
    for item in g.get_node_mutation_pairs():
        n, m = (item[0], item[1]) if isinstance(item, (tuple, list)) else (item.node_id, item.mutation_id)
        nodes_l.append(int(n)); muts_l.append(int(m))
    nodes_a = np.asarray(nodes_l, dtype=np.int64); muts_a = np.asarray(muts_l, dtype=np.int64)
    ok = (nodes_a >= 0) & (nodes_a < K) & (muts_a >= 0) & (muts_a < int(g.num_mutations))   # drop INVALID_NODE sentinels
    mut_node_new[muts_a[ok]] = inv[nodes_a[ok]]
    log(f"mutation->node pairs: {len(nodes_l):,} ({int((~ok).sum()):,} with no node / sentinel)", t0)
    np.savez(args.out + "_meta.npz", perm=perm.astype(np.int32), inv=inv, num_samples=S,
             sample_new_ids=inv[:S], mut_node_new=mut_node_new, heights=hs, level_sizes=sizes)
    log(f"wrote {args.out}_meta.npz; mutations without a node: {int((mut_node_new < 0).sum()):,}", t0)
    print(f"next:  ./run_trsv.sh 755 --file {args.out}_A.npz --cutoffs {args.out}_cutoffs.npy --chunk 2048")


if __name__ == "__main__":
    main()
