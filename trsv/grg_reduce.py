#!/usr/bin/env python3
"""
grg_reduce.py — exact reduction of a GRG adjacency for the solve the GRG actually needs.

G x = M (I - A)^{-1} S^T x: b is nonzero only on the sample rows, and y is only read at mutation nodes. So a row
that is neither a sample nor an output is only an intermediate sum, and may be removed when that does not cost much:
  alias (always)   a non-sample row with exactly one input: y_i = y_j. Remove i; its consumers and, if i carries
                   mutations, its outputs read j. No fill.
  fold  (--fill F) a row that is neither a sample nor an output, with a inputs and b consumers: each consumer takes the
                   a inputs directly. Edge change a*b - a - b <= F. A GRG is a multi-tree (at most one path between
                   two nodes), so a consumer never already has an edge from one of the inputs: every new edge is new,
                   the weights stay 1 and the change is exactly a*b - a - b (chr21 fill 8: all 95.5 M weights are 1).
                   The code still adds weights when edges coincide, so on a DAG with diamonds it stays exact and gives
                   a non-binary N, which the DLD solver handles.
Every stream of the solve is proportional to rows per class, and every edge costs about 40 cycles on one PE, so at
S = 755 removing a row is worth tens of edges. Heights only go down.

Reads  <prefix>_A.npz, _cutoffs.npy, _meta.npz, _rhs.npz (grg_to_adj.py, grg_rhs.py).
Writes <out>_A.npz, <out>_cutoffs.npy (level-ordered like the input), <out>_rhs.npz (same layout as grg_rhs.py:
       w, labels, sample_new_ids and mut_node_new in the new numbering, y_grg at the kept rows), <out>_outputs.npy
       (the rows a mutation reads, for --outputs), <out>_map.npz.
The solver and its driver need no change: --file <out>_A.npz --cutoffs <out>_cutoffs.npy, --rhs <out>_rhs.npz.

  python3 grg_reduce.py --prefix ../chr1.merged.igd.final --fill 8,16 --out ../chr1_red   # chr1_red8_*, chr1_red16_*
"""
import argparse
import time

import numpy as np
import scipy.sparse as sp


def log(msg, t0):
    print(f"[{time.perf_counter() - t0:6.0f}s] {msg}", flush=True)


def reduce_edges(src, dst, height, required, pinned, F_ladder, t0, snapshot):
    """src -> dst edges (child -> parent), weights = path counts. Rows of one original height have no edge between them,
    so all candidates of one height go together. Degrees are kept incrementally; each F calls snapshot(F, state)."""
    K = len(height)
    alive = np.ones(K, bool)
    alias = np.arange(K, dtype=np.int64)
    wt = np.ones(len(src), dtype=np.int32)
    order_lv = np.argsort(height, kind="stable")
    bounds = np.searchsorted(height[order_lv], np.arange(int(height.max()) + 2))
    for F in F_ladder:
        for sweep in range(3):
            ind = np.bincount(dst, minlength=K).astype(np.int64)
            outd = np.bincount(src, minlength=K).astype(np.int64)
            wsum = np.bincount(dst, weights=wt, minlength=K)
            removed = 0
            for lv in range(len(bounds) - 1):
                nodes = order_lv[bounds[lv]:bounds[lv + 1]]
                nodes = nodes[alive[nodes] & (~pinned[nodes]) & (ind[nodes] >= 1)]
                if len(nodes) == 0:
                    continue
                a, b_ = ind[nodes], outd[nodes]
                one_in = (a == 1) & (wsum[nodes] == 1)
                free = ~required[nodes]
                fold = free & (a * b_ - a - b_ <= F) & (b_ >= 1)
                dead = free & (b_ == 0)
                sel = nodes[one_in | fold | dead]
                if len(sel) == 0:
                    continue
                removed += len(sel)
                E = np.zeros(K, bool)
                E[sel] = True
                ein, eout = E[dst], E[src]
                ins, inv, inw = src[ein], dst[ein], wt[ein]              # c -> v
                ots, otv, otw = dst[eout], src[eout], wt[eout]           # v -> p
                oi = np.argsort(inv, kind="stable"); ins, inv, inw = ins[oi], inv[oi], inw[oi]
                oo = np.argsort(otv, kind="stable"); ots, otv, otw = ots[oo], otv[oo], otw[oo]
                # an output with one input hands its role to that input (the host reads the input's value)
                al = (ind[inv] == 1) & (wsum[inv] == 1) & required[inv]
                if al.any():
                    alias[inv[al]] = ins[al]
                    required[ins[al]] = True
                rep = outd[inv]
                total = int(rep.sum())
                start = np.searchsorted(otv, inv)
                offs = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(rep) - rep, rep)
                idx = np.repeat(start, rep) + offs
                new_src = np.repeat(ins, rep)
                new_dst = ots[idx]
                new_w = np.repeat(inw, rep) * otw[idx]
                np.subtract.at(outd, ins, 1)
                np.subtract.at(ind, ots, 1)
                np.subtract.at(wsum, ots, otw)
                np.add.at(ind, new_dst, 1)
                np.add.at(outd, new_src, 1)
                np.add.at(wsum, new_dst, new_w)
                keep = ~(ein | eout)
                src = np.concatenate([src[keep], new_src])
                dst = np.concatenate([dst[keep], new_dst])
                wt = np.concatenate([wt[keep], new_w])
                alive[sel] = False
            key = src.astype(np.int64) * K + dst
            u, inv_u = np.unique(key, return_inverse=True)
            w2 = np.bincount(inv_u, weights=wt, minlength=len(u)).astype(np.int32)
            src, dst, wt = (u // K).astype(np.int32), (u % K).astype(np.int32), w2
            del key, u, inv_u
            log(f"F<={F} sweep {sweep}: removed {removed:,}; rows {int(alive.sum()):,} edges {len(src):,}, "
                f"non-unit weights {int((wt != 1).sum()):,}", t0)
            if removed == 0:
                break
        snapshot(F, alive, alias, src, dst, wt)


def write_reduced(out, height, alive, alias, src, dst, wt, samples, mut, nnz0, prefix, t0):
    K = len(height)
    al = alias.copy()
    while True:                                          # chains of one-input rows
        nxt = al[al]
        if np.array_equal(nxt, al):
            break
        al = nxt
    kept = np.flatnonzero(alive)
    # new heights on the reduced DAG (original height order is topological)
    h2 = np.zeros(K, dtype=np.int64)
    o = np.argsort(height[dst], kind="stable")
    s2, d2 = src[o], dst[o]
    hd = height[d2]
    bb = np.flatnonzero(np.r_[True, hd[1:] != hd[:-1], True])
    for x, y in zip(bb[:-1], bb[1:]):
        np.maximum.at(h2, d2[x:y], h2[s2[x:y]] + 1)
    # new numbering: by (new height, old index), so rows stay level-contiguous and topological
    order = kept[np.lexsort((kept, h2[kept]))]
    newid = np.full(K, -1, dtype=np.int64)
    newid[order] = np.arange(len(order))
    A2 = sp.coo_matrix((wt.astype(np.float32), (newid[dst], newid[src])), shape=(len(order), len(order))).tocsr()
    A2.sort_indices()
    cut = np.r_[0, np.cumsum(np.bincount(h2[order]))].astype(np.int64)
    assert (newid[al[mut[mut >= 0]]] >= 0).all(), "an output has no row"
    coo = A2.tocoo()
    assert (coo.row > coo.col).all(), "not strictly lower in the new order"
    assert (h2[order][coo.row] > h2[order][coo.col]).all(), "not level-ordered"
    del coo
    sp.save_npz(out + "_A.npz", A2, compressed=False)
    np.save(out + "_cutoffs.npy", cut)
    mut2 = np.where(mut >= 0, newid[al[np.maximum(mut, 0)]], -1).astype(np.int32)
    samples2 = newid[samples].astype(np.int32)
    assert (samples2 >= 0).all()
    np.save(out + "_outputs.npy", np.unique(mut2[mut2 >= 0]))
    np.savez(out + "_map.npz", kept_old=order.astype(np.int32), alias_new=newid[al].astype(np.int32),
             sample_new_ids=samples2, mut_node_new=mut2)
    try:
        r = np.load(prefix + "_rhs.npz")
        np.savez(out + "_rhs.npz", labels=r["labels"], w=r["w"], sample_new_ids=samples2,
                 y_grg=r["y_grg"][:, order], mut_node_new=mut2)
    except FileNotFoundError:
        log("no _rhs.npz: reference right-hand sides not written", t0)
    log(f"{out}: rows {K:,} -> {len(order):,} ({100 * len(order) / K:.1f}%), nnz {nnz0:,} -> {A2.nnz:,} ({A2.nnz / nnz0:.2f}x), "
        f"heights {int(height.max()) + 1} -> {len(cut) - 1}, non-unit values {int((A2.data != 1).sum()):,}, "
        f"rows without consumers {int((np.diff(A2.tocsc().indptr) == 0).sum()):,}", t0)
    log(f"level sizes {np.diff(cut).tolist()}", t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--out", required=True, help="output prefix; <out><F>_A.npz ... for each F of --fill")
    ap.add_argument("--fill", default="0", help="comma-separated fold thresholds on a*b - a - b; -1: aliases only")
    a = ap.parse_args()
    t0 = time.perf_counter()
    A = sp.load_npz(a.prefix + "_A.npz").tocsr()
    meta = np.load(a.prefix + "_meta.npz")
    K = A.shape[0]
    height = meta["heights"].astype(np.int64)
    samples = meta["sample_new_ids"].astype(np.int64)
    mut = meta["mut_node_new"].astype(np.int64)
    required = np.zeros(K, bool); required[mut[mut >= 0]] = True
    pinned = np.zeros(K, bool); pinned[samples] = True
    dst = np.repeat(np.arange(K, dtype=np.int32), np.diff(A.indptr))
    src = A.indices.astype(np.int32)
    nnz0 = A.nnz
    del A
    log(f"input: K={K:,} nnz={nnz0:,} heights={int(height.max()) + 1} samples={len(samples):,} output rows={int(required.sum()):,}", t0)
    want = sorted(int(v) for v in a.fill.split(","))
    top = want[-1]
    ladder = [-1] if top < 0 else sorted(({0, 1} | {f for f in (2, 4, 8, 16, 32, 64) if f < top} | set(want)) - {-1})

    def snap(F, alive, alias, s, d, w):
        if F in want:
            write_reduced(f"{a.out}{F}", height, alive, alias, s, d, w, samples, mut, nnz0, a.prefix, t0)

    reduce_edges(src, dst, height, required, pinned, ladder, t0, snap)


if __name__ == "__main__":
    main()
