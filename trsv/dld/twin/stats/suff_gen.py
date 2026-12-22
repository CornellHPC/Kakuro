#!/usr/bin/env python3
"""suff_gen.py <real prefix> <out prefix> <variant> [seed] — a graph with the statistics of a real one, for the
statistics-sufficiency test of the solve-time model (host only).

<prefix>_A.npz (level-ordered strictly lower-triangular binary adjacency), <prefix>_cutoffs.npy (level boundaries),
<prefix>_outputs.npy (output rows). Level of a row = its interval of the cutoffs (what the solver's rounds follow).
Every variant keeps K, the levels, the rows per level, the edges per child level and the outputs per level:

  a   parents uniform over all rows of earlier levels, one parent forced in the level just below; children uniform
      in their level (in-degree ~ Poisson); outputs random rows of each level
  b   as a, but the edges per (child level, parent level) are the real graph's (the level-span distribution)
  c   b plus every row's real degrees: in-degree per parent level and out-degree per child level (configuration
      model inside every (child level, parent level) block: the real stubs, parents re-paired at random), rows
      relabelled inside their level; outputs follow their rows
  d   the real graph with the rows permuted at random inside every level (labels only: a control)
  e   c, but the edges between consecutive levels keep the real wiring (only level gaps >= 2 are re-paired)
  f   c, but only the edges between consecutive levels are re-paired (level gaps >= 2 keep the real wiring)
  r   the real graph unchanged (rewritten through the same code: a check of the writer)
"""
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

t0 = time.perf_counter()


def log(m):
    print(f"[{time.perf_counter() - t0:6.1f}s] {m}", flush=True)


def uniq_pairs(rng, n_c, n_p, E, forced=None):
    """E distinct (child, parent) pairs, uniform over [0, n_c) x [0, n_p); forced: keys that must be among them."""
    tot = n_c * n_p
    assert E <= tot, (E, tot)
    if E > 0.3 * tot and forced is None:             # a dense block: draw the pair indices without replacement
        k = rng.choice(tot, size=E, replace=False)
        return k // n_p, k % n_p
    keys = forced if forced is not None else np.empty(0, dtype=np.int64)
    while len(keys) < E:
        need = E - len(keys)
        m = int(need * 1.02) + 16
        new = rng.integers(0, n_c, m, dtype=np.int64) * n_p + rng.integers(0, n_p, m, dtype=np.int64)
        keys = np.unique(np.concatenate([keys, new]))
        if len(keys) > E:                            # drop random surplus keys, never a forced one
            if forced is None:
                keys = keys[np.sort(rng.choice(len(keys), size=E, replace=False))]
            else:
                isf = np.isin(keys, forced, assume_unique=True)
                free = np.flatnonzero(~isf)
                drop = rng.choice(free, size=len(keys) - E, replace=False)
                keep = np.ones(len(keys), dtype=bool)
                keep[drop] = False
                keys = keys[keep]
    return keys // n_p, keys % n_p


def main():
    P, O, var = sys.argv[1], sys.argv[2], sys.argv[3]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    rng = np.random.default_rng(1000 * seed + ord(var[0]))
    A = sp.load_npz(P + "_A.npz").tocsr()
    A.sum_duplicates()
    cut = np.load(P + "_cutoffs.npy").astype(np.int64)
    outs = np.load(P + "_outputs.npy")
    K, L = A.shape[0], len(cut) - 1
    n = np.diff(cut)
    lev = np.repeat(np.arange(L, dtype=np.int16), n)
    row = np.repeat(np.arange(K, dtype=np.int32), np.diff(A.indptr))
    col = A.indices.astype(np.int32)
    nnz = len(row)
    li, lj = lev[row], lev[col]
    assert (lj < li).all(), "an edge inside a level or upwards"
    blk = (li.astype(np.int32) * L + lj).astype(np.int16)
    E = np.bincount(blk, minlength=L * L).reshape(L, L)            # [child level, parent level]
    out_lev = np.bincount(lev[outs], minlength=L)
    log(f"real {P}: K {K:,} nnz {nnz:,} levels {L} rows/level {n.tolist()} edges/child level {E.sum(axis=1).tolist()}")
    if var == "r":
        r2, c2, o2 = row, col, outs
    elif var in ("d", "c", "e", "f"):
        sig = np.empty(K, dtype=np.int32)                           # new label of every real row, inside its level
        for l in range(L):
            sig[cut[l]:cut[l + 1]] = cut[l] + rng.permutation(n[l]).astype(np.int32)
        o2 = np.sort(sig[outs]).astype(outs.dtype)
        if var == "d":
            r2, c2 = sig[row], sig[col]
        else:
            order = np.argsort(blk, kind="stable")
            ends = np.cumsum(E.ravel())
            r2 = np.empty(nnz, dtype=np.int32)
            c2 = np.empty(nnz, dtype=np.int32)
            dropped = 0
            w = 0
            for b in range(L * L):
                e = int(E.ravel()[b])
                if e == 0:
                    continue
                idx = order[ends[b] - e:ends[b]]
                c_ = sig[row[idx]].astype(np.int64)
                p_ = sig[col[idx]].astype(np.int64)
                gap = b // L - b % L
                if (var == "e" and gap == 1) or (var == "f" and gap != 1):
                    r2[w:w + e], c2[w:w + e] = c_, p_                # this block keeps the real wiring
                    w += e
                    continue
                p_ = p_[rng.permutation(e)]
                for it in range(200):
                    key = c_ * K + p_
                    o_ = np.argsort(key, kind="stable")
                    dup = o_[1:][key[o_[1:]] == key[o_[:-1]]]
                    if len(dup) == 0:
                        break
                    # re-pair the duplicates' parents with those of as many random other edges of the block
                    oth = rng.choice(e, size=min(e, max(2 * len(dup), 64)), replace=False)
                    sel = np.unique(np.concatenate([dup, oth]))
                    p_[sel] = p_[sel[rng.permutation(len(sel))]]
                else:
                    keep = np.ones(e, dtype=bool)
                    keep[dup] = False
                    c_, p_ = c_[keep], p_[keep]
                    dropped += len(dup)
                m = len(c_)
                r2[w:w + m], c2[w:w + m] = c_, p_
                w += m
            r2, c2 = r2[:w], c2[:w]
            log(f"configuration model: {dropped:,} duplicate edges dropped of {nnz:,}")
    elif var in ("a", "b"):
        rs, cs = [], []
        for l in range(1, L):
            El = int(E[l].sum())
            if El == 0:
                continue
            if var == "a":
                assert El >= n[l], "fewer edges than rows in a level"
                npar = int(cut[l])
                fp = cut[l - 1] + rng.integers(0, n[l - 1], n[l], dtype=np.int64)
                forced = np.sort(np.arange(n[l], dtype=np.int64) * npar + fp)
                c_, p_ = uniq_pairs(rng, int(n[l]), npar, El, forced)
                rs.append((cut[l] + c_).astype(np.int32))
                cs.append(p_.astype(np.int32))
            else:
                cl, pl_ = [], []
                for m in range(l):
                    if E[l, m] == 0:
                        continue
                    forced = None
                    if m == l - 1:                   # every row keeps a parent in the level just below: its level
                        assert E[l, m] >= n[l], "fewer edges to the level below than rows"
                        forced = np.arange(n[l], dtype=np.int64) * int(n[m]) + rng.integers(0, n[m], n[l], dtype=np.int64)
                    c_, p_ = uniq_pairs(rng, int(n[l]), int(n[m]), int(E[l, m]), forced)
                    cl.append(c_)
                    pl_.append(cut[m] + p_)
                c_, p_ = np.concatenate(cl), np.concatenate(pl_)
                deg = np.bincount(c_, minlength=n[l])
                zero = np.flatnonzero(deg == 0)
                if len(zero):
                    # a row without a parent: give it the parent of an edge of a row that has several (counts kept)
                    cand = np.flatnonzero(deg[c_] >= 3)
                    take = rng.choice(cand, size=len(zero), replace=False)
                    c_[take] = zero
                    log(f"level {l}: {len(zero)} rows had no parent: moved one edge to each")
                rs.append((cut[l] + c_).astype(np.int32))
                cs.append(p_.astype(np.int32))
        r2, c2 = np.concatenate(rs), np.concatenate(cs)
        o2 = np.sort(np.concatenate([cut[l] + rng.choice(n[l], size=int(out_lev[l]), replace=False)
                                     for l in range(L)])).astype(outs.dtype)
    else:
        raise SystemExit(f"variant {var}?")
    B = sp.csr_matrix((np.ones(len(r2), dtype=np.int8), (r2, c2)), shape=(K, K))
    B.sum_duplicates()
    B.sort_indices()
    assert B.data.max() == 1, "duplicate edges"
    # the statistics of the result
    row_b = np.repeat(np.arange(K, dtype=np.int32), np.diff(B.indptr))
    lib, ljb = lev[row_b], lev[B.indices]
    assert (ljb < lib).all()
    Eb = np.bincount(lib.astype(np.int32) * L + ljb, minlength=L * L).reshape(L, L)
    din, dout = np.diff(B.indptr), np.bincount(B.indices, minlength=K)
    din0, dout0 = np.diff(A.indptr), np.bincount(A.indices, minlength=K)
    tight = np.zeros(K, dtype=np.int16)
    np.maximum.at(tight, row_b, ljb + 1)
    log(f"variant {var} seed {seed}: nnz {B.nnz:,} ({B.nnz - nnz:+,}); edges/child level equal: "
        f"{bool((Eb.sum(axis=1) == E.sum(axis=1)).all())}; (child, parent level) table equal: {bool((Eb == E).all())}; "
        f"rows whose level is 1 + their highest parent's: {100 * (tight == lev).mean():.1f} %")
    log(f"  in-degree  max {din.max():,} p99 {np.percentile(din, 99):.0f} p50 {np.median(din):.0f} (real {din0.max():,} / "
        f"{np.percentile(din0, 99):.0f} / {np.median(din0):.0f}); rows without parents above level 0: "
        f"{int((din[cut[1]:] == 0).sum())}")
    log(f"  out-degree max {dout.max():,} p99 {np.percentile(dout, 99):.0f} p50 {np.median(dout):.0f} zero {int((dout == 0).sum()):,} "
        f"(real {dout0.max():,} / {np.percentile(dout0, 99):.0f} / {np.median(dout0):.0f} / {int((dout0 == 0).sum()):,})")
    log(f"  edges with level gap 1: {int(np.trace(Eb, offset=-1)):,} (real {int(np.trace(E, offset=-1)):,}); outputs "
        f"{len(o2):,} per level equal: {bool((np.bincount(lev[o2], minlength=L) == out_lev).all())}")
    os.makedirs(os.path.dirname(os.path.abspath(O)), exist_ok=True)
    sp.save_npz(O + "_A.npz", B, compressed=True)
    np.save(O + "_cutoffs.npy", np.load(P + "_cutoffs.npy"))
    np.save(O + "_outputs.npy", o2)
    log(f"wrote {O}_A.npz, _cutoffs.npy, _outputs.npy")


if __name__ == "__main__":
    main()
