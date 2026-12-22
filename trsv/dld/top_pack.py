#!/usr/bin/env python3
"""top_pack.py — put the skinny top of the graph on one PE, as a schedule.

usage: top_pack.py <A.npz> <cutoffs.npy> <schedule.npz> --study
       top_pack.py <A.npz> <cutoffs.npy> <schedule.npz> --cut c --out <new schedule.npz> [--S 755] [--chunk 1024]

Two ways to get rid of the thin rounds at the top of a GRG:
  * collapse (dld_collapse.py; B = I + A + ... + A^k on the top): the top becomes ONE round that is
    still a broadcast and a row reduce over all PEs; it adds nonzeros.
  * pack (this file): every row above level c goes to ONE class. Rows of a class need no round between them
    (Theorem 2: r(i) = max over inputs of r(j) + [class(j) != class(i)]), so the whole top is one round after level
    c; edges between two top rows of the same piece are solved by the diagonal PE's local solve (about 20 cycles an
    edge, no fabric), the others by that class's own column broadcast. It adds no nonzeros, but
      - the lane of that class streams all top rows one after the other,
      - the local-edge table is as long on EVERY PE as on that one (4 bytes an edge),
      - the local solve is serial.
    So it only fits a top that is skinny in rows AND in edges.

--study prints, for every cut c: rows above c, edges among them (local-solve work), edges into them, the rounds it
would remove, and what the collapse at the same cut adds in nonzeros is printed by dld_collapse.py --study.
--cut c writes the schedule: the given class map with the top moved to the class that already holds most of the
top's inputs, rounds by Theorem 2. Host only; build it like any schedule (compile_dld.py --schedule).

--chain c (instead of --cut): the same idea without the overloaded lane. Level by level above c, a row whose latest
inputs (those of the highest round) all sit in ONE class moves to that class: by Theorem 2 it then needs no round
after them, and it lands where its chain already is, a row or two per class, not the whole top on one lane. Rows
whose latest inputs are in several classes stay where they are. --cap n: at most n rows moved into one class and
round (default 256). Exact, no nonzeros added, no kernel change."""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
import sched_study as ss                                            # noqa: E402
from dld_plan import rounds_for                                     # noqa: E402


def opt(name, default, typ=int):
    return typ(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def chain_pack(N, height, pi, c, cap=256):
    """(class map, rounds, rows moved, largest number moved into one (class, round)). Rounds by Theorem 2 throughout."""
    import scipy.sparse as sp
    N = sp.csr_matrix(N)
    K, L = N.shape[0], int(height.max()) + 1
    pi2 = pi.copy()
    r = rounds_for(N, pi2, height, "round")
    NR = int(r.max()) + 2
    S = int(pi.max()) + 1
    added = np.zeros(S * NR, dtype=np.int64)
    moved = 0
    for h in range(c + 1, L):
        rows = np.flatnonzero(height == h)
        if len(rows) == 0:
            continue
        st, en = N.indptr[rows], N.indptr[rows + 1]
        cnt = en - st
        assert (cnt > 0).all()
        idx = np.repeat(st, cnt) + (np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt))
        src = N.indices[idx]
        seg = np.cumsum(cnt) - cnt
        rs = r[src]
        rmax = np.maximum.reduceat(rs, seg)
        late = rs == np.repeat(rmax, cnt)
        cls = pi2[src]
        cmin = np.minimum.reduceat(np.where(late, cls, S), seg)
        cmax = np.maximum.reduceat(np.where(late, cls, -1), seg)
        one = (cmin == cmax) & (cmin != pi2[rows])
        # capacity: rows moved into one class and round, in row order
        tgt = cmin * NR + rmax
        for k in np.flatnonzero(one):
            if added[tgt[k]] < cap:
                added[tgt[k]] += 1
                pi2[rows[k]] = cmin[k]
                moved += 1
        dstc = np.repeat(pi2[rows], cnt)
        r[rows] = np.maximum.reduceat(rs + (cls != dstc), seg)
    return pi2, r, moved, int(added.max())


def main():
    A, cut, sched = sys.argv[1:4]
    S, chunk = opt("--S", 755), opt("--chunk", 1024)
    N, height = ss.load(A, cut)
    K, L = N.shape[0], int(height.max()) + 1
    dst, src = ss.edges(N)
    d = np.load(sched)
    pi, rnd = d["pi"].astype(np.int64), d["rnd"].astype(np.int64)
    sizes = np.bincount(height, minlength=L)
    print(f"{os.path.basename(A)}: {K:,} rows, {len(dst):,} nonzeros, {L} levels, schedule {os.path.basename(sched)} "
          f"({int(rnd.max()) + 1} rounds)")
    if "--study" in sys.argv:
        print("  cut c | rows above c | edges among them (local solve) | edges into them | levels removed | "
              "table bytes per PE if they are one piece | lane time for the rows (3.3 per row)")
        for c in range(L - 2, max(0, L - 11), -1):
            top = height > c
            R = int(top.sum())
            e_int = int((top[dst] & top[src]).sum())
            e_in = int((top[dst] & ~top[src]).sum())
            print(f"  {c:5d} | {R:12,d} | {e_int:30,d} | {e_in:15,d} | {L - 1 - c - 1:14d} | "
                  f"{4 * e_int:39,d} | {3.3 * R + 314 * -(-R // chunk):12,.0f}   (level {c + 1}: {int(sizes[c + 1]):,} rows)")
        return
    out = sys.argv[sys.argv.index("--out") + 1]
    if "--chain" in sys.argv:
        c, cap = opt("--chain", None), opt("--cap", 256)
        pi2, r2, moved, worst = chain_pack(N, height, pi, c, cap)
        assert (r2[dst] >= r2[src] + (pi2[dst] != pi2[src])).all()
        _, rr = np.unique(r2, return_inverse=True)
        print(f"chain above level {c}: {moved:,} of {int((height > c).sum()):,} rows moved to the class of their latest "
              f"inputs (at most {worst} into one class and round); rounds {int(rnd.max()) + 1} -> {int(rr.max()) + 1}")
        extra = {k: d[k] for k in d.files if k not in ("pi", "rnd", "spec", "model_T", "bytes_pe", "fit_chunk", "lam", "fat")}
        np.savez(out, pi=pi2.astype(np.int32), rnd=rr.astype(np.int32),
                 spec=f"{str(d['spec']) if 'spec' in d.files else '?'}+chain{c}", **extra)
        print("wrote", out)
        return
    c = opt("--cut", None)
    top = height > c
    feeders = top[dst] & ~top[src]
    vstar = int(np.bincount(pi[src[feeders]], minlength=S).argmax())   # the class that sends the top the most
    pi2 = pi.copy()
    pi2[top] = vstar
    rnd2 = rounds_for(N, pi2, height, "round")
    assert (rnd2[dst] >= rnd2[src] + (pi2[dst] != pi2[src])).all()
    _, rr = np.unique(rnd2, return_inverse=True)
    R = int(top.sum())
    e_int = int((top[dst] & top[src]).sum())
    print(f"cut {c}: {R:,} rows above it moved to class {vstar}; {e_int:,} edges among them; rounds {int(rnd.max()) + 1} -> "
          f"{int(rr.max()) + 1}; rows of class {vstar}: {int((pi == vstar).sum()):,} -> {int((pi2 == vstar).sum()):,}")
    extra = {k: d[k] for k in d.files if k not in ("pi", "rnd", "spec", "model_T", "bytes_pe", "fit_chunk", "lam", "fat")}
    np.savez(out, pi=pi2.astype(np.int32), rnd=rr.astype(np.int32), spec=f"{str(d['spec']) if 'spec' in d.files else '?'}+top{c}",
             **extra)
    print("wrote", out)


if __name__ == "__main__":
    main()
