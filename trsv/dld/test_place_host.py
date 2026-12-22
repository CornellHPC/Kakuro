#!/usr/bin/env python3
"""
test_place_host.py — host-only checks of dld_place.py's formal claims (docs/design/placement.md, section 3
"What is proved"), by exhaustive search on instances small enough to enumerate. No SDK.

  1. legalize() is optimal: its largest displacement is within 1 class of the brute-force minimum over ALL assignments
     with at most cap rows per class (Theorem 2c).
  2. The density bound is a bound: on random layered DAGs it never exceeds the exhaustive minimum of the longest
     consecutive-level edge over all balanced class maps (Theorem 3b). Also reports how far the sweeps are from that
     optimum (the placement problem itself is NP-hard, Theorem 1, so a gap here is expected and is what the bound
     certifies on real inputs).
  3. The hop floor is a bound: no way of spreading a piece's E nonzeros over consumer lanes has a worst hop
     (c_dist * distance + c_map * nonzeros on that PE) below sqrt(c_dist * c_map * E) - c_dist (Theorem 2d).
  4. rounds_for gives the smallest legal round of every row (Theorem 2a): a random legal schedule is never earlier.
  5. The work bound holds for every schedule the tools produce on the presets, the placement is legal and keeps
     sources in round 0, and no producer piece's worst hop is below its Theorem 2d floor.

  6. deal() keeps consecutive rows apart: for random shares (even and very uneven) no window of m consecutive rows
     puts more than (m + C) * give[c] / n + 1 rows into class c (Theorem 9), every class gets exactly its share, and
     the earlier block assignment breaks the bound. End to end: a row with hundreds of inputs that are
     consecutive free rows gets them spread over the classes by place() (the flaw the CS-3 exposed on chr10).

  python3 test_place_host.py
"""
import argparse
import itertools
import os
import sys

import numpy as np
import scipy.sparse as sp

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
import sched_study as ss                                            # noqa: E402
import dld_place as dp                                              # noqa: E402
from dld_plan import rounds_for                                     # noqa: E402
from dld_matrix import build_system, add_matrix_args, matrix_cfg     # noqa: E402


def check_legalize(rng, trials=400):
    worst = 0.0
    for _ in range(trials):
        S = int(rng.integers(3, 7))
        cap = int(rng.integers(1, 3))
        n = int(rng.integers(1, min(7, S * cap) + 1))
        t = rng.integers(0, S, n).astype(float) if rng.random() < 0.5 else rng.uniform(0, S - 1, n)
        c = dp.legalize(t, cap, S)
        assert c.min() >= 0 and c.max() < S and np.bincount(c, minlength=S).max() <= cap
        got = np.abs(c - t).max()
        best = np.inf
        for a in itertools.product(range(S), repeat=n):
            a = np.array(a)
            if np.bincount(a, minlength=S).max() <= cap:
                best = min(best, np.abs(a - t).max())
        worst = max(worst, got - best)
        assert got <= best + 1.0 + 1e-9, f"legalize {got} vs optimum {best} (t {t}, cap {cap}, S {S})"
    return worst


def layered_dag(rng, levels, width, p):
    """Random DAG with `levels` levels of `width` rows; every row above level 0 has >= 1 input one level below."""
    K = levels * width
    rows, cols = [], []
    for l in range(1, levels):
        for i in range(width):
            ins = np.flatnonzero(rng.random(width) < p)
            if len(ins) == 0:
                ins = np.array([rng.integers(width)])
            rows += [l * width + i] * len(ins)
            cols += list((l - 1) * width + ins)
    N = sp.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(K, K))
    return N, np.repeat(np.arange(levels), width)


def check_bandwidth(rng, trials=60, levels=3, width=4):
    """S = width classes, exactly one row of each level per class: enumerate all (width!)^(levels-1) class maps
    (level 0 fixed up to relabeling is NOT assumed: level 0 is enumerated too)."""
    S = width
    perms = [np.array(p) for p in itertools.permutations(range(S))]
    gaps, bound_ok = [], True
    for _ in range(trials):
        N, height = layered_dag(rng, levels, width, 0.35)
        pl = dp.Placer(N, height, S, gmax=1)
        best = S
        for combo in itertools.product(perms, repeat=levels):
            pi = np.concatenate(combo)
            d = int(np.abs(pi[pl.cd] - pi[pl.cs]).max())
            if d < best:
                best = d
                if best == 0:
                    break
        lb, _ = dp.bandwidth_lower_bound(pl, np.ones(levels), samples=levels * width, kmax=8)
        bound_ok &= lb <= best + 1e-9
        assert lb <= best + 1e-9, f"density bound {lb} above the exhaustive optimum {best}"
        base = dp.run_sweeps(pl, pl.initial(), 1.0, 1, 30)
        # legal = at most one row with critical edges per class and level (rows without critical edges are free: they
        # take the unused classes in finish() and cannot lengthen a critical edge)
        for l in range(levels):
            rows = np.arange(l * width, (l + 1) * width)
            con = rows[pl.deg[rows] > 0]
            assert np.bincount(base[con], minlength=S).max() <= 1
        gaps.append(int(np.abs(base[pl.cd] - base[pl.cs]).max()) - best)
    return np.array(gaps)


def check_hop_floor(rng, trials=2000, c_d=None, c_m=None):
    c = dp.kernel_costs(755)                                     # the placer's default constants (SDK 2.10 set)
    c_d = c["c_dist"] if c_d is None else c_d
    c_m = c["c_map"] if c_m is None else c_m
    worst = np.inf
    for _ in range(trials):
        E = int(rng.integers(1, 400))
        lanes = int(rng.integers(1, 60))
        dist = rng.integers(1, 200, lanes)                       # consumer lanes at these distances (>= 1)
        a = rng.multinomial(E, rng.dirichlet(np.ones(lanes)))
        # two lanes can share a distance (one on each side); a third cannot
        if np.bincount(dist).max() > 2:
            continue
        tau = (c_d * dist + c_m * a)[a > 0].max()
        worst = min(worst, tau - (np.sqrt(c_d * c_m * E) - c_d))
        assert tau >= np.sqrt(c_d * c_m * E) - c_d - 1e-9
    return worst


def check_rounds(rng, trials=50):
    for _ in range(trials):
        N, height = layered_dag(rng, 5, 6, 0.3)
        K = N.shape[0]
        pi = rng.integers(0, 4, K)
        r = rounds_for(N, pi, height, "round")
        dst = np.repeat(np.arange(K), np.diff(N.indptr))
        src = N.indices
        assert (r[dst] >= r[src] + (pi[dst] != pi[src])).all()
        # any legal schedule: start from r, add random delays, repair forward
        r2 = r + rng.integers(0, 3, K)
        for i in range(K):
            ins = N.indices[N.indptr[i]:N.indptr[i + 1]]
            if len(ins):
                r2[i] = max(r2[i], int((r2[ins] + (pi[ins] != pi[i])).max()))
        assert (r2 >= r).all()


def check_presets(presets, Ss):
    ok = True
    for preset in presets:
        mp = argparse.ArgumentParser()
        add_matrix_args(mp)
        sysd = build_system(matrix_cfg(mp.parse_args(["--preset", preset])))
        N = sp.csr_matrix(sysd["N"])
        N = sp.csr_matrix((np.ones(N.nnz, dtype=np.int8), N.indices.astype(np.int32), N.indptr.astype(np.int64)),
                          shape=N.shape)
        height = sysd["height"]
        dst, src = ss.edges(N)
        is_src = np.diff(N.indptr) == 0
        NT = N.T.tocsr()
        for S in Ss:
            lay = ss.make_layout(f"square:{S}")
            pc = ss.PLACER_CONSTS["sdk210"]                      # the placer's default set
            ss.C_MAP = pc["c_map"]
            ss.CTX.update(dst=dst, src=src, chunk=64, L0=pc["L0"], o=pc["o"], cs=pc["cs"], c1=ss.C1[pc["c1"]])
            c_lane = ss.C1[pc["c1"]] * lay.load * pc["cs"]
            lb = (c_lane * N.shape[0] + pc["o"] * np.ceil(N.shape[0] / 64)) / S
            line = f"  [{preset} S={S}] work bound {lb:9,.0f}:"
            for spec in ("tail", "center:64:4:2", "place"):
                if spec == "place":
                    pi, r, info = dp.place(N, height, S)
                    g = 2 * r
                    good = (r[dst] >= r[src] + (pi[dst] != pi[src])).all() and (r[is_src] == 0).all()
                    ok &= bool(good)
                else:
                    pi, g, r, _, fch = ss.schedule(N, NT, height, lay, spec)
                P = ss.build_pieces(N, dst, src, pi, g, lay, 64)
                T = ss.simulate(P, lay, pc["L0"], pc["o"], ss.C1[pc["c1"]], cs=pc["cs"])
                ok &= T >= lb
                # hop certificate: no producer piece's worst hop may be below its Theorem 2d floor (ratio >= 1)
                cert = dp.hop_certificate(P, dp.kernel_costs(S))
                P2 = P
                cons = np.repeat(np.arange(P2.n), np.diff(P2.dep_ptr))
                m = (P2.grp[cons] // 2) == (P2.grp[P2.dep_q] // 2) + 1
                if m.any():
                    H = np.zeros(P2.n)
                    np.maximum.at(H, P2.dep_q[m], (P2.dep_lat + ss.C_MAP * P2.dep_app)[m])
                    key = P2.dep_q[m].astype(np.int64) * (int(P2.lane.max()) + 1) + P2.lane[cons[m]]
                    _, first = np.unique(key, return_index=True)
                    E = np.bincount(P2.dep_q[m][first], weights=P2.dep_app[m][first], minlength=P2.n)
                    c = dp.kernel_costs(S)
                    F = np.sqrt(c["c_dist"] * c["c_map"] * E) - c["c_dist"]
                    ok &= bool((H[E > 0] >= F[E > 0] - 1e-6).all())
                line += f"  {spec} {T:9,.0f}"
            print(line + ("" if ok else "   <-- VIOLATION"))
    return ok


def check_deal(rng, trials=300):
    """Theorem 9 on random shares; returns the largest count / bound ratio seen and the block assignment's."""
    worst, worst_block = 0.0, 0.0
    for _ in range(trials):
        S = int(rng.integers(2, 40))
        kind = int(rng.integers(0, 3))
        if kind == 0:
            give = np.full(S, int(rng.integers(1, 30)))
        elif kind == 1:
            give = rng.integers(0, 30, S)
        else:
            give = np.where(rng.random(S) < 0.2, rng.integers(50, 400, S), rng.integers(0, 3, S))
        n = int(give.sum())
        if n == 0:
            continue
        seq = dp.deal(give)
        assert len(seq) == n and (np.bincount(seq, minlength=S) == give).all(), "deal() changed the shares"
        blk = np.repeat(np.arange(S), give)
        C = int((give > 0).sum())
        for m in sorted({1, 2, 3, 5, max(1, n // 7), max(1, n // 3), n}):
            if m > n:
                continue
            for s_, tag in ((seq, 0), (blk, 1)):
                oh = np.zeros((n + 1, S), dtype=np.int64)
                oh[np.arange(1, n + 1), s_] = 1
                cs = np.cumsum(oh, axis=0)
                win = (cs[m:] - cs[:-m]).max(axis=0)                 # most rows of class c in any window of m
                ratio = float((win / ((m + C) * give / n + 1.0)).max())
                if tag == 0:
                    assert ratio <= 1.0 + 1e-9, f"deal(): {win.max()} rows of one class in a window of {m} (bound broken)"
                    worst = max(worst, ratio)
                else:
                    worst_block = max(worst_block, ratio)
    return worst, worst_block


def check_hub(S=16):
    """A level-5 row reads 400 level-1 rows that are consecutive in index and have no other consumer (so they are
    free rows for the placement). Returns the largest number of them place() puts in one class."""
    n0, n1 = 64, 1600
    rows, cols = [], []
    off = [0, n0, n0 + n1]
    for i in range(n1):                                             # level 1 reads two samples
        rows += [off[1] + i] * 2
        cols += [i % n0, (7 * i + 3) % n0]
    lvl = [np.zeros(n0, np.int64), np.ones(n1, np.int64)]
    nxt = off[2]
    prev = [off[1] + i for i in range(0, 400, 50)]                  # a thin chain of levels 2..4 above a few rows
    for h in (2, 3, 4):
        cur = []
        for j in prev:
            rows.append(nxt); cols.append(j); cur.append(nxt); nxt += 1
        lvl.append(np.full(len(cur), h, np.int64))
        prev = cur
    hub = nxt
    for j in prev:                                                  # the hub: level 5, on top of the chain ...
        rows.append(hub); cols.append(j)
    src1 = [off[1] + i for i in range(800, 1200)]                   # ... and 400 consecutive level-1 rows, 4 levels down
    rows += [hub] * len(src1)
    cols += src1
    lvl.append(np.full(1, 5, np.int64))
    K = hub + 1
    N = sp.csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(K, K))
    height = np.concatenate(lvl)
    pi, r, info = dp.place(N, height, S, lam=0.5)
    cnt = np.bincount(pi[src1], minlength=S)
    free1 = sum(n for l, n, a, b in info["fill"] if l == 1)
    assert free1 >= len(src1), f"the hub's inputs are not free rows for the placer ({free1} free rows at level 1)"
    # negative control: the same placement with the block assignment that was used earlier
    keep = dp.deal
    dp.deal = lambda give: np.repeat(np.arange(len(give)), np.asarray(give, dtype=np.int64))
    try:
        pib, _, _ = dp.place(N, height, S, lam=0.5)
    finally:
        dp.deal = keep
    blk = int(np.bincount(pib[src1], minlength=S).max())
    return int(cnt.max()), len(src1), S, blk, free1


def main():
    rng = np.random.default_rng(0)
    w = check_legalize(rng)
    print(f"1. legalize vs brute force (400 instances): largest excess over the optimal max displacement {w:.2f} "
          f"classes (claim: <= 1)  PASS")
    g = check_bandwidth(rng)
    print(f"2. density bound <= exhaustive optimum on 60 random layered DAGs  PASS;  sweeps minus optimum (longest "
          f"consecutive-level edge, classes): equal on {int((g == 0).sum())}, +1 on {int((g == 1).sum())}, "
          f"+2 or more on {int((g >= 2).sum())} (max +{int(g.max())})")
    h = check_hop_floor(rng)
    print(f"3. hop floor sqrt(c_dist c_map E) - c_dist never exceeded the worst hop (smallest margin {h:.1f} cycles)  PASS")
    check_rounds(rng)
    print("4. rounds_for is the pointwise smallest legal schedule (50 random DAGs and class maps)  PASS")
    ok = check_presets(["tiny", "small"], [8, 16])
    print("5. work bound <= model T and every worst hop >= its floor, for tail / center / place on the presets; "
          "placement legal, sources in round 0  "
          + ("PASS" if ok else "FAIL"))
    wd, wb = check_deal(rng)
    hub_max, hub_n, hub_S, hub_blk, hub_free = check_hub()
    hub_lim = 2 * hub_n / hub_S + 2
    hub_ok = hub_max <= hub_lim and hub_blk > hub_lim          # the check must fail for the block assignment
    ok &= hub_ok
    print(f"6. deal(): largest count / bound over 300 random shares {wd:.2f} (claim: <= 1; the block assignment "
          f"reaches {wb:.1f})  PASS;  a hub's {hub_n} consecutive free inputs ({hub_free} free rows at their level): "
          f"at most {hub_max} in one of {hub_S} classes (even share {hub_n / hub_S:.0f}, limit {hub_lim:.0f}; with "
          f"the block assignment {hub_blk})  " + ("PASS" if hub_ok else "FAIL"))
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
