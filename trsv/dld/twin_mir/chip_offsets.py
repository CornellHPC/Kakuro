#!/usr/bin/env python3
"""chip_offsets.py — the start of every PE on one clock (what the aligned start leaves), from a chip log alone.

    python3 chip_offsets.py <prof_events.npz> [--gap 150] [--hop 2.07] [--out offsets.npz] [--cmp other.npz]

Every stamp is on its PE's own clock (0 = the PE's start stamp), so every interval between two PEs carries the
difference of two unknown starts o. Two kinds of intervals do not depend on what the kernel was doing:

  column  col_done(x, y, k): the last word of piece k of column x arrives at (x, y). A stamp taken by a task that woke
          an idle PE (the entry before is a task end at least --gap cycles earlier) is the arrival + a constant, and
          the arrival is the send + a latency of the distance:  T[x, y, k] = a[x, y] + b[x, k]  EXACTLY (the same
          differences for every piece, to the cycle), with
              a[x, y] = const_x + hop |y - x| - o(x, y)
  row     s2_done(p, k) - s2_done(u, k), u = p's upstream neighbour in its segment chain (one hop)
              = c_row + o(u) - o(p)      when the word did not wait: the minimum over the pieces.

The columns give every PE against its column, o(x, y) = g(x) + hop |y - x| - a[x, y]; the rows tie the columns:
between the PE columns j and j + 1 the rows west of their diagonal (flow to the east) see c' + g(j) - g(j + 1), the
rows east of it (flow to the west) c' + g(j + 1) - g(j), hundreds of rows each (the mode is used).

Gauges (choices, not facts; no stamp on a PE's own clock, the totals included, depends on them as long as the
model's latencies are read off the same offsets):
  - the latencies are taken equal in both directions: a start tilted linearly over the wafer cannot be told from a
    latency that depends on the direction (every loop of streams crosses equal lengths both ways);
  - hop: a start with a term in |px - py| cannot be told from a column hop and a row hop that differ by it. --hop is
    the column's; the fit prints the |px - py| term the starts are left with.
"""
import sys

import numpy as np

import evlog as E


def arg(name, default=None, cast=str):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return v
    return default


def events(L, ev, gap):
    """(pe, piece, t, woke-idle) of every event ev."""
    ent, pe = np.nonzero(L.ids == ev)
    t = L.t[ent, pe].astype(np.int64)
    ok = ent > 0
    pid = np.where(ok, L.ids[np.maximum(ent - 1, 0), pe], -1)
    pt = np.where(ok, L.t[np.maximum(ent - 1, 0), pe], 0).astype(np.int64)
    idle = (pid == E.TASK_END) & (t - pt >= gap)
    return pe, L.pcs[ent, pe].astype(np.int64), t, idle


def table(n, K, pe, pc, t, idle):
    a = np.full((n, K), np.nan, dtype=np.float32)
    m = idle & (pc < K)
    a[pe[m], pc[m]] = t[m]
    return a


def low2(x):
    """Along the last axis: the lowest value that at least two samples share (waiting only adds, and a single low
    sample can be a stamp that is a cycle early); nan when no two agree. Also how many share it."""
    v = np.sort(np.where(np.isfinite(x), np.rint(x), np.inf), axis=-1)
    same = (v[..., 1:] == v[..., :-1]) & np.isfinite(v[..., 1:])
    first = same.argmax(axis=-1)
    has = same.any(axis=-1)
    val = np.take_along_axis(v, first[..., None], axis=-1)[..., 0]
    cnt = (v == val[..., None]).sum(axis=-1)
    return np.where(has, val, np.nan), np.where(has, cnt, 0)


def mode_by(key, val, n, lo=-400, hi=600):
    """mode of round(val) per key, the count, the share within 1 of the mode."""
    v = np.clip(np.rint(val).astype(np.int64), lo, hi) - lo
    W = hi - lo + 1
    h = np.bincount(key * W + v, minlength=n * W).reshape(n, W)
    cnt = h.sum(axis=1)
    m = h.argmax(axis=1)
    idx = np.arange(n)
    near = h[idx, m] + h[idx, np.maximum(m - 1, 0)] * (m > 0) + h[idx, np.minimum(m + 1, W - 1)] * (m < W - 1)
    return np.where(cnt > 0, m + lo, np.nan).astype(np.float64), cnt, near / np.maximum(cnt, 1)


def offsets(L, gap=150, hop=2.0, verbose=True, tail=5):
    S, G = L.S, L.G
    n = S * S
    R = E.roles(S, G)
    px, py, d = R["px"], R["py"], R["d"]
    west = px < py
    say = print if verbose else (lambda *a, **k: None)

    # ---- columns: T[x, y, k] = a[x, y] + b[x, k]
    pe_c, pc_c, t_c, id_c = events(L, E.COL_DONE, gap)
    pe_b, pc_b, t_b, id_b = events(L, E.BC_DONE, gap)
    K = int(max(pc_c.max(), pc_b.max())) + 1
    T = np.full((S, S, K), np.nan, dtype=np.float32)
    T[px[pe_c[id_c]], py[pe_c[id_c]], pc_c[id_c]] = t_c[id_c]
    # the last pieces of a column arrive when the rows are done: the receivers run nothing else, so a receive op
    # does not lag the arrival (a busy receiver's does, by a different amount in every piece)
    if tail:
        kx = np.where(np.isfinite(T).any(axis=1), np.arange(K)[None, :], -1).max(axis=1)      # last piece of column x
        T = np.where(np.arange(K)[None, None, :] < (kx - tail + 1)[:, None, None], np.float32(np.nan), T)
    # neighbours in a column see the same last word one hop apart: the difference is the same for every piece (to a
    # cycle) unless the word waited between the two. The median over the pieces, and how many pieces agree with it.
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    dT = T[:, 1:, :] - T[:, :-1, :]                                      # [x, y, k]: (x, y + 1) - (x, y)
    xx, yy = np.meshgrid(np.arange(S), np.arange(S - 1), indexing="ij")
    up = yy >= xx + 1                                                    # both above the diagonal: the flow is +y
    dn = yy + 1 <= xx - 1                                                # both below: the flow is -y
    use = up | dn
    fn = np.where(up[:, :, None], dT, -dT)                               # far - near = hop + o(near) - o(far) + waiting
    if tail:
        V = np.nanmedian(fn, axis=2)
        agree = (np.abs(fn - V[:, :, None]) <= 0.5).sum(axis=2)
    else:
        V, agree = low2(fn)
    nsamp = np.isfinite(dT).sum(axis=2)
    med = np.nanmedian(fn, axis=2)
    say(f"  columns: col_done stamps {len(t_c):,}, by an idle wake {int(id_c.sum()):,}; pieces up to {K}; links between "
        f"neighbours {int(use.sum()):,}: samples p1/10/50 {np.percentile(nsamp[use], [1, 10, 50]).tolist()}, sharing the "
        f"lowest repeated value p1/10/50 {np.percentile(agree[use], [1, 10, 50]).tolist()}; links without one "
        f"{int((agree[use] < 2).sum()):,}; links where it is below the median {int((V[use] < med[use] - 0.5).sum()):,}")
    say(f"    far - near: p1/10/50/90/99 {np.nanpercentile(V[use], [1, 10, 50, 90, 99]).tolist()}, mean {np.nanmean(V[use]):.3f}"
        f" (above the diagonal {np.nanmean(V[up]):.3f}, below {np.nanmean(V[dn]):.3f})")
    V = np.where(np.isfinite(V), V, np.nanmin(fn, axis=2))
    V = np.where(np.isfinite(V), V, hop)
    a = np.zeros((S, S))
    Vu = np.where(up, V, 0.0)
    Vd = np.where(dn, V, 0.0)
    cu = np.cumsum(Vu, axis=1)                                           # a[x, y + 1] for y >= x + 1: sum of V[x, x+1 .. y]
    a[:, 1:] += np.where(up, cu, 0.0)
    cd = np.cumsum(Vd[:, ::-1], axis=1)[:, ::-1]                         # a[x, y] for y + 1 <= x - 1: sum of V[x, y .. x-2]
    a[:, :-1] += np.where(dn, cd, 0.0)
    # the two sides of a diagonal: both first neighbours are one hop away
    dgx = np.arange(1, S - 1)
    cx = T[dgx, dgx - 1, :] - T[dgx, dgx + 1, :]
    with np.errstate(all="ignore"):
        cross = np.nanmedian(cx, axis=1)
        # waiting can be on either side here: the value most pieces share
        vals = np.rint(cx)
        cnts = (vals[:, :, None] == vals[:, None, :]).sum(axis=2).astype(float)
        cnts[~np.isfinite(vals)] = -1
        best = cnts.argmax(axis=1)
        cross = np.where(cnts.max(axis=1) >= 2, vals[np.arange(len(dgx)), best], cross)
    cross_n = (np.abs(cx - cross[:, None]) <= 0.5).sum(axis=1)
    say(f"    across the diagonal ((x, x - 1) - (x, x + 1)): agreeing pieces p1/10/50 "
        f"{np.percentile(cross_n, [1, 10, 50]).tolist()}; values p1/50/99 {np.nanpercentile(cross, [1, 50, 99]).tolist()}")
    xl, yl = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
    low = yl < xl
    crs = np.zeros(S)
    crs[1:-1] = np.where(np.isfinite(cross), cross, 0.0)
    a = a + np.where(low, crs[:, None], 0.0)
    a = a.reshape(n)                                                     # index px * S + py: arrival against (x, x + 1)
    a[px == py] = np.nan
    b = None

    # ---- rows: the segment chain (stage 2), one hop, members only
    pe_s, pc_s, t_s, id_s = events(L, E.S2_DONE, gap)
    K2 = int(pc_s.max()) + 1
    S2 = table(n, K2, pe_s, pc_s, t_s, id_s)
    has_u = (~R["root"]) & R["seg_rx"] & ~R["leader"]
    p = np.flatnonzero(has_u)
    u = np.where(west[p], p - S, p + S)                                  # px -/+ 1: one further from the diagonal
    Rv = np.full(len(p), np.nan)
    nclean = np.zeros(len(p), dtype=np.int64)
    for i0 in range(0, len(p), 100000):
        sl = slice(i0, i0 + 100000)
        Rv[sl], nclean[sl] = low2(S2[p[sl]] - S2[u[sl]])
    Q = Rv + a[u] - a[p]                                                 # = c' + g(px_u) - g(px_p)
    okq = np.isfinite(Q)
    say(f"  rows: links {len(p):,}, with a lowest repeated value {int(np.isfinite(Rv).sum()):,}: p1/10/50/90/99 "
        f"{np.nanpercentile(Rv, [1, 10, 50, 90, 99]).tolist()}")
    jw = okq & west[p]                                                   # flow east: u = (j, y), p = (j + 1, y)
    je = okq & ~west[p]                                                  # flow west: u = (j + 1, y), p = (j, y)
    A, nA, sA = mode_by(px[u[jw]], Q[jw], S)
    B, nB, sB = mode_by(px[p[je]], Q[je], S)
    both = (nA >= 30) & (nB >= 30)
    cp = 0.5 * (A + B)
    c0 = float(np.nanmedian(cp[both]))
    dg = np.where(both, 0.5 * (B - A), np.where(nA >= nB, c0 - A, B - c0))[:S - 1]
    say(f"  rows between two PE columns: c' = {c0:.2f} (over the column pairs: sd {np.nanstd(cp[both]):.2f}, p1/50/99 "
        f"{np.nanpercentile(cp[both], [1, 50, 99]).tolist()}); share of the links within 1 of their mode: flow east "
        f"{np.average(sA[nA > 0], weights=nA[nA > 0]) * 100:.1f} %, flow west {np.average(sB[nB > 0], weights=nB[nB > 0]) * 100:.1f} %; "
        f"column pairs without both directions {int((~both[:S - 1]).sum())}")
    dg = np.where(np.isfinite(dg), dg, 0.0)
    g = np.r_[0.0, np.cumsum(dg)]
    o = g[px] + hop * d - a
    # ---- the diagonals: bc_done(x, k) by an idle wake against the column's b[x, k]
    BCt = np.full((S, K), np.nan)
    mdiag = id_b & (px[pe_b] == py[pe_b])
    BCt[px[pe_b[mdiag]], pc_b[mdiag]] = t_b[mdiag]
    od = np.full(S, np.nan)
    xs = np.arange(S - 1)
    od[:S - 1] = np.nanmedian(BCt[xs] - T[xs, xs + 1, :], axis=1)        # bc_done - arrival at (x, x + 1): a = 0 there
    dgn = np.arange(S) * S + np.arange(S)
    og = g + od                                                          # + c_col
    nbm = np.full(S, np.nan)
    nbm[1:-1] = 0.5 * (o[dgn[1:-1] - 1] + o[dgn[1:-1] + 1])
    c_col = float(np.nanmedian(nbm - og))
    o[dgn] = og + c_col
    miss = ~np.isfinite(o[dgn])
    o[dgn[miss]] = nbm[miss]
    say(f"  diagonals: {int(np.isfinite(od).sum())} of {S} from an idle-wake bc_done (sd against their two column "
        f"neighbours {np.nanstd(og + c_col - nbm):.1f}), the others from the neighbours")
    o -= np.nanmean(o)
    return dict(o=o, g=g, a=a, c_row=c0 - hop, hop=hop, K=K, cp=cp, A=A, B=B, nA=nA, nB=nB, row_p=p, row_u=u, row_R=Rv,
                od=od, S=S, G=G)


def describe(o, S, name=""):
    f = o.reshape(S, S)                                        # [px, py]
    x, y = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
    ok = np.isfinite(f)
    A = np.c_[np.ones(ok.sum()), x[ok], y[ok], np.abs(x - y)[ok]]
    c, *_ = np.linalg.lstsq(A, f[ok], rcond=None)
    r = np.full((S, S), np.nan)
    r[ok] = f[ok] - A @ c
    print(f"  {name} starts: PEs {int(ok.sum()):,}; sd {np.nanstd(f):.1f}, range {np.nanmin(f):.0f} .. {np.nanmax(f):.0f}; "
          f"plane {c[1]:+.4f} per PE column, {c[2]:+.4f} per PE row, {c[3]:+.4f} per |px - py|; off it sd {np.nanstd(r):.1f}")
    bx = np.linspace(0, S, 17).astype(int)
    print("    mean by 16 bands of PE columns: " + " ".join(f"{np.nanmean(f[a:b]):+.0f}" for a, b in zip(bx[:-1], bx[1:])))
    print("    mean by 16 bands of PE rows:    " + " ".join(f"{np.nanmean(f[:, a:b]):+.0f}" for a, b in zip(bx[:-1], bx[1:])))
    cm, rm = np.nanmean(f, axis=1), np.nanmean(f, axis=0)
    sep = f - cm[:, None] - rm[None, :] + np.nanmean(f)
    print(f"    f(px) + r(py) leaves sd {np.nanstd(sep):.2f}, p1/99 {np.nanpercentile(sep, [1, 99]).round(1).tolist()}; "
          f"steps between neighbours: along a PE row p1/10/50/90/99 "
          f"{np.nanpercentile(np.diff(f, axis=0), [1, 10, 50, 90, 99]).round(1).tolist()}, along a PE column "
          f"{np.nanpercentile(np.diff(f, axis=1), [1, 10, 50, 90, 99]).round(1).tolist()}")
    return cm, rm


def main():
    gap = arg("--gap", 150, int)
    hop = arg("--hop", 2.0, float)
    tail = arg("--tail", 5, int)
    out = arg("--out")
    cmp_ = arg("--cmp")
    L = E.EvLog(sys.argv[1])
    print(f"chip_offsets.py {sys.argv[1]} gap {gap} hop {hop} tail {tail}")
    r = offsets(L, gap, hop, tail=tail)
    o = r["o"]
    describe(o, L.S)
    if out:
        np.savez_compressed(out, **r)
        print(f"saved {out}")
    if cmp_:
        o2 = np.load(cmp_)["o"]
        ok = np.isfinite(o) & np.isfinite(o2)
        dd = (o - o2)[ok]
        print(f"against {cmp_}: PEs {int(ok.sum()):,}; difference mean {dd.mean():+.2f} sd {dd.std():.2f} p1/50/99 "
              f"{np.percentile(dd, [1, 50, 99]).round(1).tolist()}; correlation {np.corrcoef(o[ok], o2[ok])[0, 1]:.4f}")
        describe(np.where(ok, o - o2, np.nan), L.S, "difference of the")


if __name__ == "__main__":
    main()
