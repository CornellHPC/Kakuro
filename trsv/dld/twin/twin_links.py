#!/usr/bin/env python3
"""twin_links.py — where the twin's streams differ from the chip's, link by link (no clocks, no totals).

    python3 twin_links.py <cmp.npz from twin.py --save> <twin_tables.npz>

cmp.npz holds (twin - chip) of every matched event on its PE's own clock. For a stream from u to p the difference
    d(p's done) - d(u's done)
is (the twin's transit of the last word) - (the chip's), plus the error of the start offsets between the two PEs
(a few cycles for neighbours). Tabulated by the kind of link and by piece: a constant says a latency is off, a value
that grows with the piece length says a rate or a capacity is.
"""
import sys

import numpy as np

import evlog as E


def table(z, S, ev, K):
    key, d = z["key"], z["d"].astype(np.float32)
    m = ((key >> 12) & 15) == ev
    pe = (key[m] >> 20).astype(np.int64)
    pc = (key[m] & 0xFFF).astype(np.int64)
    out = np.full((S * S, K), np.nan, dtype=np.float32)
    ok = pc < K
    out[pe[ok], pc[ok]] = d[m][ok]
    return out


def line(nm, v, ln=None):
    v = v[np.isfinite(v)]
    if len(v) < 5:
        return
    s = f"    {nm:34s} n {len(v):9,d}  mean {v.mean():+8.1f}  p10/50/90 {np.percentile(v, 10):+7.0f} {np.percentile(v, 50):+7.0f} {np.percentile(v, 90):+7.0f}"
    print(s)


def main():
    z = np.load(sys.argv[1])
    tabs, par = E.load_tables(sys.argv[2])
    S, G = int(par["S"]), int(par["G"])
    n = S * S
    R = E.roles(S, G)
    px, py, d = R["px"], R["py"], R["d"]
    west = px < py
    K = tabs["len_row"].shape[1]
    lr, lc = tabs["len_row"], tabs["len_col"]
    s2 = table(z, S, E.S2_DONE, K)
    s1 = table(z, S, E.S1_DONE, K)
    cd = table(z, S, E.COL_DONE, K)
    bd = table(z, S, E.BC_DONE, K)
    bi = table(z, S, E.BC_ISSUE, K)
    step = np.where(west, -S, S)                       # one PE further from the diagonal along the row
    idx = np.arange(n)
    bins = ((1, 16), (17, 64), (65, 256), (257, 768), (769, 4096))

    def by_len(nm, v, ln):
        for lo, hi in bins:
            m = (ln >= lo) & (ln <= hi)
            if m.any():
                line(f"{nm} [{lo}-{hi}]", v[m])

    print("row: member <- the member one further out (segment chain, one hop): d(p) - d(u)")
    p = np.flatnonzero((~R["root"]) & R["seg_rx"] & ~R["leader"])
    u = p + step[p]
    by_len("member", (s2[p] - s2[u]).ravel(), lr[p].ravel())
    line("member, piece 0", s2[p, 0] - s2[u, 0])
    for dd in (2, 5, 10, 15, 20, 24, 25, 26):
        q = p[(d[p] - 1) % G + 1 == dd]
        line(f"  piece 0, position {dd} in its segment", s2[q, 0] - s2[q + step[q], 0])
    print("row: leader's segment input (its s2) <- the member next to it")
    p = np.flatnonzero((~R["root"]) & R["seg_rx"] & R["leader"])
    u = p + step[p]
    by_len("leader s2", (s2[p] - s2[u]).ravel(), lr[p].ravel())
    line("leader s2, piece 0", s2[p, 0] - s2[u, 0])
    print("row: leader chain (its s1, or the diagonal's) <- the leader G further out (its s1; the farthest one's s2)")
    p = np.flatnonzero(R["has_s1"] & ~R["root"])
    u = p + G * step[p]
    up = np.where(R["has_s1"][u][:, None], s1[u], s2[u])
    by_len("leader s1", (s1[p] - up).ravel(), lr[p].ravel())
    line("leader s1, piece 0", s1[p, 0] - up[:, 0])
    line("  piece 0, west of the diagonal", (s1[p, 0] - up[:, 0])[west[p]])
    line("  piece 0, east of the diagonal", (s1[p, 0] - up[:, 0])[~west[p]])
    far = ~R["has_s1"][u]
    line("  piece 0, from the farthest leader", (s1[p, 0] - up[:, 0])[far])
    line("  piece 0, from a combining leader", (s1[p, 0] - up[:, 0])[~far])
    print("row: the diagonal <- its two first leaders (the diagonal's s1 / s2 against the leader's s1)")
    dg = np.arange(1, S - 1) * S + np.arange(1, S - 1)
    for nm, nb in (("west leader (px - 1)", dg - S), ("east leader (px + 1)", dg + S)):
        upn = np.where(R["has_s1"][nb][:, None], s1[nb], s2[nb])
        line(f"diagonal s1 - {nm}, piece 0", s1[dg, 0] - upn[:, 0])
        line(f"diagonal s2 - {nm}, piece 0", s2[dg, 0] - upn[:, 0])
    print("row: a PE's own op, issue -> done is in twin.py's table; the diagonal: bc_issue - its later reduce stamp (same PE)")
    line("diagonal bc_issue - max(s1, s2 done), piece 0", bi[dg, 0] - np.fmax(s1[dg, 0], s2[dg, 0]))
    print("column: receiver <- the diagonal's send (col_done - bc_done), by distance, and between neighbours")
    x_of = px * S + px
    v = cd - bd[x_of]
    for lo, hi in ((1, 1), (2, 8), (9, 64), (65, 256), (257, 754)):
        m = (d >= lo) & (d <= hi)
        line(f"distance {lo}-{hi}", v[m].ravel())
    by_len("all distances", v[d > 0].ravel(), lc[x_of][d > 0].ravel())
    line("piece 0", v[d > 0, 0])
    far1 = np.where(py > px, idx + 1, idx - 1)
    ok = (d >= 1) & (np.where(py > px, py < S - 1, py > 0))
    q = idx[ok]
    v2 = cd[far1[q]] - cd[q]
    by_len("neighbour further out - nearer", v2.ravel(), lc[x_of[q]].ravel())
    line("neighbours, piece 0", v2[:, 0])
    print("column: the first piece, col_done - bc_issue of the diagonal, by distance")
    v0 = cd[:, 0] - bi[x_of, 0]
    for lo, hi in ((1, 1), (2, 8), (9, 64), (65, 256), (257, 754)):
        m = (d >= lo) & (d <= hi)
        line(f"distance {lo}-{hi}", v0[m])


if __name__ == "__main__":
    main()
