#!/usr/bin/env python3
"""mcast_law.py — the multicast as the receivers saw it (open loop: measured issue times in, completion out).

    python3 mcast_law.py <ops.npz> <twin_tables.npz>

Column x, piece q: the diagonal (x, x) issues the multicast at t_bc (its clock); receiver (x, y) had issued its
receive at I_y and its completion task starts at D_y (its clock). For receivers that were waiting (I_y well before
t_bc) and whose task started on an idle CE:
    D_y - t_bc = L0 + h |y - x| + s len + b (y - x)        (b: the clocks' skew per PE row left by the aligned start)
Printed by piece length class, with residual quantiles: where one line fits (short pieces) and where the column's
other receivers hold the stream (long pieces).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evlog as E                                                   # noqa: E402


def main():
    O = np.load(sys.argv[1])
    tabs, par = E.load_tables(sys.argv[2])
    S = par["S"]
    kind, pc, pe, ln, ti, td, qd = (O[k] for k in ("kind", "piece", "pe", "len", "t_issue", "t_done", "queued"))
    MC = int(pc.max()) + 2
    # the diagonal's multicast issue per (column, piece)
    m3 = kind == 3
    tbc = np.full((S, MC), -1, dtype=np.int64)
    x3 = pe[m3] // S
    assert (pe[m3] % S == x3).all()
    tbc[x3, pc[m3]] = ti[m3]
    tbd = np.full((S, MC), -1, dtype=np.int64)
    tbd[x3, pc[m3]] = td[m3]
    m0 = kind == 0
    x, y, q = pe[m0] // S, pe[m0] % S, pc[m0]
    I, D, L, Q = ti[m0].astype(np.int64), td[m0].astype(np.int64), ln[m0].astype(np.int64), qd[m0]
    T = tbc[x, q]
    ok = T >= 0
    print(f"receives {len(I):,}; with a multicast issue logged {int(ok.sum()):,}; task queued {Q.mean() * 100:.1f} %")
    lat = D - T
    wait = T - I                       # > 0: the receiver had issued before the multicast was issued (two clocks)
    dy = (y - x).astype(np.int64)
    ad = np.abs(dy)
    for margin in (300,):
        base = ok & ~Q & (wait > margin)
        print(f"\nwaiting receivers (issued > {margin} cycles before the multicast, task on an idle CE): {int(base.sum()):,}")
        for lo, hi in ((1, 17), (17, 33), (33, 65), (65, 129), (129, 257), (257, 513), (513, 769), (769, 1025)):
            m = base & (L >= lo) & (L < hi)
            if m.sum() < 2000:
                continue
            X = np.c_[np.ones(m.sum()), ad[m], L[m], dy[m]]
            yv = lat[m].astype(np.float64)
            keep = np.ones(len(yv), dtype=bool)
            for _ in range(3):
                c, *_r = np.linalg.lstsq(X[keep], yv[keep], rcond=None)
                r = yv - X @ c
                mad = np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-9
                keep = np.abs(r - np.median(r[keep])) <= 6 * 1.4826 * max(mad, 1.0)
            qs = np.percentile(r, [1, 10, 50, 90, 99])
            print(f"  len {lo:4d}-{hi - 1:4d}: n={int(m.sum()):9,} kept {keep.mean() * 100:5.1f} %  L0={c[0]:8.2f}  per_hop={c[1]:6.3f}  "
                  f"per_word={c[2]:6.3f}  skew_per_row={c[3]:7.3f}   resid p1/10/50/90/99 = {qs[0]:.0f}/{qs[1]:.0f}/{qs[2]:.0f}/{qs[3]:.0f}/{qs[4]:.0f}"
                  f"  sd(kept) {r[keep].std():.1f}")
    # the sender's own completion: bc_done - bc_issue against the words (the diagonal's task on an idle CE or queued)
    m = m3 & (ln > 0)
    d3 = (td[m] - ti[m]).astype(np.float64)
    l3 = ln[m].astype(np.float64)
    print(f"\nmulticast at the diagonal: bc_done - bc_issue, n={int(m.sum()):,}, queued {O['queued'][m].mean() * 100:.1f} %")
    for lo, hi in ((1, 33), (33, 129), (129, 257), (257, 513), (513, 769), (769, 1025)):
        mm = (l3 >= lo) & (l3 < hi)
        if mm.sum() < 30:
            continue
        print(f"  len {lo:4d}-{hi - 1:4d}: n={int(mm.sum()):6,}  duration p1/10/50/90 = {np.percentile(d3[mm], [1, 10, 50, 90]).round(0)}  "
              f"per word p10/50 = {np.percentile(d3[mm] / l3[mm], [10, 50]).round(2)}")


if __name__ == "__main__":
    main()
