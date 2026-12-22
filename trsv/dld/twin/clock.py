#!/usr/bin/env python3
"""clock.py — is the residual of the multicast law a per-PE clock offset (what --align leaves) or coupling?

    python3 clock.py <ops.npz> <twin_tables.npz> [--out clock.npz] [--margin 600] [--cmp other_clock.npz]

A column piece (x, q) is CALM when every receiver of column x had issued its receive more than `margin` cycles before
the diagonal issued the multicast (their clocks against the diagonal's), so no receiver holds the stream. On calm
pieces, for receivers whose completion task started on an idle CE:
    D_y - t_bc = L0 + h |y - x| + c len  +  (o_diag(x) - o(x, y))
with o(p) = the PE's start on a common clock. The residual's per-PE median over the PE's calm pieces is then its
offset against its column's diagonal; the spread inside a PE is what is NOT a clock.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evlog as E                                                   # noqa: E402


def arg(name, default=None, cast=str):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return v
    return default


def main():
    out = arg("--out")
    margin = arg("--margin", 600, int)
    cmp_ = arg("--cmp")
    O = np.load(sys.argv[1])
    tabs, par = E.load_tables(sys.argv[2])
    S = par["S"]
    kind, pc, pe, ln, ti, td, qd = (O[k] for k in ("kind", "piece", "pe", "len", "t_issue", "t_done", "queued"))
    MC = int(pc.max()) + 2
    m3 = kind == 3
    tbc = np.full((S, MC), -1, dtype=np.int64)
    x3 = pe[m3] // S
    tbc[x3, pc[m3]] = ti[m3]
    m0 = kind == 0
    p0 = pe[m0].astype(np.int64)
    x, y, q = p0 // S, p0 % S, pc[m0].astype(np.int64)
    I, D, L, Q = ti[m0].astype(np.int64), td[m0].astype(np.int64), ln[m0].astype(np.int64), qd[m0]
    T = tbc[x, q]
    wait = T - I
    key = x * MC + q
    minwait = np.full(S * MC, 1 << 40, dtype=np.int64)
    np.minimum.at(minwait, key, wait)
    nrecv = np.bincount(key, minlength=S * MC)
    calm_piece = (minwait > margin) & (nrecv > 0)
    print(f"column pieces {int((nrecv > 0).sum()):,}; calm (every receiver waiting > {margin}): {int(calm_piece.sum()):,}; "
          f"min wait over the receivers p10/50/90 = {np.percentile(minwait[nrecv > 0], [10, 50, 90]).round(0)}")
    calm = calm_piece[key] & ~Q
    lat = (D - T).astype(np.float64)
    dy = (y - x).astype(np.float64)
    ad = np.abs(dy)
    print(f"receives on calm pieces with the task on an idle CE: {int(calm.sum()):,} of {len(I):,}; "
          f"lengths p10/50/90 = {np.percentile(L[calm], [10, 50, 90]).round(0)}")
    X = np.c_[np.ones(calm.sum()), ad[calm], L[calm], dy[calm]]
    yv = lat[calm]
    keep = np.ones(len(yv), dtype=bool)
    for _ in range(4):
        c, *_r = np.linalg.lstsq(X[keep], yv[keep], rcond=None)
        r = yv - X @ c
        mad = np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-9
        keep = np.abs(r - np.median(r[keep])) <= 6 * 1.4826 * max(mad, 1.0)
    print(f"  law on calm pieces: L0={c[0]:.2f}  per_hop={c[1]:.4f}  per_word={c[2]:.4f}  plane_per_row={c[3]:.4f}  kept {keep.mean() * 100:.1f} %"
          f"  resid p1/10/50/90/99 = {np.percentile(r, [1, 10, 50, 90, 99]).round(0)}  sd(kept) {r[keep].std():.1f}")
    for lo, hi in ((1, 17), (17, 65), (65, 257), (257, 769), (769, 1025)):
        mm = (L[calm] >= lo) & (L[calm] < hi)
        if mm.sum() > 100:
            print(f"    len {lo:4d}-{hi - 1:4d}: n={int(mm.sum()):9,} resid p10/50/90 = {np.percentile(r[mm], [10, 50, 90]).round(0)}")
    # per-PE: median residual (with the plane put back: the offset includes it) and the spread inside the PE
    rr = r + c[3] * dy[calm]
    pidx = p0[calm]
    order = np.argsort(pidx, kind="stable")
    ps, rs = pidx[order], rr[order]
    cuts = np.flatnonzero(np.diff(ps)) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, len(ps)]
    upe = ps[starts]
    cnt = ends - starts
    med = np.array([np.median(rs[a:b]) for a, b in zip(starts, ends)])
    mad_in = np.array([np.median(np.abs(rs[a:b] - np.median(rs[a:b]))) for a, b in zip(starts, ends)])
    rng_in = np.array([rs[a:b].max() - rs[a:b].min() for a, b in zip(starts, ends)])
    m3_ = cnt >= 3
    print(f"\nper PE: {len(upe):,} PEs with calm receives; {int(m3_.sum()):,} with >= 3")
    print(f"  across PEs: sd of the per-PE median = {med[m3_].std():.1f}  p1/10/50/90/99 = {np.percentile(med[m3_], [1, 10, 50, 90, 99]).round(0)}")
    print(f"  inside a PE: MAD p50/90/99 = {np.percentile(mad_in[m3_], [50, 90, 99]).round(1)}   range p50/90/99 = {np.percentile(rng_in[m3_], [50, 90, 99]).round(0)}")
    off = np.full(S * S, np.nan)
    off[upe] = med                                  # = o_diag(x) - o(x, y) + noise
    off2 = off.reshape(S, S)                        # [px, py]
    # structure: plane in (px, py), then profiles
    gx, gy = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
    ok = np.isfinite(off2)
    A = np.c_[np.ones(ok.sum()), gx[ok], gy[ok]]
    cp, *_r = np.linalg.lstsq(A, off2[ok], rcond=None)
    res = off2[ok] - A @ cp
    print(f"  plane fit of (o_diag - o): const {cp[0]:.1f}, per PE column {cp[1]:.4f}, per PE row {cp[2]:.4f}; sd off the plane {res.std():.1f}")
    # relative to the diagonal: d = py - px
    dd = (gy - gx)[ok]
    for lo, hi in ((-754, -500), (-500, -250), (-250, -50), (-50, 0), (1, 51), (51, 251), (251, 501), (501, 755)):
        mm = (dd >= lo) & (dd < hi)
        if mm.sum() > 100:
            print(f"    py - px in [{lo:5d}, {hi:5d}): n={int(mm.sum()):7,}  median offset {np.median(off2[ok][mm]):7.1f}  sd {off2[ok][mm].std():6.1f}")
    if out:
        np.savez(out, off=off2, cnt=np.bincount(upe, weights=cnt, minlength=S * S).reshape(S, S), law=c)
        print(f"saved {out}")
    if cmp_:
        o2 = np.load(cmp_)["off"]
        both = np.isfinite(off2) & np.isfinite(o2)
        a, b = off2[both], o2[both]
        print(f"\nagainst {cmp_}: PEs in both {int(both.sum()):,}; correlation {np.corrcoef(a, b)[0, 1]:.4f}; "
              f"sd of the difference {np.std(a - b):.1f} (sd of each {a.std():.1f}, {b.std():.1f}); "
              f"slope b on a {np.polyfit(a, b, 1)[0]:.3f}")


if __name__ == "__main__":
    main()
