#!/usr/bin/env python3
"""twin_offsets.py — the start offsets of the PEs (what the aligned start leaves) from a chip log against the twin.

    python3 twin_offsets.py <cmp.npz from twin.py --save> <S> [--out offsets.npy] [--cmp other_offsets.npy]

Every event is on its PE's own clock (0 = the PE's start stamp). A PE's first column piece is sent by its column's
diagonal, so (twin - chip) of its first col_done is
    d(x, y) = o(x, y) - o(x, x) + (the twin's latency error, a function of |y - x|)
with o = the PE's start on a common clock. Model: o(x, y) = r[y] + cx * x (a PE row is launched as one wave from the
west edge; the rows start when their own command arrives), so d = r[y] - r[x] + c0 + c1 |y - x| + cs (y - x)...
the last term is not separable from r and is left in it. Least squares for r (gauge: mean 0), c0, c1.
"""
import sys

import numpy as np

COL_DONE, S2_DONE, S1_DONE, S2_ISSUE, PACK_START = 1, 8, 6, 7, 3


def arg(name, default=None, cast=str):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return v
    return default


def first_events(z, S, ev, piece=0):
    key, d = z["key"], z["d"].astype(np.float64)
    m = (((key >> 12) & 15) == ev) & ((key & 0xFFF) == piece)
    pe = (key[m] >> 20).astype(np.int64)
    out = np.full(S * S, np.nan)
    out[pe] = d[m]
    return out.reshape(S, S)                     # [px, py]


def solve_rows(D, S, with_abs=True):
    """D[x, y] ~ r[y] - r[x] + c0 + c1 |y - x|: returns r, c0, c1, residual."""
    x, y = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
    ok = np.isfinite(D) & (x != y)
    xs, ys, ds = x[ok], y[ok], D[ok]
    # normal equations of the row terms: a graph Laplacian; solve by a few sweeps of block coordinate descent
    r = np.zeros(S)
    c0, c1 = 0.0, 0.0
    ad = np.abs(ys - xs).astype(np.float64)
    for it in range(60):
        res = ds - (c0 + c1 * ad)
        # r[y] gets +res, r[x] gets -res
        num = np.bincount(ys, weights=res + r[xs], minlength=S) + np.bincount(xs, weights=-(res - r[ys]), minlength=S)
        den = np.bincount(ys, minlength=S) + np.bincount(xs, minlength=S)
        r_new = num / np.maximum(den, 1)
        r_new -= r_new.mean()
        r = 0.5 * r + 0.5 * r_new
        rr = ds - (r[ys] - r[xs])
        A = np.c_[np.ones(len(rr)), ad] if with_abs else np.ones((len(rr), 1))
        c, *_ = np.linalg.lstsq(A, rr, rcond=None)
        c0, c1 = float(c[0]), float(c[1]) if with_abs else 0.0
    resid = np.full((S, S), np.nan)
    resid[ok] = ds - (r[ys] - r[xs] + c0 + c1 * ad)
    return r, c0, c1, resid


def main():
    out = arg("--out")
    cmp_ = arg("--cmp")
    z = np.load(sys.argv[1])
    S = int(sys.argv[2])
    D = first_events(z, S, COL_DONE)
    x, y = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
    ok = np.isfinite(D)
    print(f"first col_done (twin - chip): n={int(ok.sum()):,} mean {np.nanmean(D):+.1f} sd {np.nanstd(D):.1f}")
    # plain structure first
    dy = (y - x)[ok].astype(np.float64)
    A = np.c_[np.ones(ok.sum()), dy, np.abs(dy)]
    c, *_ = np.linalg.lstsq(A, D[ok], rcond=None)
    r0 = D[ok] - A @ c
    print(f"  plane + V fit: const {c[0]:+.1f}  per row (signed, y - x) {c[1]:+.4f}  per hop (|y - x|) {c[2]:+.4f}  residual sd {r0.std():.1f}")
    r, c0, c1, resid = solve_rows(D, S)
    print(f"  per-row offsets r[py] + latency: c0 {c0:+.1f}  per hop {c1:+.4f}  residual sd {np.nanstd(resid):.1f}  "
          f"(r: sd {r.std():.1f}, min {r.min():.0f}, max {r.max():.0f})")
    sl = np.polyfit(np.arange(S), r, 1)
    print(f"  r[py]: slope {sl[0]:+.4f} cycles per row; sd off the line {np.std(r - np.polyval(sl, np.arange(S))):.1f}")
    print("  r[py] by 16 bands of rows (mean): " + " ".join(f"{r[a:b].mean():+.0f}" for a, b in
                                                              zip(np.linspace(0, S, 17).astype(int)[:-1], np.linspace(0, S, 17).astype(int)[1:])))
    print("  r[py] steps |r[y+1] - r[y]|: p50/90/99/max = "
          f"{np.percentile(np.abs(np.diff(r)), [50, 90, 99, 100]).round(1).tolist()}")
    # what is left: by column, by distance
    rc = np.nanmean(resid, axis=1)
    print(f"  residual: per-column mean sd {np.nanstd(rc):.1f}; per-|distance| mean: " + " ".join(
        f"{np.nanmean(resid[np.abs(y - x) == h]):+.0f}" for h in (1, 2, 5, 10, 27, 54, 100, 200, 400, 700)))
    if out:
        np.save(out, r)
        print(f"saved {out}")
    if cmp_:
        r2 = np.load(cmp_)
        print(f"against {cmp_}: correlation {np.corrcoef(r, r2)[0, 1]:.4f}; sd of the difference {np.std(r - r2):.1f}; "
              f"slope {np.polyfit(r2, r, 1)[0]:.3f}")
    # the row direction: first stage-2 completion of every PE, against the distance from the diagonal (signed)
    for ev, nm in ((S2_DONE, "first s2_done"), (PACK_START, "first pack_start"), (S2_ISSUE, "first s2_issue")):
        D2 = first_events(z, S, ev)
        ok2 = np.isfinite(D2)
        if not ok2.any():
            continue
        dx = (x - y)[ok2].astype(np.float64)                 # px - py: > 0 east of the diagonal
        A = np.c_[np.ones(ok2.sum()), dx, np.abs(dx)]
        c, *_ = np.linalg.lstsq(A, D2[ok2], rcond=None)
        print(f"{nm} (twin - chip): n={int(ok2.sum()):,} mean {np.nanmean(D2):+.1f} sd {np.nanstd(D2):.1f};  fit const "
              f"{c[0]:+.1f}  per column (signed px - py) {c[1]:+.4f}  per |px - py| {c[2]:+.4f}  resid sd {(D2[ok2] - A @ c).std():.1f}")


if __name__ == "__main__":
    main()
