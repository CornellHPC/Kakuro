#!/usr/bin/env python3
"""explore_steps.py — regressions on the steps saved by intervals.py (apply / pack by which stream ops are in flight).

    python3 explore_steps.py <steps.npz> <twin_tables.npz>
flags: bit 0 column receive in flight, bit 1 stage 1, bit 2 stage 2, bit 3 multicast (at the START of the step).
"""
import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evlog as E                                                   # noqa: E402


def fit(X, y, names, label, robust=True):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    keep = np.ones(len(y), dtype=bool)
    ok = X.std(axis=0) > 0
    ok |= (X == 1).all(axis=0)
    Xu = X[:, ok]
    for _ in range(3 if robust else 1):
        c, *_r = np.linalg.lstsq(Xu[keep], y[keep], rcond=None)
        r = y - Xu @ c
        mad = np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-9
        keep = np.abs(r - np.median(r[keep])) <= 6 * 1.4826 * max(mad, 1.0)
    cf = np.zeros(X.shape[1])
    cf[ok] = c
    q = np.percentile(r, [1, 10, 50, 90, 99])
    print(f"  {label:44s} n={len(y):9,} kept {keep.mean() * 100:5.1f} %  "
          + "  ".join(f"{n_}={v:8.3f}" for n_, v in zip(names, cf))
          + f"   resid p1/10/50/90/99 = {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}/{q[3]:.0f}/{q[4]:.0f}  sd(kept) {r[keep].std():.1f}")
    return cf, r, keep


def main():
    st = np.load(sys.argv[1])
    tabs, par = E.load_tables(sys.argv[2])
    S, G = par["S"], par["G"]
    R = E.roles(S, G)
    a = st["apply"].astype(np.int64)
    # pe, i, q, dur, prev, flags, nz, y, len of the receive in flight, len of the row op in flight
    pe, dur, prev, fl, nz, y, lc, lr = a[:, 0], a[:, 3], a[:, 4], a[:, 5], a[:, 6], a[:, 7], a[:, 8], a[:, 9]
    names = ["per_nz", "per_y", "fixed", "has_nz", "per_colword", "per_rowword"]
    X = np.c_[nz, y, np.ones(len(a)), nz > 0, lc, lr]
    print("APPLY by ops in flight at the start (bit0 col, bit1 s1, bit2 s2, bit3 bc) and role")
    role = np.where(R["root"][pe], 0, np.where(R["leader"][pe], 1, 2))
    rn = ["root", "leader", "member"]
    for r_ in (0, 1, 2):
        for f_ in np.unique(fl[role == r_]):
            m = (role == r_) & (fl == f_)
            if m.sum() < 500:
                continue
            fit(X[m], dur[m], names, f"{rn[r_]} flags {f_:04b}")
    print("\nAPPLY, members, nz >= 8: cycles per nonzero by flags (median of (dur - 113) / nz)")
    for f_ in np.unique(fl):
        m = (role == 2) & (fl == f_) & (nz >= 8)
        if m.sum() < 500:
            continue
        v = (dur[m] - 113.0 - 27.0 * y[m]) / nz[m]
        print(f"    flags {f_:04b}: n={int(m.sum()):9,}  p1/10/50/90/99 = {np.percentile(v, [1, 10, 50, 90, 99]).round(2)}  "
              f"nz median {np.median(nz[m]):.0f}  len col in flight median {np.median(lc[m]):.0f}  row {np.median(lr[m]):.0f}")
    # apply with a row op in flight: does the excess over the no-row-op fit grow with the row op's words?
    m0 = (role == 2) & (fl == 0b0001) & (nz > 0)
    c0, _, _ = fit(np.c_[nz[m0], y[m0], np.ones(m0.sum())], dur[m0], ["per_nz", "per_y", "fixed"], "member, receive only (reference)")
    for f_ in (0b0101, 0b0100):
        m = (role == 2) & (fl == f_) & (nz > 0)
        if m.sum() < 500:
            continue
        ex = dur[m] - (c0[0] * nz[m] + c0[1] * y[m] + c0[2])
        print(f"  member flags {f_:04b}: excess over the reference by apply size (nz) and the row op's words:")
        for lo, hi in ((1, 8), (8, 32), (32, 64), (64, 128), (128, 256), (256, 2000)):
            mm = (nz[m] >= lo) & (nz[m] < hi)
            if mm.sum() < 200:
                continue
            print(f"      nz {lo:4d}-{hi - 1:4d}: n={int(mm.sum()):8,} base {np.median(dur[m][mm] - ex[mm]):7.0f}  excess p10/50/90 = "
                  f"{np.percentile(ex[mm], [10, 50, 90]).round(0)}  row words median {np.median(lr[m][mm]):.0f}  "
                  f"excess / base median {np.median(ex[mm] / (dur[m][mm] - ex[mm])):.3f}")
    p = st["pack"].astype(np.int64)
    # pe, i, q, dur, prev, flags, red, x, len_row, len of the receive in flight
    pe, dur, fl, red, x, ln, lc = p[:, 0], p[:, 3], p[:, 5], p[:, 6], p[:, 7], p[:, 8], p[:, 9]
    role = np.where(R["root"][pe], 0, np.where(R["leader"][pe], 1, 2))
    pz = R["pack_zero"][pe]
    names = ["per_slot", "per_x", "per_len", "fixed", "has_slots", "per_colword"]
    X = np.c_[red, x, ln, np.ones(len(p)), red > 0, lc]
    print("\nPACK by role / zeroing / ops in flight")
    for r_ in (0, 1, 2):
        for z_ in (False, True):
            for f_ in np.unique(fl[(role == r_) & (pz == z_)]):
                m = (role == r_) & (pz == z_) & (fl == f_)
                if m.sum() < 500:
                    continue
                fit(X[m], dur[m], names, f"{rn[r_]} zero={int(z_)} flags {f_:04b}")
    g = st["gap"].astype(np.int64)
    print("\nGAP task_end -> task start, by the task that starts: share queued (<= 60), median of the others")
    for k in E.TASK_START:
        m = (g[:, 6] == k) & (g[:, 4] == E.TASK_END)
        if m.sum():
            d = g[m, 3]
            print(f"    {E.NAMES[k]:10s} n={int(m.sum()):10,} queued {np.mean(d <= 60) * 100:5.1f} %  queued median {np.median(d[d <= 60]) if (d <= 60).any() else -1:.0f}"
                  f"  others p10/50/90 = {np.percentile(d[d > 60], [10, 50, 90]).round(0)}")


if __name__ == "__main__":
    main()
