#!/usr/bin/env python3
"""mir_look.py <chip half log> <twin half log> [--col-piece 9] [--n 6] — the receive of one column piece, PE by PE
(frame coordinates of the logs): per column (frame px) the diagonal's bc_issue / bc_done and every receiver's col_issue
/ col_done, twin - chip; where along the column the twin's lateness appears (by distance from the column's diagonal
and side), and the timelines of a few of the latest receivers."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evlog as E                                                   # noqa: E402
import twin as TW                                                   # noqa: E402


def arg(name, default=None, cast=str):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return v
    return default


q = arg("--col-piece", 9, int)
resp = arg("--res")                     # res.npz of mir_run.py: its o + end_up put the events on one clock
cols = arg("--cols", "")                # columns to list on one clock
nshow = arg("--n", 6, int)
Lc, Lt = E.load(sys.argv[1]), E.load(sys.argv[2])
S = Lc.S
n = S * S


def ev_time(L, e, piece):
    """[pe] own-clock time of event e of that piece (nan if none)"""
    out = np.full(n, np.nan)
    m = (L.ids == e) & (L.pcs == piece)
    ent, pe = np.nonzero(m)
    out[pe] = L.t[ent, pe]
    return out


px, py = np.arange(n) // S, np.arange(n) % S
dg = np.arange(S) * S + np.arange(S)
C = {e: ev_time(Lc, e, q) for e in (E.COL_ISSUE, E.COL_DONE, E.BC_ISSUE, E.BC_DONE, E.APPLY_END)}
T = {e: ev_time(Lt, e, q) for e in (E.COL_ISSUE, E.COL_DONE, E.BC_ISSUE, E.BC_DONE, E.APPLY_END)}
d_bc_i = (T[E.BC_ISSUE] - C[E.BC_ISSUE])[dg]
d_bc_d = (T[E.BC_DONE] - C[E.BC_DONE])[dg]
pr = lambda v: f"mean {np.nanmean(v):+7.0f} sd {np.nanstd(v):5.0f} p1/10/50/90/99 {np.nanpercentile(v, [1, 10, 50, 90, 99]).round(0).tolist()}"   # noqa: E731
print(f"column piece {q}: the diagonal's bc_issue twin - chip {pr(d_bc_i)}")
print(f"                 the diagonal's bc_done  twin - chip {pr(d_bc_d)}")
print(f"                 bc_issue -> bc_done chip {np.nanmean((C[E.BC_DONE] - C[E.BC_ISSUE])[dg]):.0f} twin "
      f"{np.nanmean((T[E.BC_DONE] - T[E.BC_ISSUE])[dg]):.0f}")
d_ci = T[E.COL_ISSUE] - C[E.COL_ISSUE]
d_cd = T[E.COL_DONE] - C[E.COL_DONE]
rel = d_cd - d_bc_i[px]                    # a receiver's col_done lateness beyond its column's bc_issue lateness
h = py - px                                # along the column: the receiver's row minus the diagonal's
edges = [1, 2, 14, 28, 55, 109, 190, 271, 380, 540, 755]
print(" col_done twin - chip | the same beyond the column's bc_issue lateness | col_issue twin - chip, by distance along the column")
for side, ss in (("py < px", h < 0), ("py > px", h > 0)):
    row = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = ss & (np.abs(h) >= a) & (np.abs(h) < b) & np.isfinite(d_cd)
        row.append(f"[{a}-{b - 1}] {np.nanmean(d_cd[m]):+5.0f}|{np.nanmean(rel[m]):+5.0f}|{np.nanmean(d_ci[m]):+5.0f}" if m.any() else "")
    print(f"   {side}: " + "  ".join(row))
# the col_done lateness beyond the column: its distribution, and by column
print(f" beyond the column's bc_issue lateness, every receiver: {pr(rel)}")
cm = np.array([np.nanmean(rel[px == x]) for x in range(S)])
cmax = np.array([np.nanmax(rel[px == x]) if np.isfinite(rel[px == x]).any() else np.nan for x in range(S)])
nb = 24
e = np.linspace(0, S, nb + 1).astype(int)
print(" by column (frame px) band: mean of that | the columns' max | the diagonal's bc_issue lateness")
print("   " + " ".join(f"{np.nanmean(cm[e[i]:e[i + 1]]):+5.0f}" for i in range(nb)))
print("   " + " ".join(f"{np.nanmean(cmax[e[i]:e[i + 1]]):+5.0f}" for i in range(nb)))
print("   " + " ".join(f"{np.nanmean(d_bc_i[e[i]:e[i + 1]]):+5.0f}" for i in range(nb)))
# within a column: lateness against the receiver's row (one clock is not needed: per-PE differences)
worst = np.argsort(-np.where(np.isfinite(cmax), cmax, -1e9))[:nshow]
for x in worst:
    m = px == x
    r = rel[m]
    yy = py[m]
    o = np.argsort(yy)
    r, yy = r[o], yy[o]
    step = max(1, S // 30)
    print(f" column {x}: bc_issue lateness {d_bc_i[x]:+.0f}, bc_done {d_bc_d[x]:+.0f}; receivers' col_done lateness beyond it by row (every "
          f"{step}th): " + " ".join(f"{yy[i]}:{r[i]:+.0f}" for i in range(0, S, step) if np.isfinite(r[i])))
    cic = C[E.COL_ISSUE][m][o] - C[E.BC_ISSUE][x * S + x]
    print(f"      the chip's col_issue on the receiver's clock minus the diagonal's bc_issue on its own (not one clock), same rows: "
          + " ".join(f"{yy[i]}:{cic[i]:+.0f}" for i in range(0, S, step) if np.isfinite(cic[i])))
    dci = d_ci[m][o]
    print("      col_issue twin - chip, same rows: " + " ".join(f"{yy[i]}:{dci[i]:+.0f}" for i in range(0, S, step) if np.isfinite(dci[i])))

if resp and cols:
    from mir_prep import tr
    z = np.load(resp)
    off = tr(z["o"].astype(np.float64) + z["end_up"].astype(np.float64), S)
    off -= off.min()
    Lr = {}
    for nm, L in (("chip", Lc), ("twin", Lt)):
        Lr[nm] = {e: ev_time(L, e, q) + off for e in (E.COL_ISSUE, E.COL_DONE, E.BC_ISSUE, E.BC_DONE, E.S2_DONE, E.LOC_END)}
        Lr[nm]["len"] = None
    for x in (int(v) for v in cols.split(",")):
        d0 = x * S + x
        t0 = Lr["chip"][E.BC_ISSUE][d0]
        print(f" column {x} on one clock, cycles after the chip's bc_issue of the diagonal ({t0:.0f}):")
        for nm in ("chip", "twin"):
            A = Lr[nm]
            print(f"   {nm}: diagonal s2_done {A[E.S2_DONE][d0] - t0:+.0f} loc_end {A[E.LOC_END][d0] - t0:+.0f} bc_issue "
                  f"{A[E.BC_ISSUE][d0] - t0:+.0f} bc_done {A[E.BC_DONE][d0] - t0:+.0f}")
            step = max(1, S // 30)
            rows = [y for y in range(0, S, step) if y != x]
            print("        col_issue by row: " + " ".join(f"{y}:{A[E.COL_ISSUE][x * S + y] - t0:+.0f}" for y in rows))
            print("        col_done  by row: " + " ".join(f"{y}:{A[E.COL_DONE][x * S + y] - t0:+.0f}" for y in rows))
            m = px == x
            ci = A[E.COL_ISSUE][m] - t0
            k = int(np.nanargmax(ci))
            print(f"        the column's latest col_issue: {np.nanmax(ci):+.0f} at row {py[m][k]}; its col_done "
                  f"{A[E.COL_DONE][m][k] - t0:+.0f}; col_done of the column min {np.nanmin(A[E.COL_DONE][m] - t0):+.0f} "
                  f"max {np.nanmax(A[E.COL_DONE][m] - t0):+.0f}")
