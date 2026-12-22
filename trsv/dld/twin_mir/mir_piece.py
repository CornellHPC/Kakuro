#!/usr/bin/env python3
"""mir_piece.py <chip half log> <twin half log> [--piece -1] [--tables dn_tables.npz] — one piece of a half, event by
event: twin - chip of every event id of that piece (-1: each PE's last row piece / the column piece before it), by
distance from the diagonal and side; and the chip's and the twin's durations pack_start -> pack_end, pack_end ->
s2_issue, s2_issue -> s2_done, col_done -> apply_end for that piece. Frame coordinates of the logs (evlog.SimLog)."""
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


piece = arg("--piece", -1, int)
resp = arg("--res")                     # res.npz of mir_run.py: its o + end_up put the lane's gate on one clock
Lc, Lt = E.load(sys.argv[1]), E.load(sys.argv[2])
S = Lc.S
n = S * S
kc, tc = TW.keyed(Lc.ids, Lc.pcs, Lc.t, pe_major=False)
kt, tt = TW.keyed(Lt.ids, Lt.pcs, Lt.t, pe_major=False)
both = np.intersect1d(kc, kt)
tc, tt = tc[np.searchsorted(kc, both)].astype(np.float64), tt[np.searchsorted(kt, both)].astype(np.float64)
pe, ev, pc = both >> 20, (both >> 12) & 15, both & 0xFFF
NEV = 14


def table(t):
    """[ev][pe] time of the chosen piece (nan if none)"""
    out = np.full((NEV, n), np.nan)
    nrow = np.zeros(n, dtype=np.int64)
    m = ev == E.S2_DONE
    np.maximum.at(nrow, pe[m], pc[m] + 1)
    ncol = np.zeros(n, dtype=np.int64)
    m = ev == E.COL_DONE
    np.maximum.at(ncol, pe[m], pc[m] + 1)
    for e in range(NEV):
        m = ev == e
        colev = e in (E.COL_ISSUE, E.COL_DONE, E.APPLY_END)
        if piece >= 0:
            want = np.full(n, piece - 1 if colev else piece)
        else:
            want = (nrow + piece - 1) if colev else (nrow + piece)      # the column piece applied before the row piece
        mm = m & (pc == want[pe])
        out[e, pe[mm]] = t[mm]
    return out


C, T = table(tc), table(tt)
px, py = np.arange(n) // S, np.arange(n) % S
dist = np.abs(px - py)
edges = [0, 1, 2, 14, 28, 55, 109, 190, 271, 380, 540, 755]
print(f"piece {piece}: twin - chip (mean) of each event by distance from the diagonal; then durations chip / twin")
names = E.NAMES
for side, ss in (("px < py", px < py), ("px > py", px > py), ("diag", px == py)):
    print(f" {side}")
    for e in (E.COL_ISSUE, E.COL_DONE, E.APPLY_END, E.PACK_START, E.PACK_END, E.S1_ISSUE, E.S1_DONE, E.S2_ISSUE, E.S2_DONE,
              E.BC_ISSUE, E.BC_DONE):
        row = []
        for a, b in zip(edges[:-1], edges[1:]):
            q = ss & (dist >= a) & (dist < b) & np.isfinite(C[e]) & np.isfinite(T[e])
            row.append(f"{(T[e][q] - C[e][q]).mean():+6.0f}" if q.any() else "     .")
        if any(r.strip() != "." for r in row):
            print(f"   {names[e]:>10s} " + " ".join(row))
    for nm, e0, e1 in (("col_done->apply_end", E.COL_DONE, E.APPLY_END), ("apply_end->pack_start", E.APPLY_END, E.PACK_START),
                       ("pack_start->pack_end", E.PACK_START, E.PACK_END),
                       ("pack_end->s2_issue", E.PACK_END, E.S2_ISSUE), ("s2_issue->s2_done", E.S2_ISSUE, E.S2_DONE),
                       ("s2_done->bc_done", E.S2_DONE, E.BC_DONE)):
        row = []
        for a, b in zip(edges[:-1], edges[1:]):
            q = ss & (dist >= a) & (dist < b) & np.isfinite(C[e0]) & np.isfinite(C[e1]) & np.isfinite(T[e0]) & np.isfinite(T[e1])
            row.append(f"{(C[e1][q] - C[e0][q]).mean():6.0f}/{(T[e1][q] - T[e0][q]).mean():6.0f}" if q.any() else "            .")
        if any(r.strip() != "." for r in row):
            print(f"   {nm:>22s} " + " ".join(row))
print(" distance bands: " + " ".join(f"[{a}-{b - 1}]" for a, b in zip(edges[:-1], edges[1:])))
# the lane's gate: the latest s2_issue of the lane (frame row py) and the diagonal's s2_done after it
off = np.zeros(n)
if resp:
    from mir_prep import tr
    z = np.load(resp)
    off = tr(z["o"].astype(np.float64) + z["end_up"].astype(np.float64), S)
    off -= off.min()
    print(f" one clock: every PE's DOWN start from {resp}: spread p1/50/99 {np.percentile(off, [1, 50, 99]).round(0).tolist()}")
for nm, A in (("chip", C), ("twin", T)):
    A = A + off[None, :]
    iss = np.where(np.isfinite(A[E.S2_ISSUE]), A[E.S2_ISSUE], -1e18).reshape(S, S)        # [px][py]
    last_iss = iss.max(axis=0)
    who = iss.argmax(axis=0)
    dg = A[E.S2_DONE].reshape(S, S)[np.arange(S), np.arange(S)]
    ok = np.isfinite(dg) & (last_iss > -1e17)
    print(f" {nm}: lanes {int(ok.sum())}: latest s2_issue of the lane mean {last_iss[ok].mean():.0f}; the diagonal's s2_done - that "
          f"mean {np.mean(dg[ok] - last_iss[ok]):.0f} p10/50/90 {np.percentile(dg[ok] - last_iss[ok], [10, 50, 90]).round(0).tolist()}; "
          f"distance of the latest issuer from the diagonal p10/50/90 "
          f"{np.percentile(np.abs(who[ok] - np.arange(S)[ok]), [10, 50, 90]).round(0).tolist()}")

# ---- the lane's gate, PE by PE: is the twin's latest issuer late because of its own segments or of what it waited for
Cg, Tg = C + off[None, :], T + off[None, :]
issc = np.where(np.isfinite(Cg[E.S2_ISSUE]), Cg[E.S2_ISSUE], -1e18).reshape(S, S)
isst = np.where(np.isfinite(Tg[E.S2_ISSUE]), Tg[E.S2_ISSUE], -1e18).reshape(S, S)
wc, wt = issc.argmax(axis=0), isst.argmax(axis=0)                  # px of the latest issuer of lane py
lanes = np.arange(S)
gc, gt = wc * S + lanes, wt * S + lanes
print(f" the lane's latest issuer: the same PE in the twin and on the chip in {int((wc == wt).sum())} of {S} lanes")
pr = lambda v: f"mean {np.nanmean(v):+7.0f} sd {np.nanstd(v):5.0f} p10/50/90 {np.nanpercentile(v, [10, 50, 90]).round(0).tolist()}"   # noqa: E731
for nm, g in (("the chip's latest issuer", gc), ("the twin's latest issuer", gt)):
    print(f"  {nm}: twin - chip of its")
    for e in (E.COL_ISSUE, E.COL_DONE, E.PACK_START, E.PACK_END, E.S2_ISSUE):
        print(f"     {names[e]:>10s} {pr(T[e][g] - C[e][g])}")
    for lab, e0, e1 in (("col_issue->col_done", E.COL_ISSUE, E.COL_DONE), ("col_done->pack_start", E.COL_DONE, E.PACK_START),
                        ("pack_start->pack_end", E.PACK_START, E.PACK_END)):
        print(f"     {lab:>22s} chip {np.nanmean(C[e1][g] - C[e0][g]):7.0f} twin {np.nanmean(T[e1][g] - T[e0][g]):7.0f}  "
              f"twin - chip {pr((T[e1][g] - T[e0][g]) - (C[e1][g] - C[e0][g]))}")
print("  every PE: twin - chip of the durations")
for lab, e0, e1 in (("col_issue->col_done", E.COL_ISSUE, E.COL_DONE), ("col_done->pack_start", E.COL_DONE, E.PACK_START),
                    ("pack_start->pack_end", E.PACK_START, E.PACK_END)):
    print(f"     {lab:>22s} {pr((T[e1] - T[e0]) - (C[e1] - C[e0]))}")
# by rank of the chip's issue time within the lane (latest first)
rk = np.argsort(np.argsort(-issc, axis=0), axis=0).reshape(-1)     # [px][py] -> rank within lane py
d_iss = (T[E.S2_ISSUE] - C[E.S2_ISSUE])
d_col = (T[E.COL_DONE] - C[E.COL_DONE])
lead = (Cg[E.S2_ISSUE].reshape(S, S).max(axis=0)[np.arange(n) % S] - Cg[E.S2_ISSUE])
print("  twin - chip of s2_issue / col_done (before it) by the PE's rank in its lane by the chip's issue time (0 = latest):")
for a, b in ((0, 1), (1, 3), (3, 10), (10, 40), (40, 150), (150, 400), (400, 755)):
    q = (rk >= a) & (rk < b) & np.isfinite(d_iss)
    print(f"     rank {a:3d}-{b - 1:3d}: s2_issue {np.nanmean(d_iss[q]):+6.0f}  col_done {np.nanmean(d_col[q]):+6.0f}  n {int(q.sum()):7d}  "
          f"chip: behind the lane's latest by {np.nanmean(lead[q]):6.0f}, pack {np.nanmean((C[E.PACK_END] - C[E.PACK_START])[q]):6.0f}, "
          f"col wait {np.nanmean((C[E.COL_DONE] - C[E.COL_ISSUE])[q]):6.0f}")
