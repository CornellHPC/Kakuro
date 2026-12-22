#!/usr/bin/env python3
"""mir_ev.py <chip half log> <twin half log> [--split 470] — where a half of the twin runs away from the chip's:
events of the same (PE, id, piece), twin - chip, each on its PE's own clock (both logs in the same frame:
evlog.SimLog; for the DOWN half the transposed one, where a lane = a frame row = a chip PE column class).

  1. the diagonal's s2_done (a lane's reduce is complete) and bc_done by piece, lanes below / above --split
  2. s2_done of members by distance from the diagonal, for a few pieces (first, middle, last)
  3. col_done (a multicast piece received) by piece
"""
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


split = arg("--split", 470, int)
Lc, Lt = E.load(sys.argv[1]), E.load(sys.argv[2])
S = Lc.S
kc, tc = TW.keyed(Lc.ids, Lc.pcs, Lc.t, pe_major=False)
kt, tt = TW.keyed(Lt.ids, Lt.pcs, Lt.t, pe_major=False)
both = np.intersect1d(kc, kt)
tc, tt = tc[np.searchsorted(kc, both)], tt[np.searchsorted(kt, both)]
d = (tt - tc).astype(np.float64)
pe, ev, pc = both >> 20, (both >> 12) & 15, both & 0xFFF
px, py = pe // S, pe % S                       # frame coordinates: py = the lane (row reduce), px = the column
root = px == py
n_p = np.zeros(S * S, dtype=np.int64)
m = ev == E.S2_DONE
np.maximum.at(n_p, pe[m], pc[m] + 1)
print(f"{sys.argv[2]} against {sys.argv[1]}: {len(both):,} events matched")
print(f"1. the diagonal: twin - chip by piece (mean | chip time mean), lanes < {split} | lanes >= {split}")
for e, nm in ((E.S2_DONE, "s2_done"), (E.BC_DONE, "bc_done")):
    mm = root & (ev == e)
    print(f"   {nm}")
    for p in range(int(pc[mm].max()) + 1):
        a, b = mm & (pc == p) & (py < split), mm & (pc == p) & (py >= split)
        if a.any() or b.any():
            f = lambda q: f"{d[q].mean():+7.0f} | {tc[q].mean():8.0f} (n {int(q.sum()):4d})" if q.any() else " " * 30   # noqa: E731
            print(f"      piece {p:3d}:  {f(a)}    {f(b)}")
print("2. s2_done of every PE by distance from the diagonal (bands), twin - chip mean: first piece | middle | last; "
      f"lanes < {split} then lanes >= {split}")
dist = np.abs(px - py)
last = n_p[pe] - 1
edges = [1, 2, 28, 55, 109, 190, 271, 380, 540, 755]
for nm, sel in ((f"lanes < {split}", py < split), (f"lanes >= {split}", py >= split)):
    for side, ss in (("px < py", px < py), ("px > py", px > py)):
        row = []
        for a, b in zip(edges[:-1], edges[1:]):
            q = (ev == E.S2_DONE) & sel & ss & (dist >= a) & (dist < b)
            cells = []
            for which in (pc == 0, pc == last // 2, pc == last):
                qq = q & which
                cells.append(f"{d[qq].mean():+5.0f}" if qq.any() else "    .")
            row.append(f"[{a}-{b - 1}] " + "/".join(cells))
        print(f"   {nm}, {side}: " + "  ".join(row))
print("3. col_done by piece (all PEs off the diagonal), twin - chip mean | sd | chip time mean; columns (px) < "
      f"{split} | >= {split}")
mm = ev == E.COL_DONE
for p in range(int(pc[mm].max()) + 1):
    a, b = mm & (pc == p) & (px < split), mm & (pc == p) & (px >= split)
    f = lambda q: f"{d[q].mean():+7.0f} | {d[q].std():5.0f} | {tc[q].mean():8.0f}" if q.any() else " " * 26   # noqa: E731
    if a.any() or b.any():
        print(f"      piece {p:3d}:  {f(a)}    {f(b)}")
