#!/usr/bin/env python3
"""mir_band.py <chip half log> <twin half log> <tables.npz> [--edges 0,440,470,500,530,600,755]
               [--abs <res.npz of the run> <chip_halves.npz>] — the diagonal's events
of a half by piece and by band of lanes (frame coordinates), twin - chip mean, with the piece's length (words of the
lane's reduce: len_row of the diagonal PE; of its multicast: len_col). Shows in which pieces, and for which classes, a
half of the twin leaves the chip's (mir_ev.py has one split; this one has bands).
--abs (DOWN half logs): the events on the PE's whole clock, i.e. + the twin's UP end - the chip's UP end of the PE (a
half's log counts from the PE's own UP end; the DOWN events of a PE mostly do not depend on its own start)."""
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


edges = [int(v) for v in arg("--edges", "0,440,470,500,530,600,755").split(",")]
ab = None
if "--abs" in sys.argv:
    i = sys.argv.index("--abs")
    ab = (sys.argv[i + 1], sys.argv[i + 2])
    del sys.argv[i:i + 3]
Lc, Lt = E.load(sys.argv[1]), E.load(sys.argv[2])
T = np.load(sys.argv[3])
S = Lc.S
kc, tc = TW.keyed(Lc.ids, Lc.pcs, Lc.t, pe_major=False)
kt, tt = TW.keyed(Lt.ids, Lt.pcs, Lt.t, pe_major=False)
both = np.intersect1d(kc, kt)
tc, tt = tc[np.searchsorted(kc, both)], tt[np.searchsorted(kt, both)]
d = (tt - tc).astype(np.float64)
pe, ev, pc = both >> 20, (both >> 12) & 15, both & 0xFFF
if ab:
    z, ch = np.load(ab[0]), np.load(ab[1])
    du = z["end_up"].astype(np.float64) - (ch["t_dn"] - ch["delta0"]).astype(np.float64)      # chip index px * S + py
    d = d + du.reshape(S, S).T.ravel()[pe]                                                    # frame index
    print(f"--abs: + the PE's UP end, twin - chip (mean {du.mean():+.0f}, sd {du.std():.0f})")
px, py = pe // S, pe % S
root = px == py
dg = np.arange(S) * S + np.arange(S)
lr, lc = T["len_row"][dg].astype(np.int64), T["len_col"][dg].astype(np.int64)      # [lane, piece]
bands = list(zip(edges[:-1], edges[1:]))
print(f"{sys.argv[2]} against {sys.argv[1]}; bands of lanes: " + "  ".join(f"[{a},{b})" for a, b in bands))
for e, nm, ln in ((E.S2_DONE, "s2_done (the lane's reduce is at the diagonal)", lr),
                  (E.BC_DONE, "bc_done (multicast of the piece sent)", lc)):
    mm = root & (ev == e)
    if not mm.any():
        continue
    print(f"  {nm}: twin - chip mean / piece words mean, per band")
    for p in range(int(pc[mm].max()) + 1):
        cells = []
        for a, b in bands:
            q = mm & (pc == p) & (py >= a) & (py < b)
            w = f"{ln[a:b, p].mean():5.0f}" if ln is not None and p < ln.shape[1] else "    ."
            cells.append(f"{d[q].mean():+6.0f} /{w}" if q.any() else " " * 13)
        print(f"     piece {p:3d}: " + "   ".join(cells))
