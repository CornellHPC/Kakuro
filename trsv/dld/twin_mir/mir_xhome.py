#!/usr/bin/env python3
"""mir_xhome.py <chip half log> <twin half log> <tables.npz> [--pieces 8,9,10] [--split 530] [--abs res.npz chip_halves.npz]
— every event id of the given pieces, twin - chip mean (and the chip's own mean time), for the PEs of lanes below /
at or above --split (frame coordinates; in the DOWN half a lane is a chip PE column, so lanes < 530 are the PEs with an
input / output home) and, within each, by side of the diagonal (x < y: the reduce runs towards larger x) and distance
band. Also the durations col_done -> apply_end, pack_start -> pack_end, pack_end -> s2_issue of those pieces.
--abs: + the PE's own UP end, twin - chip (DOWN half logs of a full run)."""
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


pieces = [int(v) for v in arg("--pieces", "8,9,10").split(",")]
split = arg("--split", 530, int)
ab = None
if "--abs" in sys.argv:
    i = sys.argv.index("--abs")
    ab = (sys.argv[i + 1], sys.argv[i + 2])
    del sys.argv[i:i + 3]
Lc, Lt = E.load(sys.argv[1]), E.load(sys.argv[2])
S = Lc.S
kc, tc = TW.keyed(Lc.ids, Lc.pcs, Lc.t, pe_major=False)
kt, tt = TW.keyed(Lt.ids, Lt.pcs, Lt.t, pe_major=False)
both = np.intersect1d(kc, kt)
tc, tt = tc[np.searchsorted(kc, both)].astype(np.float64), tt[np.searchsorted(kt, both)].astype(np.float64)
pe, ev, pc = both >> 20, (both >> 12) & 15, both & 0xFFF
if ab:
    z, ch = np.load(ab[0]), np.load(ab[1])
    du = z["end_up"].astype(np.float64) - (ch["t_dn"] - ch["delta0"]).astype(np.float64)
    tt = tt + du.reshape(S, S).T.ravel()[pe]
d = tt - tc
px, py = pe // S, pe % S
dist = np.abs(px - py)
names = E.NAMES
edges = [1, 28, 109, 271, 500, 755]
groups = [(f"lanes < {split}", py < split), (f"lanes >= {split}", py >= split)]
sides = [("x < y", px < py), ("x > y", px > py)]
for p in pieces:
    print(f"piece {p}: twin - chip mean | chip mean time; columns: distance bands "
          + " ".join(f"[{a},{b})" for a, b in zip(edges[:-1], edges[1:])))
    for e in sorted(set(ev[pc == p].tolist())):
        if names[e] in ("task_end",):
            continue
        for gn, g in groups:
            for sn, s_ in sides:
                cells = []
                for a, b in zip(edges[:-1], edges[1:]):
                    q = (ev == e) & (pc == p) & g & s_ & (dist >= a) & (dist < b)
                    cells.append(f"{d[q].mean():+6.0f}|{tc[q].mean():6.0f}" if q.any() else " " * 13)
                print(f"   {names[e]:>14s} {gn:>12s} {sn}: " + "  ".join(cells))
