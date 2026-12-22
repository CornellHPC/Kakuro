#!/usr/bin/env python3
"""mir_lane.py <chip half log> <twin half log> <res.npz> --lane y [--piece 9] [--step 20] — one lane's reduce of one
row piece on one clock (frame coordinates: the lane is the frame row y, PEs (x, y)): per PE the s2_issue and s2_done
(and s1 on leaders), chip | twin, cycles after the chip's first s2_issue of the lane; and what else the PE logs
between its s2_issue and its s2_done (the ops and tasks that share its CE with the pass)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evlog as E                                                   # noqa: E402
from mir_prep import tr                                             # noqa: E402


def arg(name, default=None, cast=str):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return v
    return default


y = arg("--lane", 408, int)
p = arg("--piece", 9, int)
step = arg("--step", 20, int)
Lc, Lt = E.load(sys.argv[1]), E.load(sys.argv[2])
z = np.load(sys.argv[3])
S = Lc.S
off = tr(z["o"].astype(np.float64) + z["end_up"].astype(np.float64), S)
off -= off.min()
names = E.NAMES
pes = np.arange(S) * S + y
D = {}
for nm, L in (("chip", Lc), ("twin", Lt)):
    ids, pcs, t = L.ids[:, pes], L.pcs[:, pes], L.t[:, pes] + off[pes][None, :]
    D[nm] = (ids, pcs, t)


def one(nm, e, piece):
    ids, pcs, t = D[nm]
    return np.where((ids == e) & (pcs == piece), t, -1e18).max(axis=0)


t0 = np.sort(one("chip", E.S2_ISSUE, p)[one("chip", E.S2_ISSUE, p) > 0])[0]
print(f"lane {y} piece {p}: cycles after the chip's first s2_issue of the lane ({t0:.0f} on one clock)")
for nm in ("chip", "twin"):
    si, sd = one(nm, E.S2_ISSUE, p) - t0, one(nm, E.S2_DONE, p) - t0
    ok = si > -1e17
    k = int(np.argmax(np.where(ok, si, -1e18)))
    print(f"  {nm}: s2_issue first {si[ok].min():+.0f} median {np.median(si[ok]):+.0f} latest {si[k]:+.0f} at px {k} (distance "
          f"{abs(k - y)}); the diagonal's s2_done {sd[y]:+.0f}; s2_done min {sd[ok].min():+.0f}")
print(f"  px: s2_issue chip|twin, s2_done chip|twin; other events between them (chip ; twin)")
xs = sorted(set(list(range(0, S, step)) + [y - 28, y - 27, y - 2, y - 1, y, y + 1, y + 2, y + 27, y + 28]))
for x in xs:
    if x < 0 or x >= S:
        continue
    line = f"  {x:3d}:"
    oth = []
    for nm in ("chip", "twin"):
        ids, pcs, t = D[nm]
        si, sd = one(nm, E.S2_ISSUE, p)[x], one(nm, E.S2_DONE, p)[x]
        line += f" {nm} issue {si - t0:+6.0f} done {sd - t0:+6.0f} ({sd - si:5.0f})"
        k = (ids[:, x] >= 0) & (t[:, x] > si) & (t[:, x] < sd) & (ids[:, x] != E.TASK_END)
        oth.append(" ".join(f"{names[a]}:{b}@{c - t0:+.0f}" for a, b, c in zip(ids[k, x], pcs[k, x], t[k, x])))
    print(line + "   " + " ; ".join(oth))
