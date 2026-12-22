#!/usr/bin/env python3
"""mir_colbusy.py <chip half log> <twin half log> <res.npz> --col x [--col-piece 9] — what the receivers of one
column do while the column's multicast piece flows (one clock; frame coordinates): for every receiver that logs an
event between the diagonal's bc_issue and the column's last col_done, the events (chip | twin)."""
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


x = arg("--col", 407, int)
q = arg("--col-piece", 9, int)
maxpe = arg("--max", 40, int)
Lc, Lt = E.load(sys.argv[1]), E.load(sys.argv[2])
z = np.load(sys.argv[3])
S = Lc.S
off = tr(z["o"].astype(np.float64) + z["end_up"].astype(np.float64), S)
off -= off.min()
names = E.NAMES
d0 = x * S + x
pes = x * S + np.arange(S)
out = {}
for nm, L in (("chip", Lc), ("twin", Lt)):
    ids, pcs, t = L.ids[:, pes], L.pcs[:, pes], L.t[:, pes] + off[pes][None, :]
    m = (ids[:, x] == E.BC_ISSUE) & (pcs[:, x] == q)
    t0 = float(t[m, x][0])
    cd = np.where((ids == E.COL_DONE) & (pcs == q), t, -1e18).max(axis=0)
    t1 = cd.max()
    out[nm] = (ids, pcs, t, t0, t1, cd)
    print(f"{nm}: column {x} piece {q}: bc_issue at {t0:.0f} (one clock), col_done of the receivers {np.sort(cd[cd > 0])[0] - t0:+.0f} .. "
          f"{t1 - t0:+.0f}")
t0c = out["chip"][3]
shown = 0
for y in range(S):
    if y == x:
        continue
    lines = {}
    busy = False
    for nm in ("chip", "twin"):
        ids, pcs, t, t0, t1, cd = out[nm]
        k = (ids[:, y] >= 0) & (t[:, y] >= t0 - 100) & (t[:, y] <= cd[y] + 1)
        ev = [(int(a), int(b), float(c) - t0c) for a, b, c in zip(ids[k, y], pcs[k, y], t[k, y])]
        # busy: any event other than this piece's col_done and task_end in the window
        if any(not ((a == E.COL_DONE and b == q) or a == E.TASK_END) for a, b, c in ev):
            busy = True
        lines[nm] = " ".join(f"{names[a]}:{b}@{c:+.0f}" for a, b, c in ev)
    if busy and shown < maxpe:
        shown += 1
        print(f" row {y:3d}  chip: {lines['chip']}")
        print(f"          twin: {lines['twin']}")
nb = 0
for y in range(S):
    if y == x:
        continue
    ids, pcs, t, t0, t1, cd = out["chip"]
    k = (ids[:, y] >= 0) & (t[:, y] >= t0 - 100) & (t[:, y] <= cd[y] + 1)
    nb += int(any(not ((a == E.COL_DONE and b == q) or a == E.TASK_END) for a, b in zip(ids[k, y], pcs[k, y])))
print(f"receivers with other events in the window (chip): {nb} of {S - 1}")
