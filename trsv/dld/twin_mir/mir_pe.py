#!/usr/bin/env python3
"""mir_pe.py <chip half log> <twin half log> <tables.npz> --pe px,py [--from-ev bc_issue:9] [--span 6000] — one PE's
events of a half, the chip's beside the twin's (frame coordinates; times after the PE's own event --from-ev on the
chip), with the piece lengths and counts of its tables."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evlog as E                                                   # noqa: E402


def arg(name, default=None, cast=str):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return v
    return default


pes = arg("--pe")
fe = arg("--from-ev", "bc_issue:9")
span = arg("--span", 6000, int)
before = arg("--before", 400, int)
Lc, Lt = E.load(sys.argv[1]), E.load(sys.argv[2])
tabs, par = E.load_tables(sys.argv[3])
S = Lc.S
names = E.NAMES
en, ep = fe.split(":")
e0, p0 = names.index(en), int(ep)
for spec in pes.split(";"):
    x, y = (int(v) for v in spec.split(","))
    pe = x * S + y
    m = (Lc.ids[:, pe] == e0) & (Lc.pcs[:, pe] == p0)
    if not m.any():
        print(f"PE ({x},{y}): no {fe} on the chip")
        continue
    t0 = int(Lc.t[m, pe][0])
    print(f"PE ({x},{y}) [frame]: {fe} on the chip at {t0} (own clock). len_row {tabs['len_row'][pe].tolist()} len_col "
          f"{tabs['len_col'][pe].tolist()} need {tabs['need'][pe].tolist()}")
    print(f"     nz {tabs['nz_cnt'][pe].tolist()} red {tabs['red_cnt'][pe].tolist()} x {tabs['x_cnt'][pe].tolist()} y "
          f"{tabs['y_cnt'][pe].tolist()} loc {tabs['loc_cnt'][pe].tolist()}")
    rows = {}
    for nm, L in (("chip", Lc), ("twin", Lt)):
        ids, pcs, t = L.ids[:, pe], L.pcs[:, pe], L.t[:, pe]
        k = (ids >= 0) & (t >= t0 - before) & (t <= t0 + span)
        rows[nm] = [(int(a), int(b), int(c) - t0) for a, b, c in zip(ids[k], pcs[k], t[k])]
    nmax = max(len(rows["chip"]), len(rows["twin"]))
    print(f"     {'chip':>34s}   |   {'twin':>34s}")
    for i in range(nmax):
        c = rows["chip"][i] if i < len(rows["chip"]) else None
        t = rows["twin"][i] if i < len(rows["twin"]) else None
        f = lambda r: f"{names[r[0]]:>14s} {r[1]:3d} {r[2]:+8d}" if r else " " * 27   # noqa: E731
        dd = f"{t[2] - c[2]:+6d}" if (c and t and c[:2] == t[:2]) else "     ?"
        print(f"     {f(c):>34s}   |   {f(t):>34s}   {dd}")
