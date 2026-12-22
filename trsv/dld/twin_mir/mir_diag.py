#!/usr/bin/env python3
"""mir_diag.py <dir of mir_prep.py> <res.npz of mir_run.py --out> — where the twin's halves differ from the chip's:
per-PE UP end and DOWN duration (twin - chip) by PE row (py) and PE column (px) bands, and the chip's own values."""
import os
import sys

import numpy as np

d, r = sys.argv[1], sys.argv[2]
nb = int(sys.argv[3]) if len(sys.argv) > 3 else 24
ch = np.load(os.path.join(d, "chip_halves.npz"))
z = np.load(r)
S = int(ch["S"])
cu = (ch["t_dn"] - ch["delta0"]).astype(np.float64).reshape(S, S)
cd = (ch["end"] - ch["t_dn"]).astype(np.float64).reshape(S, S)
tu, td = z["end_up"].astype(np.float64).reshape(S, S), z["end_dn"].astype(np.float64).reshape(S, S)
e = np.linspace(0, S, nb + 1).astype(int)
fmt = lambda v: " ".join(f"{x:+6.0f}" for x in v)        # noqa: E731
print("bands of " + " ".join(f"{e[i]:6d}" for i in range(nb)))
for nm, c, t in (("UP end", cu, tu), ("DOWN", cd, td)):
    print(f"{nm}: chip mean by py band:   " + " ".join(f"{c[:, e[i]:e[i + 1]].mean():6.0f}" for i in range(nb)))
    print(f"{nm}: twin - chip by py band: " + fmt([(t - c)[:, e[i]:e[i + 1]].mean() for i in range(nb)]))
    print(f"{nm}: chip mean by px band:   " + " ".join(f"{c[e[i]:e[i + 1], :].mean():6.0f}" for i in range(nb)))
    print(f"{nm}: twin - chip by px band: " + fmt([(t - c)[e[i]:e[i + 1], :].mean() for i in range(nb)]))
    dg = np.arange(S)
    print(f"{nm}: the diagonal, twin - chip:  " + fmt([(t - c)[dg[e[i]:e[i + 1]], dg[e[i]:e[i + 1]]].mean() for i in range(nb)]))
ct = (ch["end"]).astype(np.float64).reshape(S, S)
tt = z["total"].astype(np.float64).reshape(S, S)
b = int(np.argmax(ct))
bt = int(np.nanargmax(tt))
print(f"total: chip max {ct.max():,.0f} at ({b // S},{b % S}) (twin there {tt.reshape(-1)[b]:,.0f}); twin max {np.nanmax(tt):,.0f} at "
      f"({bt // S},{bt % S}) (chip there {ct.reshape(-1)[bt]:,.0f}); chip p50/90/99/99.9 "
      f"{np.percentile(ct, [50, 90, 99, 99.9]).round(0).tolist()} twin {np.nanpercentile(tt, [50, 90, 99, 99.9]).round(0).tolist()}")
print("total: chip mean by py band:   " + " ".join(f"{ct[:, e[i]:e[i + 1]].mean():6.0f}" for i in range(nb)))
print("total: chip max by py band:    " + " ".join(f"{ct[:, e[i]:e[i + 1]].max():6.0f}" for i in range(nb)))
print("total: twin max by py band:    " + " ".join(f"{np.nanmax(tt[:, e[i]:e[i + 1]]):6.0f}" for i in range(nb)))
print("total: chip max by px band:    " + " ".join(f"{ct[e[i]:e[i + 1], :].max():6.0f}" for i in range(nb)))
print("total: twin max by px band:    " + " ".join(f"{np.nanmax(tt[e[i]:e[i + 1], :]):6.0f}" for i in range(nb)))
