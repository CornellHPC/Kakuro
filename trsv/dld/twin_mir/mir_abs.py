#!/usr/bin/env python3
"""mir_abs.py <dir> <res.npz> — the twin's T_op per PE against the chip's on the PE's own clock (UP end + DOWN, what the
launch total is the maximum of): 8 x 8 block maps of twin - chip (T_op, UP end), where the maximum sits on the chip and
on the twin, and the error over the PEs that set it. The DOWN duration alone is measured from each PE's own UP end, so
its error holds the UP end's error with the other sign wherever the DOWN end does not depend on the PE's own start:
this view does not."""
import sys

import numpy as np

W, R = sys.argv[1], sys.argv[2]
ch = np.load(f"{W}/chip_halves.npz")
z = np.load(R)
S = int(round(np.sqrt(len(ch["end"]))))
sq = lambda a: np.asarray(a, dtype=np.float64).reshape(S, S)          # noqa: E731  chip index px * S + py
cu, ct = sq(ch["t_dn"] - ch["delta0"]), sq(ch["end"])
tu, td, tt = sq(z["end_up"]), sq(z["end_dn"]), sq(z["total"])
e = tt - ct
b, bt = np.unravel_index(np.argmax(ct), ct.shape), np.unravel_index(np.argmax(tt), tt.shape)
print(f"chip max {ct.max():,.0f} at {b}: twin there {tt[b]:,.0f} ({tt[b] - ct[b]:+.0f}); twin max {tt.max():,.0f} at {bt}: chip "
      f"there {ct[bt]:,.0f} ({tt[bt] - ct[bt]:+.0f})")
print(f"T_op per PE, twin - chip: mean {e.mean():+.0f} sd {e.std():.0f} p1/50/99 {np.percentile(e, [1, 50, 99]).round(0).tolist()}")
ed = np.linspace(0, S, 9).astype(int)
for nm, m in (("T_op per PE, twin - chip", e), ("UP end, twin - chip", tu - cu), ("chip T_op per PE - the chip's maximum", ct - ct.max()),
              ("twin T_op per PE - the twin's maximum", tt - tt.max())):
    print(f"   {nm}: mean over 8 x 8 blocks (rows px low -> high; columns py low -> high)")
    for i in range(8):
        print("     " + " ".join(f"{m[ed[i]:ed[i + 1], ed[j]:ed[j + 1]].mean():+7.0f}" for j in range(8)))
for nm, a in (("chip", ct), ("twin", tt)):
    for n in (100, 2000, 20000):
        top = np.argsort(a.ravel())[::-1][:n]
        print(f"the {nm}'s top {n} PEs: px p1/50/99 {np.percentile(top // S, [1, 50, 99]).round(0).tolist()} py "
              f"{np.percentile(top % S, [1, 50, 99]).round(0).tolist()}; twin - chip there mean {e.ravel()[top].mean():+.0f} sd "
              f"{e.ravel()[top].std():.0f}")
for q in (99, 99.9, 99.99, 100):
    print(f"   percentile {q}: chip {np.percentile(ct, q):,.0f} twin {np.percentile(tt, q):,.0f} ({100 * (np.percentile(tt, q) / np.percentile(ct, q) - 1):+.2f} %)")
