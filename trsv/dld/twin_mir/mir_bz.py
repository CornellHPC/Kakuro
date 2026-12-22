#!/usr/bin/env python3
"""mir_bz.py <dir of mir_prep.py> — which PEs clear their two row buffers at the halves' boundaries, by role.

The kernel (down_begin / up_restore) clears buf0 / buf1 when the role it enters does not zero at its packs and the
role it leaves did. Per class (UP role zeroes at its packs, DOWN role zeroes at its packs: set_pack_zero of
select_role / select_role_down): the chip's ev(14, 1) -> ev(13) and ev(14, 2) -> ev(14, 15), cycles. A build of a
kernel with another rule shows here (the twin's logic takes the rule from Tab.mode / the build's parameters).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evlog as E                                                   # noqa: E402
from mir_prep import tr                                             # noqa: E402

d = sys.argv[1]
ch = np.load(os.path.join(d, "chip_halves.npz"))
S, G = int(ch["S"]), int(ch["G"])
R = E.roles(S, G)
up_pz = R["pack_zero"]
dn_pz = tr(R["pack_zero"], S)                     # select_role_down = select_role with px and py swapped
L = E.load(os.path.join(d, "dn_log.npz"))
first = tr(L.t[0], S).astype(np.float64)          # ev(14, 1) -> the ev(13) of its task (chip index)
rest = (ch["t_e15"] - ch["t_rs"]).astype(np.float64)
root = R["root"]
print(f"{d}: per class: PEs | ev(14,1) -> ev(13) p5/50/95 | ev(14,2) -> ev(14,15) p5/50/95")
for nm, m in (("diagonal", root),
              ("UP zeroes, DOWN zeroes", ~root & up_pz & dn_pz), ("UP zeroes, DOWN does not", ~root & up_pz & ~dn_pz),
              ("UP does not, DOWN zeroes", ~root & ~up_pz & dn_pz), ("neither zeroes", ~root & ~up_pz & ~dn_pz)):
    if m.any():
        print(f"   {nm:26s} {int(m.sum()):8,}   {np.percentile(first[m], [5, 50, 95]).round(0).tolist()}   "
              f"{np.percentile(rest[m], [5, 50, 95]).round(0).tolist()}")
