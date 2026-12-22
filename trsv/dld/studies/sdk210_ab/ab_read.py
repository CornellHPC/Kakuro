#!/usr/bin/env python3
"""ab_read.py [hw dir] — the placer constant-set A/B on the CS-3: per genome, the median over the 12 timed solves of
the max-over-PEs solve cycles for the sdk14 placement (old) and the sdk210 placement (new), and the decision rule
written before the runs:
  |new / old - 1| < 1 %          -> equal: keep the sdk210 default
  new slower by >= 1 % anywhere  -> open question (keep the 2.10-fitted set or allow sdk14)
  new faster by >= 1 % on both   -> keep sdk210 (it also places faster)
Judge new / old only: the old arm is a fresh build of the production schedule (chr1 25,808 B/PE against production's
26,374), not the production run (chr21 52,031, chr1 130,500).
"""
import os
import sys

import numpy as np

H = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("WORK", os.path.expanduser("~/kakuro/work")), "sdk210/hw")
PRED = {"chr21": (51424, 51812), "chr1": (129262, 129694)}       # lane model (sdk210): old, new
ratios = {}
for g in ("chr21", "chr1"):
    med = {}
    for v in ("old", "new"):
        f = os.path.join(H, f"dld_S755_ab_{g}_{v}", "dld_times.npz")
        if not os.path.exists(f):
            print(f"{g} {v}: no {f} (job not run yet)")
            continue
        z = np.load(f)
        s = z["solves"].astype(np.int64)                 # (solves, PEs): cycles of each solve on each PE
        m = s.max(axis=1)
        med[v] = float(np.median(m))
        print(f"CHIP,ab_{g}_{v},solves={len(m)},max_median={med[v]:.0f},max_min={m.min()},max_max={m.max()},"
              f"first_max={int(z['rel'][0].max())},lane_pred={PRED[g][v == 'new']}")
    if len(med) == 2:
        ratios[g] = med["new"] / med["old"]
        print(f"  {g}: new / old = {ratios[g]:.4f} (lane model predicted {PRED[g][1] / PRED[g][0]:.4f})")
if len(ratios) == 2:
    if any(r >= 1.01 for r in ratios.values()):
        print("DECISION: sdk210 placements slower by >= 1 % -> open question (keep the 2.10 set or allow --consts sdk14)")
    else:
        print("DECISION: keep --consts sdk210 as the default (" +
              ", ".join(f"{g} {100 * (r - 1):+.2f} %" for g, r in ratios.items()) + ")")
else:
    print("DECISION: pending (not all four runs are in)")
