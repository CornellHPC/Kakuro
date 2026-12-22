#!/usr/bin/env python3
"""place.py <name> [dld_place.py options] — the pipeline's placer (trsv/dld/dld_place.py, unchanged, default options:
S = 755, constants sdk210, references tail and center) on a general system's file, under the study's memory watchdog.
Writes <prefix>_S755_place_sched.npz (pi, rnd) for gate.py --schedule / lane_pred.py / compile_dld.py --schedule."""
import os
import sys

import gen_lib as g

name, rest = sys.argv[1], sys.argv[2:]
g.watchdog(float(os.environ.get("GEN_MEM_GB", 12.0)))
p = g.prefix(name)
sys.argv = ["dld_place.py", "--file", p + "_A.npz", "--cutoffs", p + "_cutoffs.npy", "--out",
            p + "_S755_place_sched.npz"] + rest
import dld_place                                             # noqa: E402

dld_place.main()
