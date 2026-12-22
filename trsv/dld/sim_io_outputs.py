#!/usr/bin/env python3
"""sim_io_outputs.py <out.npy> [preset] [fraction] [seed] — an output-row list for a synthetic preset (sim_io.sh):
a seeded random subset of the rows, as `compile_dld.py --outputs` takes it."""
import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE)); sys.path.insert(0, _HERE)
from dld_matrix import add_matrix_args, matrix_cfg, build_system   # noqa: E402

out = sys.argv[1]
preset = sys.argv[2] if len(sys.argv) > 2 else "tiny"
frac = float(sys.argv[3]) if len(sys.argv) > 3 else 0.4
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 5
ap = argparse.ArgumentParser()
add_matrix_args(ap)
s = build_system(matrix_cfg(ap.parse_args(["--preset", preset])))
rows = np.flatnonzero(np.random.default_rng(seed).random(s["K"]) < frac)
np.save(out, rows)
print(f"{out}: {len(rows):,} of {s['K']:,} rows ({preset})")
