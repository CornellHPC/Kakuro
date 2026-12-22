#!/usr/bin/env python3
"""
compile_op.py — compile the op-level microbenchmark (3 x 3 PEs).

  python3 compile_op.py --local                 # usernode simulator (SDK 2.10.1 container, $CSLC / $CS_PYTHON)
  python3 compile_op.py --local-hw              # off-queue hardware build (package_artifact.py)
  python3 compile_op.py                         # appliance compile job (SDK 2.10), hardware
Filter probes: --fk period, --fmax max_counter, --finit init_counter. --zero enables the .zero output DSD.
"""
import argparse
import json
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, ".."))
from sdk_compile import compile_csl, compile_local   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--nmax", type=int, default=1024)
ap.add_argument("--zero", type=int, default=1)
ap.add_argument("--idx", type=int, default=1, help="0: leave mode 25 (explicit index offset) out of the build")
ap.add_argument("--fk", type=int, default=8)
ap.add_argument("--fmax", type=int, default=0)
ap.add_argument("--finit", type=int, default=0)
ap.add_argument("--sim", action="store_true")
ap.add_argument("--local", action="store_true")
ap.add_argument("--local-hw", action="store_true")
ap.add_argument("--name", default="out")
args = ap.parse_args()
if args.local:
    args.sim = True
if args.local_hw:
    args.local, args.sim = False, False
fabric = "10,5" if args.sim else "762,1172"
cslc_args = (f"--arch=wse3 --fabric-dims={fabric} --fabric-offsets=4,1 "
             f"--params=NMAX:{args.nmax},HAS_ZERO:{args.zero},HAS_IDX:{args.idx},FK:{args.fk},FMAX:{args.fmax},FINIT:{args.finit} "
             f"--memcpy --channels 1 -o {args.name}")
print("cslc args:", cslc_args)
artifact_path = (compile_local if (args.local or args.local_hw) else compile_csl)(here, "layout.csl", cslc_args, ".")
with open("artifact_path.json", "w", encoding="utf-8") as f:
    json.dump(dict(artifact_path=artifact_path, name=args.name, sim=args.sim, local=args.local,
                   local_hw=args.local_hw, cslc_args=cslc_args, fabric_dims=fabric), f, indent=2)
print("artifact_path =", artifact_path)
