#!/usr/bin/env python3
"""
compile_hop.py — compile the per-hop latency microbenchmark (W x 1 PEs).

  python3 compile_hop.py --W 32 --nmax 256          # real hardware (full-wafer dims)
  python3 compile_hop.py --W 32 --nmax 256 --sim    # simulator
"""
import argparse
import json
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, ".."))
from sdk_compile import compile_csl, compile_local   # noqa: E402

WSE3_FABRIC_DIMS = "762,1172"

ap = argparse.ArgumentParser()
ap.add_argument("--W", type=int, default=32, help="row length; chain turnaround k <= W-1")
ap.add_argument("--nmax", type=int, default=256, help="max wavelets per op")
ap.add_argument("--sim", action="store_true")
ap.add_argument("--local", action="store_true", help="local cslc ($CSLC) instead of an appliance job; implies --sim")
ap.add_argument("--local-hw", action="store_true",
                help="local cslc for the real wafer (off-queue build; package with sdk_tools/package_artifact.py)")
ap.add_argument("--fabric-dims", default=None)
ap.add_argument("--name", default="out")
args = ap.parse_args()
if args.local:
    args.sim = True
if args.local_hw:
    args.local, args.sim = False, False

fabric_dims = args.fabric_dims or (f"{args.W + 7},3" if args.sim else WSE3_FABRIC_DIMS)
cslc_args = (f"--arch=wse3 --fabric-dims={fabric_dims} --fabric-offsets=4,1 "
             f"--params=W:{args.W},NMAX:{args.nmax} --memcpy --channels 1 -o {args.name}")
print("cslc args:", cslc_args)
if args.local or args.local_hw:
    artifact_path = compile_local(here, "layout.csl", cslc_args, ".")
else:
    artifact_path = compile_csl(here, "layout.csl", cslc_args, ".")
with open("artifact_path.json", "w", encoding="utf-8") as f:
    json.dump(dict(artifact_path=artifact_path, name=args.name, sim=args.sim, local=args.local,
                   local_hw=args.local_hw, cslc_args=cslc_args, fabric_dims=fabric_dims,
                   W=args.W, nmax=args.nmax), f, indent=2)
print("artifact_path =", artifact_path)
