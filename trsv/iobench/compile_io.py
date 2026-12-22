#!/usr/bin/env python3
"""
compile_io.py — compile the memcpy bandwidth benchmark.

  python3 compile_io.py --W 64 --H 64 --N 4096 --channels 8          # hardware
  python3 compile_io.py --W 8 --H 8 --N 1024 --channels 1 --sim      # simulator
  python3 compile_io.py --W 8 --H 8 --N 1024 --channels 1 --local    # Perlmutter SDK container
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
ap.add_argument("--W", type=int, default=64)
ap.add_argument("--H", type=int, default=64)
ap.add_argument("--N", type=int, default=4096, help="u32 words per PE (<= ~10000)")
ap.add_argument("--channels", type=int, default=8)
ap.add_argument("--width-west-buf", type=int, default=0)
ap.add_argument("--width-east-buf", type=int, default=0)
ap.add_argument("--sim", action="store_true")
ap.add_argument("--local", action="store_true", help="local cslc ($CSLC); implies --sim")
ap.add_argument("--local-hw", action="store_true",
                help="local cslc for the real wafer (off-queue build; package with sdk_tools/package_artifact.py)")
ap.add_argument("--name", default="out")
args = ap.parse_args()
if args.local:
    args.sim = True
if args.local_hw:
    args.local, args.sim = False, False
assert args.channels <= args.H and 1 <= args.channels <= 16, "channels <= min(H, 16)"

ox = 4 + args.width_west_buf
if args.sim:
    dims = f"{ox + args.W + 3 + args.width_east_buf},{args.H + 2}"
else:
    dims = WSE3_FABRIC_DIMS
cslc = (f"--arch=wse3 --fabric-dims={dims} --fabric-offsets={ox},1 "
        f"--params=W:{args.W},H:{args.H},N:{args.N} --memcpy --channels {args.channels} "
        f"--width-west-buf={args.width_west_buf} --width-east-buf={args.width_east_buf} -o {args.name}")
print("cslc:", cslc)
artifact = (compile_local(here, "layout.csl", cslc, ".") if (args.local or args.local_hw)
            else compile_csl(here, "layout.csl", cslc, "."))
with open("artifact_path.json", "w", encoding="utf-8") as f:
    json.dump(dict(artifact_path=artifact, name=args.name, sim=args.sim, local=args.local,
                   local_hw=args.local_hw, cslc_args=cslc, fabric_dims=dims, W=args.W, H=args.H,
                   N=args.N, channels=args.channels, width_west_buf=args.width_west_buf,
                   width_east_buf=args.width_east_buf), f, indent=2)
print("artifact:", artifact)
