#!/usr/bin/env python3
"""
compile_sb.py — compile streambench (memcpy streaming vs copy at the same ROI and bytes).

  python3 compile_sb.py --W 755 --H 755 --N 2304 --channels 16              # hardware, appliance compile (SDK 2.10)
  python3 compile_sb.py --W 8 --H 8 --N 64 --channels 1 --sim               # appliance simulator
  python3 compile_sb.py --W 8 --H 8 --N 64 --channels 1 --local             # usernode SDK 2.10.1 container ($CSLC)
  python3 compile_sb.py --W 755 --H 755 --N 2304 --channels 16 --local-hw   # off-queue SDK 2.10.1 hardware build
MEMCPY_IDS (stream colors passed to <memcpy/get_params> as IDs) is 1 for every build (SDK 2.10: appliance or the
usernode 2.10.1 container); --memcpy-ids 0 only rebuilds the legacy SDK 1.4.0 form.
"""
import argparse
import json
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, ".."))
from sdk_compile import compile_csl, compile_local   # noqa: E402

WSE3_FABRIC_DIMS = "762,1172"
H2D_ID, D2H_ID = 0, 1

ap = argparse.ArgumentParser()
ap.add_argument("--W", type=int, default=755)
ap.add_argument("--H", type=int, default=755)
ap.add_argument("--N", type=int, default=2304, help="u32 words per PE (largest L tested)")
ap.add_argument("--channels", type=int, default=16)
ap.add_argument("--sim", action="store_true")
ap.add_argument("--local", action="store_true", help="local cslc ($CSLC); implies --sim")
ap.add_argument("--local-hw", action="store_true", help="local cslc for the real wafer (off-queue build)")
ap.add_argument("--memcpy-ids", type=int, default=None, choices=[0, 1])
ap.add_argument("--name", default="out")
ap.add_argument("--west-buf", type=int, default=0, help="cslc --width-west-buf: buffer columns between the demux and "
                "the kernel (46 KB FIFO per PE row and column); the kernel then starts at fabric column 4 + this")
ap.add_argument("--east-buf", type=int, default=0, help="cslc --width-east-buf: buffer columns between kernel and mux")
ap.add_argument("--bands", default=None, help="EXPERIMENT (mk_cslc_x.sh front end only): channel band heights "
                "'h0,h1,...' instead of the front end's own split")
args = ap.parse_args()
if args.local:
    args.sim = True
if args.local_hw:
    args.local, args.sim = False, False
# the SDK front end takes at most 16 channels; the derived one of mk_cslc_x.sh (CSLC=.../cslc_x) up to 60
assert 1 <= args.channels <= min(60, args.H), "channels <= min(H, 60)"
if args.channels > 16 and not args.bands:
    # an even split: the SDK's rule leaves the first band with the remainder (60 channels on 755 rows: 47 rows, then
    # 59 bands of 12), and a transfer takes as long as its busiest band. --bands default keeps the SDK's rule.
    q, r_ = divmod(args.H, args.channels)
    args.bands = ",".join(str(q + (1 if i < r_ else 0)) for i in range(args.channels))
if args.bands == "default":
    args.bands = None
if args.bands:
    os.environ["CSLC_BANDS"] = args.bands
local = args.local or args.local_hw
ids = args.memcpy_ids if args.memcpy_ids is not None else 1     # SDK 2.10 only
dims = f"{args.W + 7 + args.west_buf + args.east_buf},{args.H + 2}" if args.sim else WSE3_FABRIC_DIMS
assert args.sim or 4 + args.west_buf + args.W + 3 + args.east_buf <= 762, "kernel + memcpy columns + buffers > 762"
bufs = (f"--width-west-buf={args.west_buf} --width-east-buf={args.east_buf} "
        if (args.west_buf or args.east_buf) else "")
cslc = (f"--arch=wse3 --fabric-dims={dims} --fabric-offsets={4 + args.west_buf},1 {bufs}"
        f"--params=W:{args.W},H:{args.H},N:{args.N},MEMCPY_IDS:{ids},"
        f"MEMCPYH2D_DATA_1_ID:{H2D_ID},MEMCPYD2H_DATA_1_ID:{D2H_ID} --memcpy --channels {args.channels} -o {args.name}")
print("cslc:", cslc, flush=True)
artifact = compile_local(here, "layout.csl", cslc, ".") if local else compile_csl(here, "layout.csl", cslc, ".")
with open("artifact_path.json", "w", encoding="utf-8") as f:
    json.dump(dict(artifact_path=artifact, name=args.name, sim=args.sim, local=args.local, local_hw=args.local_hw,
                   cslc_args=cslc, fabric_dims=dims, W=args.W, H=args.H, N=args.N, channels=args.channels,
                   memcpy_ids=ids, bands=args.bands, west_buf=args.west_buf, east_buf=args.east_buf, cslc=os.environ.get("CSLC", "cslc")), f, indent=2)
print("artifact:", artifact)
