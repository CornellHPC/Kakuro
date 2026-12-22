#!/usr/bin/env python3
"""launch_op.py — run the op-level microbenchmark on the CS-3 (or appliance simulator); artifact_path.json in the cwd."""
import argparse
import json
import os

from cerebras.sdk.client import SdkLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--ns", default="64,256,1024")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--modes", default=None)
ap.add_argument("--ms", default=None, help="modes 30-32: nonzeros per piece")
ap.add_argument("--bs", default=None, help="mode 31: block sizes")
ap.add_argument("--ls", default=None, help="modes 26, 27: run lengths")
ap.add_argument("--slow", default=None, help="modes 50-53: words per loop pass of the slow sources")
args = ap.parse_args()
with open("artifact_path.json", encoding="utf-8") as f:
    data = json.load(f)
cmaddr = "" if data["sim"] else "--cmaddr %CMADDR% "
cmd = f"cs_python run_op.py --name {data['name']} {cmaddr}--ns {args.ns} --reps {args.reps}"
if args.modes:
    cmd += f" --modes {args.modes}"
if args.ms:
    cmd += f" --ms {args.ms}"
if args.bs:
    cmd += f" --bs {args.bs}"
if args.ls:
    cmd += f" --ls {args.ls}"
if args.slow:
    cmd += f" --slow {args.slow}"
print("run command:", cmd)
here = os.path.dirname(os.path.abspath(__file__))
with SdkLauncher(data["artifact_path"], simulator=data["sim"], disable_version_check=True) as launcher:
    launcher.stage(os.path.join(here, "run_op.py"))
    launcher.stage(os.path.abspath("artifact_path.json"))
    print(launcher.run(cmd))
