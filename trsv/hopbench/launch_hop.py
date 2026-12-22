#!/usr/bin/env python3
"""
launch_hop.py — run the per-hop microbenchmark sweep on the CS-3 (or simulator).

  python3 launch_hop.py                                   # default sweep
  python3 launch_hop.py --ks 1,2,4,8,16,31 --ns 1,16,256 --reps 5
"""
import argparse
import json
import os

from cerebras.sdk.client import SdkLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--ks", default=None, help="chain turnaround PEs (default 1,2,4,...,W-1)")
ap.add_argument("--ns", default="1,4,16,64,256", help="wavelets per op")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--modes", default="4,1,2,3,0", help="4 chain one-op (SpMV-exact), 1 router, 2 relay, 3 store-and-forward, 0 chain two-op")
args = ap.parse_args()

with open("artifact_path.json", encoding="utf-8") as f:
    data = json.load(f)
W = data["W"]
ks = args.ks or ",".join(str(k) for k in sorted({*(2 ** i for i in range(20) if 2 ** i < W), W - 1}))
# SdkLauncher rejects the %CMADDR% placeholder in simulator mode; without
# --cmaddr, SdkRuntime runs the simulator itself.
cmaddr = "" if data["sim"] else "--cmaddr %CMADDR% "
cmd = (f"cs_python run_hop.py --name {data['name']} {cmaddr}"
       f"--ks {ks} --ns {args.ns} --reps {args.reps} --modes {args.modes}")
print("run command:", cmd)
here = os.path.dirname(os.path.abspath(__file__))
with SdkLauncher(data["artifact_path"], simulator=data["sim"], disable_version_check=True) as launcher:
    launcher.stage(os.path.join(here, "run_hop.py"))
    launcher.stage(os.path.join(here, "fit_hop.py"))
    launcher.stage(os.path.abspath("artifact_path.json"))   # the one read above (cwd)
    print(launcher.run(cmd))
