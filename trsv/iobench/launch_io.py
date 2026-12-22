#!/usr/bin/env python3
"""launch_io.py — run the memcpy bandwidth benchmark (reads artifact_path.json)."""
import argparse
import json
import os
import shlex
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--sizes", default=None, help="words per PE, e.g. 16,256,1024,4096 (default: N/64..N)")
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--try16", action="store_true", help="also time MEMCPY_16BIT copy mode (u32 container)")
ap.add_argument("--barrier", action="store_true", help="run_io.py --barrier: time H2D until landed")
args = ap.parse_args()

with open("artifact_path.json", encoding="utf-8") as f:
    d = json.load(f)
sizes = args.sizes or ",".join(str(max(1, d["N"] >> k)) for k in (6, 4, 2, 0))
cmaddr = "" if d["sim"] else "--cmaddr %CMADDR% "
cmd = (f"cs_python run_io.py --name {d['name']} {cmaddr}--sizes {sizes} --reps {args.reps}"
       + (" --try16" if args.try16 else "") + (" --barrier" if args.barrier else ""))
print("run:", cmd)
here = os.path.dirname(os.path.abspath(__file__))
if d.get("local"):
    # run in the cwd (holds artifact_path.json and the compiled output); script from the iobench dir
    full = [os.environ.get("CS_PYTHON", "cs_python"), os.path.join(here, "run_io.py")] + shlex.split(cmd)[2:]
    print("local run:", " ".join(shlex.quote(c) for c in full), flush=True)
    sys.exit(subprocess.run(full).returncode)

from cerebras.sdk.client import SdkLauncher   # noqa: E402

with SdkLauncher(d["artifact_path"], simulator=d["sim"], disable_version_check=True) as launcher:
    launcher.stage(os.path.join(here, "run_io.py"))
    launcher.stage(os.path.abspath("artifact_path.json"))   # written by compile_io.py into the cwd
    print(launcher.run(cmd))
