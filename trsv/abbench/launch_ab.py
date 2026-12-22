#!/usr/bin/env python3
"""launch_ab.py — run the A/b memcpy benchmark (reads artifact_path.json from compile_ab.py)."""
import argparse
import json
import os

import shlex
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
TRSV = os.path.join(HERE, "..")
import sys  # noqa: E402
sys.path.insert(0, TRSV)
from launch_trsv import stage_big   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=3)
args = ap.parse_args()

with open("artifact_path.json", encoding="utf-8") as f:
    d = json.load(f)
cmaddr = "" if d["sim"] else "--cmaddr %CMADDR% "
cmd = f"cs_python run_ab.py --name {d['name']} {cmaddr}--reps {args.reps}"
print("run:", cmd)
if d.get("local"):
    # local SDK container: run the driver directly; it finds ../ modules and the matrix by path
    full = [os.environ.get("CS_PYTHON", "cs_python")] + shlex.split(cmd)[1:]
    print("local run:", " ".join(shlex.quote(c) for c in full), flush=True)
    sys.exit(subprocess.run(full, cwd=HERE).returncode)

from cerebras.sdk.client import SdkLauncher   # noqa: E402

with SdkLauncher(d["artifact_path"], simulator=d["sim"], disable_version_check=True) as launcher:
    launcher.stage(os.path.join(HERE, "run_ab.py"))
    launcher.stage(os.path.abspath("artifact_path.json"))   # the one read above (cwd)
    for fn in ("trsv_gen.py", "trsv_partition.py", "compile_trsv.py", "sdk_compile.py", "predict_trsv.py"):
        launcher.stage(os.path.join(TRSV, fn))
    reassemble = None
    m = d["matrix"]
    if m.get("file"):
        reassemble = stage_big(launcher, m["file"])
        if m.get("cutoffs"):
            launcher.stage(m["cutoffs"])
    print(launcher.run(f"{reassemble} && {cmd}" if reassemble else cmd))
