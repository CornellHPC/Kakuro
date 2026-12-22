#!/usr/bin/env python3
"""launch_sb.py — run streambench (reads artifact_path.json in the cwd). Extra args go to run_sb.py."""
import json
import os
import shlex
import subprocess
import sys

with open("artifact_path.json", encoding="utf-8") as f:
    d = json.load(f)
extra = " ".join(shlex.quote(a) for a in sys.argv[1:])
# The sink tests (16 entry PEs, long streams) hung the CS-3 for up to 3 h; a shared system needs a guard
if not (d["sim"] or d.get("local")) and "sink" in extra and os.environ.get("SB_ALLOW_SINK") != "1":
    sys.exit("refusing sink tests on hardware: they hung the CS-3. Set SB_ALLOW_SINK=1 (and use a "
             "running-time watchdog, e.g. a launch_wd.sh-style cancel) to run them anyway.")
cmaddr = "" if d["sim"] or d.get("local") else "--cmaddr %CMADDR% "
cmd = f"cs_python run_sb.py --name {d['name']} {cmaddr}{extra}".strip()
print("run:", cmd, flush=True)
here = os.path.dirname(os.path.abspath(__file__))
if d.get("local"):
    full = [os.environ.get("CS_PYTHON", "cs_python"), os.path.join(here, "run_sb.py")] + shlex.split(cmd)[2:]
    sys.exit(subprocess.run(full).returncode)

from cerebras.sdk.client import SdkLauncher   # noqa: E402

with SdkLauncher(d["artifact_path"], simulator=d["sim"], disable_version_check=True) as launcher:
    launcher.stage(os.path.join(here, "run_sb.py"))
    launcher.stage(os.path.abspath("artifact_path.json"))
    if os.environ.get("SB_PROBE") == "1":
        # what the worker's links are (read-only): the runtime opens RoCE flows on 3 ports x 4 addresses, and queued
        # transfers stop at 11-11.6 GB/s per direction; is that the worker's own NIC?
        probe = ("for i in /sys/class/net/*; do echo \"NIC $(basename $i) speed=$(cat $i/speed 2>/dev/null) "
                 "state=$(cat $i/operstate 2>/dev/null) mtu=$(cat $i/mtu 2>/dev/null)\"; done; "
                 "echo \"CPUS $(nproc) $(grep -m1 'model name' /proc/cpuinfo)\"; "
                 "ls /sys/class/infiniband 2>/dev/null | sed 's/^/RDMA /'; "
                 "for d in /sys/class/infiniband/*/ports/*; do echo \"RDMAPORT $d rate=$(cat $d/rate 2>/dev/null) "
                 "state=$(cat $d/state 2>/dev/null)\"; done")
        try:
            print(launcher.run(probe), flush=True)
        except Exception as e:                          # a probe must never cost the run
            print("probe failed:", e, flush=True)
    print(launcher.run(cmd), flush=True)
