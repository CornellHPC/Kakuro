#!/usr/bin/env python3
"""
launch.py — Run compiled SpMV kernel on the Cerebras CS-3 via SdkLauncher.

Reads the artifact path from artifact_path.json (written by compile.py),
stages the host-side Python files onto the appliance, then runs run_test.py
with --cmaddr substituted automatically by SdkLauncher.

Usage:
  python3 launch.py
  python3 launch.py --permute
  python3 launch.py --sparsity 0.95 --seed 7
  python3 launch.py --file ../chr21.npz
"""

import argparse
import json
import os
import subprocess

import shlex
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--sparsity",       type=float, default=None)
parser.add_argument("--seed",           type=int,   default=None)
parser.add_argument("--file",           type=str,   default=None,
                    help="Pass a matrix file to run_test.py (must also be staged)")
parser.add_argument("--permute",        action="store_true", default=False)
parser.add_argument("--permute-trials", type=int,   default=10)
parser.add_argument("--permute-seed",   type=int,   default=None)
parser.add_argument("--dist",           type=str,   default=None,
                    choices=[None, "uniform", "grg"],
                    help="Matrix distribution to generate (default: compile-time value)")
parser.add_argument("--balance-cols",   action="store_true", default=False,
                    help="Apply balanced column permutation (needed for GRG-like skew)")
parser.add_argument("--balance-rows",   action="store_true", default=False,
                    help="Apply balanced row permutation (for row-skewed matrices)")
parser.add_argument("--barrier",        action="store_true",
                    help="run_test.py --barrier: 1-word D2H from all PEs before each launch")
parser.add_argument("--reps",           type=int,   default=0,
                    help="run_test.py --reps: repeated x on / kernel / y off with A resident")
parser.add_argument("--K",              type=int,   default=None,
                    help="Column-split passes / balanced group multiplier")
parser.add_argument("--serial",         action="store_true",
                    help="stream build only: run_stream_test.py --serial (blocking x stream, then y)")
parser.add_argument("--x-order",        choices=["row", "col"], default=None,
                    help="stream build only: memcpy order of the x stream")
parser.add_argument("--y-order",        choices=["row", "col"], default=None,
                    help="stream build only: memcpy order of the y stream")
parser.add_argument("--no-barrier",     action="store_true",
                    help="stream builds: run_stream_test.py --no-barrier (never barrier after A loads)")
parser.add_argument("--a-modes",        default=None,
                    help="stream builds: run_stream_test.py --a-modes (e.g. c1b,c8n,s1b,s8n; s* needs --packed)")
args = parser.parse_args()

with open("artifact_path.json", "r", encoding="utf-8") as f:
    data = json.load(f)

artifact_path = data["artifact_path"]
sim = data.get("sim", False)  # set by compile.py; hardware run unless compiled with --sim

# Fall back to compile-time values if not overridden on CLI
sparsity = args.sparsity if args.sparsity is not None else data.get("sparsity", 0.9)
seed     = args.seed     if args.seed     is not None else data.get("seed", 42)

local = data.get("local", False)
# SdkLauncher rejects the %CMADDR% placeholder in simulator mode; without
# --cmaddr, SdkRuntime runs the simulator itself.
cmaddr = "" if sim else "--cmaddr %CMADDR% "
stream = data.get("stream", False)   # compile.py --stream: spmv_stream/ + run_stream_test.py
driver = "run_stream_test.py" if stream else "run_test.py"
run_cmd = f"cs_python {driver} --name out {cmaddr}--sparsity {sparsity} --seed {seed}"
if args.file:
    # appliance: the matrix is staged into the worker's cwd; local: use the path as given
    fpath = os.path.abspath(args.file) if local else os.path.basename(args.file)
    run_cmd += f" --file {shlex.quote(fpath)}"
if args.permute:
    run_cmd += f" --permute --permute-trials {args.permute_trials}"
    if args.permute_seed is not None:
        run_cmd += f" --permute-seed {args.permute_seed}"
# Distribution / balancing (fall back to compile-time values if not given)
dist = args.dist if args.dist is not None else data.get("dist", "uniform")
run_cmd += f" --dist {dist}"
if args.balance_cols or data.get("balance_cols", False):
    run_cmd += " --balance-cols"
if args.balance_rows or data.get("balance_rows", False):
    run_cmd += " --balance-rows"
K = args.K if args.K is not None else data.get("K", 1)
run_cmd += f" --K {K}"
if args.reps:
    run_cmd += f" --reps {args.reps}"
if args.barrier:   # run_test.py: before every launch; run_stream_test.py: once, between the A copy and arm()
    run_cmd += " --barrier"
if stream:
    if args.serial:
        run_cmd += " --serial"
    if args.x_order:
        run_cmd += f" --x-order {args.x_order}"
    if args.y_order:
        run_cmd += f" --y-order {args.y_order}"
    if args.a_modes:
        run_cmd += f" --a-modes {args.a_modes}"
    if args.no_barrier:
        run_cmd += " --no-barrier"

print(f"artifact_path: {artifact_path}")
print(f"run command:   {run_cmd}")
print(f"Launching on {'LOCAL SIMULATOR' if local else 'SIMULATOR (simfabric)' if sim else 'CS-3 hardware'}...")

testing_dir = os.path.dirname(os.path.abspath(__file__))

if local:
    # Local SDK container (e.g. Perlmutter): run the driver directly with cs_python.
    cs_python = os.environ.get("CS_PYTHON", "cs_python")
    cmd = [cs_python] + shlex.split(run_cmd)[1:]
    print("local run:", " ".join(shlex.quote(c) for c in cmd), flush=True)
    sys.exit(subprocess.run(cmd, cwd=testing_dir).returncode)

sys.path.insert(0, os.path.join(testing_dir, "..", "trsv"))
from launch_trsv import stage_big             # noqa: E402
from cerebras.sdk.client import SdkLauncher   # noqa: E402

with SdkLauncher(artifact_path, simulator=sim, disable_version_check=True) as launcher:
    launcher.stage(os.path.join(testing_dir, driver))
    if stream:
        launcher.stage(os.path.join(testing_dir, "stream_buffers.py"))
    launcher.stage(os.path.join(testing_dir, "permute_search.py"))
    launcher.stage(os.path.join(testing_dir, "spmv_utils.py"))
    launcher.stage(os.path.join(testing_dir, "grg_gen.py"))

    reassemble = stage_big(launcher, args.file) if args.file else None

    # Reassemble (if chunked) then run, chained into ONE shell command so they
    # share the same working directory — a separate run() call gets a fresh
    # extraction and would lose the file that `cat` created.
    full_cmd = f"{reassemble} && {run_cmd}" if reassemble else run_cmd
    response = launcher.run(full_cmd)
    print(response)
