#!/usr/bin/env python3
"""
run_hypersparse.py — compile + launch Cerebras' spmv-hypersparse kernel on a
matrix of ours (CSR .npz from gen_matrix.py), appliance flow.

  python3 run_hypersparse.py --matrix mat.npz --W 16 --H 16 [--channels 1] [--sim|--local] [--weight-one]

Kernel: hypersparse_wse3/ (default) = their v1.4.0 kernel with WSE-3 plumbing edits
(see hypersparse_wse3/PORT.md); --orig uses the unmodified sdk-examples-$HS_REF copy
(WSE-2 only: fails to compile for WSE-3).
--local: local cslc + cs_python (SDK container, e.g. Perlmutter; SDK 1.4.0 there).
Off-queue hardware build (see trsv/sdk_tools/build_offqueue.sh, kernel "hypersparse"):
  --local-hw     compile locally for the full wafer, write artifact_path.json, stop
  --launch-only  (on the usernode, in the build dir) launch the packaged artifact from
                 artifact_path.json on the CS-3; no compile, no host preprocessing
"""
import argparse
import json
import math
import os
import sys
import time

import shlex
import subprocess

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "trsv"))
from launch_trsv import stage_big  # noqa: E402
from sdk_compile import compile_csl, compile_local   # noqa: E402
_ref = os.environ.get("HS_REF", "")
HS_ORIG = os.path.join(HERE, "sdk-examples" + (f"-{_ref}" if _ref else ""), "benchmarks", "spmv-hypersparse")
HS = HS_ORIG if "--orig" in sys.argv else os.path.join(HERE, "hypersparse_wse3")
sys.path.insert(0, HS)
from preprocess import preprocess        # noqa: E402
from memory_usage import memory_per_pe   # noqa: E402
try:
    from preprocess_fast import preprocess_fast   # noqa: E402  (hypersparse_wse3: vectorized, identical output)
except ImportError:
    preprocess_fast = None

WSE3_FABRIC_DIMS = (762, 1172)

ap = argparse.ArgumentParser()
ap.add_argument("--matrix", required=True)
ap.add_argument("--W", type=int, default=None)
ap.add_argument("--H", type=int, default=None)
ap.add_argument("--channels", type=int, default=1)
ap.add_argument("--width-west-buf", type=int, default=0)
ap.add_argument("--width-east-buf", type=int, default=0)
ap.add_argument("--sim", action="store_true")
ap.add_argument("--local", action="store_true", help="local cslc + cs_python; implies --sim")
ap.add_argument("--local-hw", action="store_true", help="local cslc, full wafer; compile only")
ap.add_argument("--launch-only", action="store_true", help="launch artifact_path.json's artifact")
ap.add_argument("--params-only", action="store_true",
                help="size the buffers and write artifact_path.json (with --local-hw: full-wafer cslc args) "
                     "without compiling; compile with trsv/sdk_tools/compile_from_json.py")
ap.add_argument("--slow-preprocess", action="store_true", help="use their pure-Python preprocess.py")
ap.add_argument("--reps", type=int, default=3, help="worker --reps (repeated solves, A resident)")
ap.add_argument("--weight-one", action="store_true")
ap.add_argument("--name", default="out_hs")
ap.add_argument("--orig", action="store_true", help="unmodified sdk-examples kernel (WSE-2 only)")
args = ap.parse_args()
if args.local:
    args.sim = True
assert os.path.isdir(HS), f"{HS} missing: run ./fetch_sdk_examples.sh {_ref}"
print("hypersparse kernel:", HS)


def worker_cmd(cmaddr):
    return (f"cs_python hypersparse_worker.py --name {shlex.quote(args.name)} {cmaddr}--reps {args.reps} "
            f"--matrix {shlex.quote(os.path.basename(args.matrix))}" + (" --weight-one" if args.weight_one else ""))


def launch_appliance(artifact, sim):
    from cerebras.sdk.client import SdkLauncher   # noqa: E402
    cmd = worker_cmd("" if sim else "--cmaddr %CMADDR% ")
    with SdkLauncher(artifact, simulator=sim, disable_version_check=True) as launcher:
        launcher.stage(os.path.join(HERE, "hypersparse_worker.py"))
        for fn in ("preprocess.py", "memory_usage.py", "preprocess_fast.py"):
            if os.path.exists(os.path.join(HS, fn)):
                launcher.stage(os.path.join(HS, fn))
        t = time.perf_counter()
        reassemble = stage_big(launcher, args.matrix)
        print(f"  matrix staged in {time.perf_counter()-t:.0f}s", flush=True)
        full = f"{reassemble} && {cmd}" if reassemble else cmd
        print("run:", full, flush=True)
        print(launcher.run(full))


if args.launch_only:
    with open("artifact_path.json", encoding="utf-8") as f:
        meta = json.load(f)
    args.name = meta["name"]
    args.weight_one = meta.get("weight_one", args.weight_one)
    print(f"launch-only: artifact {meta['artifact_path']}  grid {meta['W']}x{meta['H']}  "
          f"channels {meta['channels']}  sim={meta['sim']}  cslc: {meta['cslc_args']}")
    launch_appliance(meta["artifact_path"], meta["sim"])
    sys.exit(0)

assert args.W and args.H, "--W and --H are required"
assert args.H >= 4, "hypersparse kernel needs prows >= 4"

t0 = time.perf_counter()
A = sp.load_npz(args.matrix)
nrows, ncols = A.shape; nnz = A.nnz
print(f"matrix {args.matrix}: {nrows}x{ncols} nnz={nnz:,} format={A.format} ({time.perf_counter()-t0:.1f}s)")
t0 = time.perf_counter()
if preprocess_fast is not None and not args.slow_preprocess:
    Ac = A.tocsc(); Ac.sort_indices()
    info = preprocess_fast(nrows, ncols, args.W, args.H, Ac.indptr, Ac.indices, counts_only=True, verbose=True)
    del Ac
else:
    A = A.tocsr().astype(np.float32); A.sort_indices()
    Ac = A.tocsc(copy=True); Ac.sort_indices()
    info = preprocess(nrows, ncols, nnz, args.W, args.H, A.indptr, A.indices, Ac.indptr, Ac.indices, Ac.data)
del A
print(f"preprocess {time.perf_counter()-t0:.1f}s: max_local_nnz={info['max_local_nnz']} "
      f"cols={info['max_local_nnz_cols']} rows={info['max_local_nnz_rows']}")
local_vec_sz = math.ceil(math.ceil(ncols / args.W) / args.H)
local_out_vec_sz = math.ceil(math.ceil(nrows / args.H) / args.W)
mem = memory_per_pe(info["max_local_nnz"], info["max_local_nnz_cols"], info["max_local_nnz_rows"],
                    local_vec_sz, local_out_vec_sz)
print(f"memory per PE: {mem:,} B ({mem/1024:.1f} KB)")
assert mem < 46 * 1024, "exceeds PE memory; use a larger grid"

# their geometry: 3 memcpy columns + west buffer west of the core, 2 + east buffer east
core_x = 1 + 3 + args.width_west_buf; core_y = 1
min_w = core_x + args.W + 2 + 1 + args.width_east_buf; min_h = core_y + args.H + 1
if args.sim and not args.local_hw:
    fw, fh = min_w, min_h
else:
    fw, fh = WSE3_FABRIC_DIMS
    assert fw >= min_w and fh >= min_h
out_pad = math.ceil(nrows / args.H)
cslc = (f"--arch=wse3 --fabric-dims={fw},{fh} --fabric-offsets={core_x},{core_y} "
        f"--params=ncols:{ncols} --params=nrows:{nrows} --params=pcols:{args.W} --params=prows:{args.H} "
        f"--params=max_local_nnz:{info['max_local_nnz']} --params=max_local_nnz_cols:{info['max_local_nnz_cols']} "
        f"--params=max_local_nnz_rows:{info['max_local_nnz_rows']} --params=local_vec_sz:{local_vec_sz} "
        f"--params=local_out_vec_sz:{local_out_vec_sz} --params=y_pad_start_row_idx:{out_pad} "
        f"--memcpy --channels={args.channels} --width-west-buf={args.width_west_buf} "
        f"--width-east-buf={args.width_east_buf} -o {args.name}")
print("cslc:", cslc)
if args.params_only:
    artifact = None
    print("--params-only: not compiling")
elif args.local or args.local_hw:
    artifact = compile_local(os.path.join(HS, "src"), "layout.csl", cslc, ".")
else:
    artifact = compile_csl(os.path.join(HS, "src"), "layout.csl", cslc, ".")
print("artifact:", artifact)
with open("artifact_path.json", "w", encoding="utf-8") as f:
    json.dump(dict(artifact_path=artifact, name=args.name, sim=args.sim and not args.local_hw,
                   local=args.local, local_hw=args.local_hw, cslc_args=cslc, fabric_dims=f"{fw},{fh}",
                   W=args.W, H=args.H, channels=args.channels, matrix=os.path.abspath(args.matrix),
                   weight_one=args.weight_one, hs_dir=HS, nrows=nrows, ncols=ncols, nnz=int(nnz),
                   max_local_nnz=int(info["max_local_nnz"]), mem_per_pe=int(mem)), f, indent=2)
if args.local_hw or args.params_only:
    print("compiled for hardware (local cslc); package with trsv/sdk_tools/package_artifact.py"
          if not args.params_only else "parameters written to artifact_path.json")
    sys.exit(0)

if args.local:
    cmd = [os.environ.get("CS_PYTHON", "cs_python"), os.path.join(HERE, "hypersparse_worker.py"),
           "--name", args.name, "--matrix", os.path.abspath(args.matrix), "--hs-dir", HS,
           "--reps", str(args.reps)]
    if args.weight_one:
        cmd.append("--weight-one")
    print("local run:", " ".join(shlex.quote(c) for c in cmd), flush=True)
    sys.exit(subprocess.run(cmd).returncode)

launch_appliance(artifact, args.sim)
