#!/usr/bin/env python3
"""
compile_from_json.py — off-queue build from a parameters-only artifact_path.json.

For matrices that live only on the Neocortex usernode (the paper's scaling matrices, GBs each): the
compile driver runs there with --params-only (it needs the matrix to size the buffers, not to
compile), the small artifact_path.json is copied here, and this compiles it with the local SDK
container cslc and packages the appliance artifact (package_artifact.py):

  python3 compile_from_json.py --work <dir with artifact_path.json> --src <CSL source dir> [--no-recurse]

The JSON must carry `cslc_args` for the full wafer (762,1172); it is updated in place (artifact
path, local_hw, offqueue). Copy the dir (tarball + JSON) back and launch it with launch_offqueue.sh.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from sdk_compile import compile_local   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--no-recurse", action="store_true")
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    meta_path = os.path.join(work, "artifact_path.json")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    cslc_args = meta["cslc_args"]
    assert "--fabric-dims=762,1172" in cslc_args, f"not a full-wafer build: {cslc_args}"
    t = time.perf_counter()
    print(f"== compile_from_json {work}\n   src {a.src}\n   cslc {cslc_args}", flush=True)
    art = compile_local(os.path.abspath(a.src), "layout.csl", cslc_args, work)
    meta.update(artifact_path=art, local_hw=True, sim=False, local=False, fabric_dims="762,1172")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    cmd = [sys.executable, os.path.join(HERE, "package_artifact.py"), "--work", work, "--src", a.src]
    if a.no_recurse:
        cmd.append("--no-recurse")
    subprocess.run(cmd, check=True)
    print(f"== done in {time.perf_counter() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
