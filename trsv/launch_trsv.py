#!/usr/bin/env python3
"""
launch_trsv.py — run the compiled triangular-solve kernel on the CS-3 (or the
simulator, if compiled with --sim) via SdkLauncher.

Reads artifact_path.json written by compile_trsv.py, stages the host-side
Python files (and the matrix file, chunked if > 2 GB), and runs
run_trsv_test.py on the appliance worker with --cmaddr substituted.

Usage:
  python3 launch_trsv.py
  python3 launch_trsv.py --x-seed 7 --atol 1e-3
"""
import argparse
import json
import os
import shlex
import tempfile
from pathlib import Path

STAGE_LIMIT = 1_900_000_000   # gRPC upload cap per message


def stage_big(launcher, path):
    """Stage an input read-only. For a large input keep only one local part on disk."""
    path = Path(path)
    size = path.stat().st_size
    if size <= STAGE_LIMIT:
        launcher.stage(str(path))
        return None
    part_bytes = min(STAGE_LIMIT, 1500 * 1024**2)
    names = []
    print(f"  staging {path.name} in {(size + part_bytes - 1) // part_bytes} chunks", flush=True)
    with tempfile.TemporaryDirectory(prefix="trsv-stage-") as tmp, path.open("rb") as source:
        directory = Path(tmp)
        for offset in range(0, size, part_bytes):
            name = f"{directory.name}-{len(names):06d}.part"
            part = directory / name
            remaining = min(size - offset, part_bytes)
            with part.open("xb") as f:
                while remaining:
                    block = source.read(min(8 * 1024**2, remaining))
                    if not block:
                        raise OSError(f"input shortened while staging {path}")
                    f.write(block)
                    remaining -= len(block)
            launcher.stage(str(part))
            names.append(name)
            part.unlink()
        if source.read(1):
            raise OSError(f"input grew while staging {path}")
    parts = shlex.join(names)
    return f"cat {parts} > {shlex.quote(path.name)} && rm -f {parts}"


def main():
    from cerebras.sdk.client import SdkLauncher   # lazy: stage_big is imported by abbench on hosts without it
    ap = argparse.ArgumentParser()
    ap.add_argument("--x-seed", type=int, default=None)
    ap.add_argument("--rtol", type=float, default=1e-3)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--solves", type=int, default=0, help="Experiment 2: repeated solve I/O timing")
    ap.add_argument("--barrier", action="store_true", help="run_trsv_test.py --barrier (pre-launch D2H barrier)")
    ap.add_argument("--rhs", default=None, help="real right-hand sides (<prefix>_rhs.npz from grg_rhs.py); staged")
    args = ap.parse_args()

    with open("artifact_path.json", encoding="utf-8") as f:
        data = json.load(f)
    sim = data.get("sim", False)
    here = os.path.dirname(os.path.abspath(__file__))

    cmaddr = "" if sim else "--cmaddr %CMADDR% "      # simulator mode rejects the placeholder
    run_cmd = f"cs_python run_trsv_test.py --name {data['name']} {cmaddr}--rtol {args.rtol}"
    if args.x_seed is not None:
        run_cmd += f" --x-seed {args.x_seed}"
    if args.no_verify:
        run_cmd += " --no-verify"
    if args.solves:
        run_cmd += f" --solves {args.solves}"
    if args.barrier:
        run_cmd += " --barrier"
    if args.rhs:
        run_cmd += f" --rhs {shlex.quote(os.path.basename(args.rhs))}"

    print(f"artifact_path: {data['artifact_path']}")
    print(f"run command:   {run_cmd}")
    print(f"Launching on {'SIMULATOR' if sim else 'CS-3 hardware'}...")

    with SdkLauncher(data["artifact_path"], simulator=sim, disable_version_check=True) as launcher:
        # run_trsv_test.py imports build_matrix from compile_trsv (which imports sdk_compile)
        for fn in ("run_trsv_test.py", "trsv_gen.py", "trsv_partition.py", "predict_trsv.py",
                   "compile_trsv.py", "sdk_compile.py"):
            launcher.stage(os.path.join(here, fn))
        launcher.stage(os.path.abspath("artifact_path.json"))   # written by compile_trsv.py into the cwd
        reassemble = None
        mcfg = data["matrix"]
        if mcfg.get("file"):
            reassemble = stage_big(launcher, mcfg["file"])
            if mcfg.get("cutoffs"):
                launcher.stage(mcfg["cutoffs"])
        if args.rhs:
            r = stage_big(launcher, os.path.abspath(args.rhs))
            reassemble = f"{reassemble} && {r}" if (reassemble and r) else (reassemble or r)
        full_cmd = f"{reassemble} && {run_cmd}" if reassemble else run_cmd
        print(launcher.run(full_cmd))


if __name__ == "__main__":
    main()
