"""Measure staging and verify remote reassembly of the same large input in four simulator-service jobs."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import sys
import time

from cerebras.sdk.client import SdkLauncher

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "trsv"))
import launch_trsv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("sim_build", type=Path, help="a small appliance simulator build directory")
    parser.add_argument("old_module", type=Path, help="the original launch_trsv.py from the baseline revision")
    parser.add_argument("out", type=Path, help="a fresh private directory")
    args = parser.parse_args()
    source, build, root = args.source.resolve(strict=True), args.sim_build.resolve(), args.out.resolve()
    cfg = json.loads((build / "artifact_path.json").read_text())
    if not cfg["sim"] or source.stat().st_size <= launch_trsv.STAGE_LIMIT:
        parser.error("supply a simulator build and an input larger than the SDK stage limit")
    artifact = (build / cfg["artifact_path"]).resolve(strict=True)
    spec = importlib.util.spec_from_file_location("baseline_stager", args.old_module)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    root.mkdir(mode=0o700)
    source_digest = hashlib.sha256()
    with source.open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 23), b""):
            source_digest.update(chunk)
    expected = source_digest.hexdigest()
    for i, mode in enumerate(("original", "bounded", "bounded", "original")):
        directory = root / f"{i}-{mode}"
        directory.mkdir()
        alias = directory / "graph.npz"
        alias.symlink_to(source)
        os.chdir(directory)
        records = []
        with SdkLauncher(str(artifact), simulator=True, disable_version_check=True, resource_mem=4 << 30) as launcher:
            class Observer:
                def stage(self, filename):
                    part = Path(filename)
                    # Both implementations stage from a private directory. Count only their part files.
                    pattern = "graph.npz.part.*" if mode == "original" else "*.part"
                    live = sum(p.stat().st_size for p in part.parent.glob(pattern))
                    t = time.perf_counter()
                    launcher.stage(filename)
                    records.append((part.stat().st_size, live, time.perf_counter() - t))
            start = time.perf_counter()
            reassemble = (old if mode == "original" else launch_trsv).stage_big(Observer(), str(alias))
            staged = time.perf_counter()
            command = f"{reassemble} && sha256sum {shlex.quote(alias.name)}"
            response = launcher.run(command)
            done = time.perf_counter()
        hashes = [line.split() for line in response.splitlines() if line.endswith("  graph.npz")]
        if hashes != [[expected, "graph.npz"]]:
            raise ValueError("worker reassembly differs from the original file")
        size = source.stat().st_size
        if sum(r[0] for r in records) != size:
            raise ValueError("staged size differs from source")
        row = dict(mode=mode, repeat=i, source_bytes=size, sha256=expected, parts=len(records),
                   peak_temp_bytes=max(r[1] for r in records), stage_s=staged - start,
                   upload_calls_s=sum(r[2] for r in records), run_call_s=done - staged)
        print(json.dumps(row), flush=True)
        with (root / "results.jsonl").open("a") as out:
            out.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
