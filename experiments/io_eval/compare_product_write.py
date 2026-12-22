"""Compare collection and publication of complete product rows on Neocortex.

The caller supplies FP64 reference rows from the explicit genotype scan. Write their
exact FP32 equivalents once, then preload that file in each fresh process. Time
from available product rows to a checksummed NPY in local worker storage.
"""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import resource
import shlex
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
TRSV = HERE if (HERE / "product_output.py").is_file() else HERE.parent.parent / "trsv"
sys.path.insert(0, str(TRSV))
from product_output import download_products, file_digest, product_writer, save_products


def one(source, path, direction, size, mode):
    values = np.load(source, allow_pickle=False)
    groups = range(0, len(values), size)
    printed = io.StringIO()
    with redirect_stdout(printed):
        start = perf_counter()
        if mode == "collect":
            saved = np.empty_like(values)
            for first in groups:
                saved[first:first + size] = values[first:first + size]
            save_products(path, saved, direction)
        else:
            with product_writer(path, values.shape, direction) as write:
                for first in groups:
                    write(first, values[first:first + size])
        seconds = perf_counter() - start
    row, = [json.loads(s.split(" ", 1)[1]) for s in printed.getvalue().splitlines() if s.startswith("PRODUCT_FILE ")]
    if sys.platform.startswith("linux"):
        # ru_maxrss can retain a forked parent's earlier high-water mark across exec.
        status = Path("/proc/self/status").read_text().splitlines()
        peak = int(next(line.split()[1] for line in status if line.startswith("VmHWM:"))) / 1024
    else:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    return dict(**row, seconds=seconds, peak_mib=peak)


def service(args, source, target, count, oracle):
    from cerebras.sdk.client import SdkLauncher

    cfg = json.loads((args.sim_build / "artifact_path.json").read_text())
    if not cfg.get("sim"):
        raise ValueError("a CPU-service simulator artifact is required")
    artifact = (args.sim_build / cfg["artifact_path"]).resolve(strict=True)
    with SdkLauncher(str(artifact), simulator=True, disable_version_check=True,
                     resource_cpu=1000, resource_mem=4 << 30) as launcher:
        for f in (Path(__file__).resolve(), TRSV / "product_output.py", source):
            launcher.stage(str(f))
        for pair in range(1, args.pairs + 1):
            for mode in (("collect", "stream") if pair % 2 else ("stream", "collect")):
                cmd = ["env", "OPENBLAS_NUM_THREADS=1", "cs_python", Path(__file__).name, "publish",
                       source.name, "products.npy", args.direction, str(count), mode]
                start = perf_counter()
                response = launcher.run(shlex.join(cmd))
                delivery = download_products(launcher, response, "products.npy", target, args.direction, start)
                record, = [json.loads(s.split(" ", 1)[1]) for s in response.splitlines() if s.startswith("PRODUCT_FILE ")]
                if delivery["sha256"] != oracle:
                    raise ValueError("worker output differs from the staged product values")
                print("PRODUCT_WRITE_REQUEST", json.dumps(dict(chromosome=args.chromosome, pair=pair, mode=mode,
                      batch=count, direction=args.direction, bytes=delivery["bytes"], sha256=delivery["sha256"],
                      worker_publish_s=record["seconds"], download_s=delivery["download_s"],
                      invocation_to_download_s=delivery["request_start_to_download_s"],
                      invocation_to_checked_file_s=delivery["launcher_to_file_s"])), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("--chromosome", type=int, required=True)
    p.add_argument("--direction", choices=["gv", "gtw"], required=True)
    p.add_argument("--pairs", type=int, default=4)
    p.add_argument("--sim-build", type=Path, help="compare through the actual SDK download on one CPU worker")
    p.add_argument("--scratch", type=Path, help="directory for private temporary files")
    a = p.parse_args()
    ref = np.load(a.reference, allow_pickle=False, mmap_mode="r")
    if a.pairs < 1 or ref.ndim != 2 or ref.dtype != np.float64 or min(ref.shape) < 1:
        p.error("provide FP64 reference rows and a positive number of pairs")
    with tempfile.TemporaryDirectory(dir=a.scratch) as temp:
        source = Path(temp, "expected.npy")
        target = Path(temp, "product.npy")
        staged = np.lib.format.open_memmap(source, mode="w+", dtype=np.float32, shape=ref.shape)
        for i, row in enumerate(ref):
            staged[i] = row
            if not np.all(np.isfinite(row)) or not np.array_equal(staged[i], row):
                raise ValueError("this experiment requires references exactly representable in FP32")
        count = len(ref)
        del staged, row, ref
        oracle = file_digest(source)
        if a.sim_build:
            service(a, source, target, count, oracle)
            return
        for size in sorted({1, count}):
            for pair in range(1, a.pairs + 1):
                for mode in (("collect", "stream") if pair % 2 else ("stream", "collect")):
                    cmd = [sys.executable, __file__, "one", str(source), str(target), a.direction, str(size), mode]
                    row = json.loads(subprocess.check_output(cmd, text=True))
                    if row["sha256"] != oracle or file_digest(target) != oracle:
                        raise ValueError("published file differs from the independent array")
                    print(json.dumps(dict(chromosome=a.chromosome, pair=pair, batch=size, mode=mode, **row)), flush=True)
                    target.unlink()


if __name__ == "__main__":
    if sys.argv[1:2] in (["one"], ["publish"]):
        row = one(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[6])
        prefix = "PRODUCT_FILE " if sys.argv[1] == "publish" else ""
        print(prefix + json.dumps(row))
    else:
        main()
