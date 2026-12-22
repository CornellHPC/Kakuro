"""Compare the archived upload-buffer reader with a saved baseline module.

Run on the Neocortex usernode with a real packed manifest. The separate
verification pass hashes every returned word. Each timed pass uses four reads
in flight and touches the count plane, as the upload driver does.
With --cross-tile, compare per-tile and continuous read-ahead over the same archive.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

TESTING = Path(__file__).resolve().parents[2] / "testing"
sys.path.insert(0, str(TESTING))
import archive_direct_bands as current


def trial(args):
    module = current
    if args.mode == "baseline" and args.baseline:
        spec = importlib.util.spec_from_file_location("baseline_archive", args.baseline)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    info = json.loads(args.archive.read_text())
    digest = hashlib.sha256() if args.verify else None
    total = bands = 0
    counts = []
    start = perf_counter()
    if args.cross_tile and args.mode == "candidate":
        stream = current.read_across_tiles(args.archive, info, args.prefetch)
    elif args.cross_tile:
        stream = (band for i, row in enumerate(info["tiles"]) for j in range(len(row))
                  for band in current.read_bands(args.archive, info, i, j, prefetch=args.prefetch))
    else:
        stream = module.read_bands(args.archive, info, args.row, args.col, prefetch=args.prefetch)
    for x, y, w, h, plane, _ in stream:
        if not plane.flags.writeable or not plane.flags.c_contiguous:
            raise RuntimeError("the SDK needs contiguous writable input")
        counts.append(int(plane[0].max()))
        total += plane.nbytes
        bands += 1
        if digest is not None:
            digest.update(np.asarray([x, y, w, h], dtype="<i8").tobytes())
            digest.update(memoryview(plane).cast("B"))
            word = plane[-1, -1, -1]
            plane[-1, -1, -1] = np.bitwise_not(word)
            if plane[-1, -1, -1] == word:
                raise RuntimeError("buffer mutation failed")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(mode=args.mode, seconds=perf_counter()-start, counts=counts, bytes=total,
                codec=info["format"], direction=info["direction"], tile=None if args.cross_tile else [args.row, args.col],
                prefetch=args.prefetch, bands=bands, peak_rss_kib=rss // 1024 if sys.platform == "darwin" else rss,
                sha256=digest.hexdigest() if digest is not None else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("baseline", type=Path, nargs="?", help="archive_direct_bands.py from the baseline revision")
    p.add_argument("--cross-tile", action="store_true", help="compare both read schedules across every archived tile")
    p.add_argument("--row", type=int, default=1)
    p.add_argument("--col", type=int, default=1)
    p.add_argument("--prefetch", type=int, default=4)
    p.add_argument("--mode", choices=["baseline", "candidate"], help=argparse.SUPPRESS)
    p.add_argument("--verify", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.cross_tile == bool(a.baseline):
        p.error("choose either a saved baseline module or --cross-tile")
    if min(a.row, a.col, a.prefetch) < 0:
        p.error("tile indices and prefetch depth must be nonnegative")
    if a.mode:
        print(json.dumps(trial(a)))
        return
    expected = None
    for verify, modes in ((True, ["baseline", "candidate"]),
                          (False, ["baseline", "candidate", "candidate", "baseline"] * 2)):
        for mode in modes:
            cmd = [sys.executable, *sys.argv, "--mode", mode]
            if verify:
                cmd.append("--verify")
            row = json.loads(subprocess.check_output(cmd, text=True))
            if expected is None:
                expected = row
            if (any(row[k] != expected[k] for k in ("counts", "bytes", "bands", "codec", "direction"))
                    or (verify and row["sha256"] != expected["sha256"])):
                raise RuntimeError("buffer results differ between readers")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
