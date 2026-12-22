"""Measure a two-tile genotype product in one packed SpMV runtime.

The two input CSR files contain adjacent mutation columns for the same haplotypes.
Each product replaces the resident matrix twice. Only the initial product arms
the kernel. Timed samples include matrix upload/landing, vector slicing and
padding, stream calls, readback and global assembly. Host packing, reference
checks and runtime startup are measured or reported outside that interval.
"""
import argparse
import json
import shutil
import resource
import time

import numpy as np
from scipy import sparse
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder
from stream_buffers import build_buffers, pack_buffers, x_band_groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="out")
    parser.add_argument("--cmaddr")
    parser.add_argument("--direction", choices=["gv", "gtw"], required=True)
    parser.add_argument("--tiles", nargs=2, required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--probe-source", help="Check if the worker can read a known source in place")
    args = parser.parse_args()
    if args.probe_source:
        try:
            with open(args.probe_source, "rb") as f:
                accessible = f.read(4) == b"PK\x03\x04"
        except OSError as error:
            accessible = str(error)
        print("PILOT_WORKER", json.dumps(dict(source_readable=accessible,
              available_disk_bytes=shutil.disk_usage(".").free)), flush=True)
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    clock = time.perf_counter
    started = clock()
    with open(args.name + "/out.json") as f:
        par = json.load(f)["params"]
    W, H, R, C, cap, words, bits = (int(par[k]) for k in
        ("W", "H", "rows_per_PE", "cols_per_PE", "max_nnz", "max_words", "row_bits"))
    groups = x_band_groups(W, H, int(par["x_bands"]))
    if W * H * (words + 1) >= 2**31:
        raise ValueError("pilot matrix requires multiple upload bands")
    transpose = args.direction == "gtw"
    with np.load(args.reference, allow_pickle=False) as data:
        vectors = data["w" if transpose else "v"].astype(np.float32)
        expected = data[args.direction]
        labels = data["labels"].tolist()
    if len(labels) != len(vectors) or len(labels) != len(expected):
        raise ValueError("reference vectors and case labels differ")

    packed = []
    tiles = []
    for path in args.tiles:
        t = clock()
        matrix = sparse.load_npz(path).tocsr()
        if transpose:
            matrix = matrix.T.tocsr()
        if (matrix.shape[0] > H * R or matrix.shape[1] > W * C
                or not np.all(matrix.data == 1)):
            raise ValueError("tile dimensions or binary data do not match this build")
        row, col, count = build_buffers(matrix.indptr, matrix.indices, matrix.nnz,
                                        W, H, R, C, cap)
        buf, entries, _ = pack_buffers(row, col, count, W, H, cap, bits, words)
        if entries.max() >= 2**16:
            raise ValueError("packed cursor exceeds device capacity")
        packed.append((buf, entries))
        tiles.append(matrix)
        print("PILOT_PACK", path, matrix.shape, matrix.nnz, "seconds", clock()-t,
              "matrix_bytes", buf.nbytes, flush=True)
        del row, col
    widths = [m.shape[0 if transpose else 1] for m in tiles]
    cuts = np.cumsum([0] + widths)
    haps = tiles[0].shape[1 if transpose else 0]
    if any(m.shape[1 if transpose else 0] != haps for m in tiles):
        raise ValueError("haplotype dimensions differ")
    if vectors.shape[1] != (haps if transpose else cuts[-1]):
        raise ValueError("incorrect input dimension")
    if expected.shape != (len(labels), cuts[-1] if transpose else haps):
        raise ValueError("incorrect reference output shape")
    x = np.zeros(W*C, np.float32)
    y = np.zeros(H*R, np.float32)
    landed = np.zeros(W*H, np.uint32)
    copy = dict(data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.COL_MAJOR,
                streaming=False, nonblock=False)
    stream = dict(data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.ROW_MAJOR,
                  streaming=True)
    h2d = int(par["MEMCPYH2D_DATA_1_ID"])
    d2h = int(par["MEMCPYD2H_DATA_1_ID"])
    runner = SdkRuntime(args.name, cmaddr=args.cmaddr, suppress_simfab_trace=True)
    runner.load()
    runner.run()
    a_id = runner.get_id("a_words")
    times = []
    try:
        for i in range(1 + args.rounds * len(labels)):
            # Use case 0 to warm up, then cycle through every reference vector.
            case = max(0, i-1) % len(labels)
            start = clock()
            out = np.zeros(expected.shape[1], np.float32)
            stages = []
            for j, (buf, entries) in enumerate(packed):
                t = clock()
                runner.memcpy_h2d(a_id, buf, 0, 0, W, H, words+1, **copy)
                runner.memcpy_d2h(landed, a_id, 0, 0, W, H, 1, **copy)
                t_load = clock()
                if not np.array_equal(landed, entries):
                    raise RuntimeError("tile landing count mismatch")
                if i == j == 0:
                    runner.launch("arm", nonblock=False)
                region = slice(cuts[j], cuts[j+1])
                v = vectors[case] if transpose else vectors[case, region]
                x[:len(v)] = v
                x[len(v):] = 0
                for lo, hi, row in groups:
                    runner.memcpy_h2d(h2d, x[lo*C:hi*C], lo, row, hi-lo, 1, C,
                                      nonblock=True, **stream)
                t_issued = clock()
                runner.memcpy_d2h(y, d2h, W-1, 0, 1, H, R, nonblock=False, **stream)
                t_read = clock()
                if transpose:
                    out[region] = y[:widths[j]]
                else:
                    out += y[:haps]
                stages.append([t_load-t, t_issued-t_load, t_read-t_issued, clock()-t_read])
            elapsed = clock()-start
            # Pilot signed-integer reference cases are bounded and exactly representable.
            if not np.array_equal(out, expected[case]):
                raise RuntimeError(f"{labels[case]} mismatch, max error "
                                   f"{np.max(np.abs(out-expected[case]))}")
            if i > 0:
                times.append(elapsed)
            print("PILOT_PRODUCT", json.dumps(dict(index=i, label=labels[case], seconds=elapsed,
                  stage_seconds=stages, correct=True)), flush=True)
    finally:
        runner.stop()
    print("RESULT_TILE_PILOT", json.dumps(dict(direction=args.direction, samples=len(times),
          median_ms=float(np.median(times)*1000), p95_ms=float(np.percentile(times,95)*1000),
          worker_seconds=clock()-started, worker_peak_rss_kib=resource.getrusage(
              resource.RUSAGE_SELF).ru_maxrss, verified=True)), flush=True)


if __name__ == "__main__":
    main()
