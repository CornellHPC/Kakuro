"""Scan independent haplotype tiles concurrently and assemble exact references."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np

from prepare_direct_tiles import BinaryCSR, rss_bytes, sha256
from scan_direct_csr import PeakCounts, Reference


def scan_tile(bounds, config, temporary):
    index, first, stop = bounds
    src, v, w, geometry, block_entries = config
    start = time.monotonic()
    tile_rows, tile_cols, width, height = geometry
    with src.open("rb") as f, zipfile.ZipFile(f) as archive:
        csr = BinaryCSR(f, archive)
        rows, cols = csr.shape
        counts = [PeakCounts(stop-first, cols, tile_rows, tile_cols, width, height, transpose)
                  for transpose in (False, True)]
        forward = Reference(v, cols, stop-first, False)
        transpose = Reference(w, rows, cols, True)
        transpose.inputs = transpose.inputs[:, first:stop]
        last_report = start
        for row, block in csr.blocks(first, stop, block_entries):
            for result in [*counts, forward, transpose]:
                result.consume(row-first, block)
            now = time.monotonic()
            if now-last_report >= 60:
                print(f"tile={index} haplotypes={row+block.shape[0]-first}/{stop-first} "
                      f"elapsed_s={now-start:.1f}", flush=True)
                last_report = now

    for count in counts:
        count.flush()
    nnz = int(csr.indptr[stop]-csr.indptr[first])
    if any(count.tile_nnz.sum() != nnz for count in counts):
        raise ValueError(f"invalid nonzero count in haplotype tile {index}")
    paths = [temporary / f"{index}_{d}.npy" for d in ("gv", "gtw")]
    for path, reference in zip(paths, (forward, transpose)):
        np.save(path, reference.output)
    return dict(bounds=bounds, paths=paths, nnz=nnz,
                counts=[(x.tile_nnz, x.tile_peak) for x in counts],
                source_bytes_read=csr.bytes_read, peak_rss_bytes=rss_bytes())


def scan(a):
    started = time.monotonic()
    with a.source.open("rb") as f, zipfile.ZipFile(f) as archive:
        csr = BinaryCSR(f, archive)
        rows, cols = csr.shape
        crc = csr.source_member_crc32
    files = (a.gv_input, a.gtw_input)
    vectors = [np.load(path, mmap_mode="r", allow_pickle=False) for path in files]
    if any(v.ndim != 2 or v.shape[1] != size or v.dtype != np.int8 or not len(v)
           for v, size in zip(vectors, (cols, rows))):
        raise ValueError("inputs must contain signed int8 vectors across the full dimensions")
    if max(rows, cols) * 128 > 2**53:
        raise ValueError("layout exceeds the FP64 exact integer accumulation bound")
    a.out.mkdir()
    geometry = a.tile_rows, a.tile_cols, a.width, a.height
    bounds = [(i, r, min(r+a.tile_rows, rows)) for i, r in enumerate(range(0, rows, a.tile_rows))]
    totals = [PeakCounts(rows, cols, *geometry, tr) for tr in (False, True)]
    names = [a.out / f"{name}_fp64.npy" for name in ("gv", "gtw")]
    out = [np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=(len(v), n))
           for path, v, n in zip(names, vectors, (rows, cols))]
    out[1].fill(0)
    reads = n_entries = max_worker_rss = 0
    config = (a.source, *files, geometry, a.block_entries)
    with tempfile.TemporaryDirectory(dir=a.out, prefix="partials.") as temporary:
        with ProcessPoolExecutor(max_workers=min(a.workers, len(bounds))) as pool:
            for result in pool.map(scan_tile, bounds, repeat(config), repeat(Path(temporary))):
                index, first, stop = result["bounds"]
                p, q = (np.load(path, mmap_mode="r", allow_pickle=False) for path in result["paths"])
                out[0][:, first:stop] = p
                out[1] += q
                for total, (nnz, peak) in zip(totals, result["counts"]):
                    total.tile_nnz[index] = nnz[0]
                    total.tile_peak[index] = peak[0]
                del p, q
                for path in result["paths"]:
                    path.unlink()
                reads += result["source_bytes_read"]
                n_entries += result["nnz"]
                max_worker_rss = max(max_worker_rss, result["peak_rss_bytes"])
                print(f"merged_tile={index} cumulative_nnz={n_entries}", flush=True)
    for x in out:
        x.flush()
    if n_entries != csr.nnz or any(t.tile_nnz.sum() != csr.nnz for t in totals):
        raise ValueError("incomplete full-chromosome scan")
    meta = dict(source=str(a.source.resolve()), source_shape=[rows, cols], source_member_crc32=crc,
                rows_scanned=rows, cols_scanned=cols, observed_nnz=n_entries, complete=True,
                source_bytes_read=reads, tile_shape=[a.tile_rows, a.tile_cols],
                grid_WH=[a.width, a.height], workers=min(a.workers, len(bounds)),
                max_worker_rss_bytes=max_worker_rss)
    for d, t, path, result in zip(("gv", "gtw"), totals, files, names):
        meta[d] = t.report()
        meta[d]["reference"] = dict(input=str(path.resolve()), input_sha256=sha256(path),
                                    output=result.name, output_sha256=sha256(result), dtype="float64")
    meta.update(elapsed_s=time.monotonic()-started, peak_rss_bytes=rss_bytes())
    pending = a.out / "scan.tmp"
    pending.write_text(json.dumps(meta, indent=2) + "\n")
    pending.rename(a.out / "scan.json")
    print(f"{a.out}: exact scan of {n_entries:,} entries, {meta['elapsed_s']:.2f} s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    for name in ("width", "height", "tile-rows", "tile-cols"):
        p.add_argument("--" + name, type=int, required=True)
    p.add_argument("--block-entries", type=int, default=4_000_000)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    p.add_argument("--gv-input", type=Path, required=True)
    p.add_argument("--gtw-input", type=Path, required=True)
    args = p.parse_args()
    if min(args.width, args.height, args.tile_rows, args.tile_cols, args.block_entries) <= 0:
        p.error("grid, tile shape and block size must be positive")
    scan(args)
