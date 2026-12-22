"""Build CS-3 packed word planes one transferable rectangle at a time.

Input is a ZIP_STORED binary CSR or a staged CSR manifest. All coordinates are
zero-based indices in the original haplotype-by-mutation matrix. The same built
W/H/R/C/cap applies to every tile, including short edge tiles.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import islice
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy import sparse

from prepare_direct_tiles import BinaryCSR, rss_bytes, sha256
from stream_buffers import gap_max, max_words_for, row_bits_for


def ceildiv(n, d):
    return (n + d - 1) // d


def map_bands(read, items, prefetch):
    """Yield ordered results with at most prefetch extra bands in flight."""
    items = iter(items)
    if prefetch == 0:
        yield from map(read, items)
        return
    with ThreadPoolExecutor(max_workers=prefetch) as pool:
        pending = deque(pool.submit(read, band) for band in islice(items, prefetch))
        while pending:
            band = pending.popleft().result()
            nxt = next(items, None)
            if nxt is not None:
                pending.append(pool.submit(read, nxt))
            yield band


@contextmanager
def open_source(path, manifest=None):
    if Path(path).suffix == ".json":
        from stage_binary_csr import StagedBinaryCSR
        yield StagedBinaryCSR(path, manifest=manifest)
    else:
        with open(path, "rb") as raw, zipfile.ZipFile(raw) as archive:
            yield BinaryCSR(raw, archive)


@dataclass(frozen=True)
class Geometry:
    width: int
    height: int
    r: int
    c: int
    bits: int
    words: int
    max_nnz: int

    def validate(self):
        if min(self.width, self.height, self.r, self.c, self.words, self.max_nnz) <= 0:
            raise ValueError("positive fabric extents and capacities required")
        if (self.r >= 1 << self.bits or not 1 <= self.bits <= 15 or self.c > 32767
                or self.words + 1 > 32767 or (self.words + 1 + self.r) * 4 >= 48 * 1024):
            raise ValueError("unsupported device allocation or encoding geometry")


def _encode_cells(target, pe, rows, cols, g):
    """Encode neighbours ordered by cell, column and row into the supplied word planes."""
    if not len(cols):
        return
    npe = target.shape[1]
    nnz = np.bincount(pe, minlength=npe)
    if nnz.max() > g.max_nnz:
        raise ValueError(f"PE has {nnz.max()} nonzeros, build allows {g.max_nnz}")
    gaps = cols.copy()
    gaps[1:] -= np.where(pe[1:] == pe[:-1], cols[:-1], 0)
    if gaps.min() < 0:
        raise ValueError("non-monotonic device columns")
    max_gap = gap_max(g.bits)
    escapes = np.maximum(gaps - 1, 0) // max_gap
    counts = nnz + np.bincount(pe, weights=escapes, minlength=npe).astype(np.int64)
    if counts.max() > min(2 * g.words, 65535):
        raise ValueError(f"packed count {counts.max()} exceeds the build")
    target[0] = counts
    positions = np.arange(len(cols), dtype=np.int64) + escapes.cumsum(dtype=np.int64)
    escape_word = (max_gap << g.bits) | ((1 << g.bits) - 1)
    stream = np.full(int(counts.sum()), escape_word, dtype=np.uint16)
    stream[positions] = ((gaps - escapes * max_gap) << g.bits) | rows
    # Within each parity the output addresses are unique. Clear-padded target is caller-owned.
    cells = np.repeat(np.arange(npe, dtype=np.int32), counts)
    slots = np.arange(len(stream), dtype=np.int64) - np.repeat(counts.cumsum() - counts, counts)
    odd = slots % 2 == 1
    word = 1 + slots // 2
    target[word[~odd], cells[~odd]] = stream[~odd]
    target[word[odd], cells[odd]] |= stream[odd].astype(np.uint32) << 16


def _pack_strip(csr, target, transpose, g, budget):
    """Handle a source haplotype strip while retaining only a small group of PE encodings."""
    column_data = csr.tocsc()
    offsets, hap_ids = column_data.indptr, column_data.indices
    mut_step = g.r if transpose else g.c
    nmut = csr.shape[1]
    cell_edges = np.minimum(np.arange(ceildiv(nmut, mut_step) + 1, dtype=np.int64) * mut_step, nmut)
    starts = offsets[cell_edges].astype(np.int64)
    cell = 0
    while cell < len(cell_edges) - 1:
        end = max(cell + 1, int(np.searchsorted(starts, starts[cell] + budget, side="right") - 1))
        lo, hi = cell_edges[[cell, end]]
        hap = hap_ids[starts[cell]:starts[end]].astype(np.int32, copy=False)
        mut = np.repeat(np.arange(hi - lo, dtype=np.int32), np.diff(offsets[lo:hi + 1]))
        pe, mut = np.divmod(mut, mut_step)
        if transpose:
            # Original column order breaks ties between identical device input columns.
            order = np.argsort(pe.astype(np.int64) * g.c + hap, kind="stable")
            _encode_cells(target[:, cell:end], pe[order], mut[order], hap[order], g)
        else:
            _encode_cells(target[:, cell:end], pe, hap, mut, g)
        cell = end


def _tile_strip(source, start, stop, first_col, end_col, budget):
    if hasattr(source, "blocks_window"):
        slices = [block for _, block in source.blocks_window(start, stop, first_col, end_col, budget)]
        return slices[0] if len(slices) == 1 else sparse.vstack(slices, format="csr")
    slices = []
    for _, block in source.blocks(start, stop, budget):
        if first_col == 0 and end_col == source.shape[1]:
            slices.append(block)
        else:
            slices.append(block[:, first_col:end_col])
    return slices[0] if len(slices) == 1 else sparse.vstack(slices, format="csr")


def packed_bands(source, row_start, row_stop, col_start, col_stop, direction, geometry,
                 band_bytes=64 * 2**20, block_entries=2_000_000, prefetch=0, encoder=None):
    """Yield (x0, y0, Wroi, Hroi, planes, nnz) in the SDK's copy COL_MAJOR order.

    Planes has shape (max_words+1, Wroi, Hroi) and dtype uint32. For direct Gv
    the strips advance in PE y. For transpose they advance in PE x. An edge
    tile includes zero counts for every trailing PE in the compiled rectangle.
    """
    g = geometry
    g.validate()
    if direction not in ("gv", "gtw"):
        raise ValueError(direction)
    transpose = direction == "gtw"
    nr, nc = row_stop - row_start, col_stop - col_start
    cover = getattr(source, "coverage", (0, source.shape[0]))
    if not (cover[0] <= row_start < row_stop <= cover[1]
            and 0 <= col_start < col_stop <= source.shape[1]):
        raise ValueError("tile outside staged/source coordinate range")
    nrows, ncols = (nc, nr) if transpose else (nr, nc)
    if nrows > g.height * g.r or ncols > g.width * g.c:
        raise ValueError("tile exceeds compiled dimensions")
    strips = g.width if transpose else g.height
    orthogonal = g.height if transpose else g.width
    hap_per_strip = g.c if transpose else g.r
    strip_bytes = orthogonal * (g.words + 1) * 4
    max_band = min((2**31 - 1) * 4, band_bytes) // strip_bytes
    if max_band < 1 or block_entries < 1:
        raise ValueError(f"band needs >= {strip_bytes} bytes and positive block_entries")
    if prefetch and not hasattr(source, "blocks_window"):
        raise ValueError("threaded packing requires a staged CSR source")

    format_strip = encoder or _pack_strip

    def build_band(start):
        last = min(strips, start + max_band)
        x0, y0, width, height = ((start, 0, last - start, g.height) if transpose
                                 else (0, start, g.width, last - start))
        planes = np.zeros((g.words + 1, width, height), dtype=np.uint32)
        band_nnz = 0
        for stripe in range(start, last):
            first = row_start + stripe * hap_per_strip
            if first >= row_stop:
                break
            stop = min(row_stop, first + hap_per_strip)
            tile = _tile_strip(source, first, stop, col_start, col_stop, block_entries)
            target = planes[:, stripe - start, :] if transpose else planes[:, :, stripe - start]
            format_strip(tile, target, transpose, g, block_entries)
            band_nnz += tile.nnz
        return x0, y0, width, height, planes, band_nnz

    yield from map_bands(build_band, range(0, strips, max_band), prefetch)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--direction", choices=("gv", "gtw"), required=True)
    for name in ("rows", "cols", "width", "height", "tile-rows", "tile-cols", "max-nnz"):
        p.add_argument("--" + name, type=int, required=True)
    p.add_argument("--row-start", type=int, default=0)
    p.add_argument("--col-start", type=int, default=0)
    p.add_argument("--row-bits", type=int)
    p.add_argument("--max-words", type=int)
    p.add_argument("--band-mib", type=float, default=64)
    p.add_argument("--block-entries", type=int, default=2_000_000)
    p.add_argument("--compress", action="store_true", help="write one deflated NPZ per band; default raw NPY")
    args = p.parse_args()
    if not (0 < args.rows <= args.tile_rows and 0 < args.cols <= args.tile_cols
            and min(args.width, args.height, args.max_nnz) > 0):
        p.error("tile extents and compile dimensions must be positive and consistent")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        p.error("choose an empty or new output directory")
    args.out.mkdir(exist_ok=True, parents=True)
    gr, gc = (args.tile_cols, args.tile_rows) if args.direction == "gtw" else (args.tile_rows, args.tile_cols)
    r, c = ceildiv(gr, args.height), ceildiv(gc, args.width)
    bits = args.row_bits if args.row_bits is not None else row_bits_for(r)
    if not 1 <= bits <= 15:
        p.error("unsupported row bits")
    words = args.max_words if args.max_words is not None else max_words_for(args.max_nnz, c, bits)
    g = Geometry(args.width, args.height, r, c, bits, words, args.max_nnz)
    start = time.monotonic()
    result = {"source": str(args.source.resolve()), "direction": args.direction,
              "row_range": [args.row_start, args.row_start + args.rows],
              "col_range": [args.col_start, args.col_start + args.cols], "geometry": vars(g),
              "bands": [], "matrix_nnz": 0, "staged_bytes": 0, "matrix_upload_bytes": 0}
    with open_source(args.source) as source:
        result["source_shape"] = source.shape
        previous = time.monotonic()
        for k, (x, y, w, h, planes, nnz) in enumerate(packed_bands(
                source, *result["row_range"], *result["col_range"], args.direction, g,
                int(args.band_mib * 2**20), args.block_entries)):
            ready = time.monotonic()
            name = f"band_{k:04d}" + (".npz" if args.compress else ".npy")
            dest = args.out / name
            if args.compress:
                np.savez_compressed(dest, a_words=planes)
            else:
                np.save(dest, planes, allow_pickle=False)
            size = dest.stat().st_size
            result["bands"].append({"file": name, "sha256": sha256(dest), "x0": x, "y0": y,
                                    "width": w, "height": h, "stored_bytes": size, "nnz": nnz,
                                    "pack_s": ready - previous, "write_hash_s": time.monotonic() - ready})
            result["matrix_nnz"] += nnz
            result["staged_bytes"] += size
            result["matrix_upload_bytes"] += planes.nbytes
            previous = time.monotonic()
        if hasattr(source, "bytes_read"):
            result["source_payload_bytes_read"] = source.bytes_read
    result.update(elapsed_s=time.monotonic() - start, peak_rss_bytes=rss_bytes())
    (args.out / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PACKED_TILE", json.dumps({k: v for k, v in result.items() if k != "bands"}), flush=True)


if __name__ == "__main__":
    main()
