"""Scan a stored CSR once for bounded-memory PE tile sizing and optional FP64 products."""
import argparse
import json
import time
import zipfile
from pathlib import Path

import numpy as np

from prepare_direct_tiles import BinaryCSR, rss_bytes, sha256
from stream_buffers import max_words_for, row_bits_for


def ceildiv(n, d):
    return (n + d - 1) // d


class PeakCounts:
    """Track PE occupancy in one haplotype stripe at a time for all mutation tiles."""
    def __init__(self, nrow, ncol, tile_rows, tile_cols, width, height, transpose):
        self.tile_rows, self.tile_cols = tile_rows, tile_cols
        self.width, self.height = width, height
        self.r = ceildiv(tile_cols if transpose else tile_rows, height)
        self.c = ceildiv(tile_rows if transpose else tile_cols, width)
        self.mutation_pes = height if transpose else width
        self.hap_step, self.mut_step = (self.c, self.r) if transpose else (self.r, self.c)
        self.ncoltiles = ceildiv(ncol, tile_cols)
        self.tile_nnz = np.zeros((ceildiv(nrow, tile_rows), self.ncoltiles), np.int64)
        self.tile_peak = np.zeros_like(self.tile_nnz)
        self.stripe = np.zeros((self.ncoltiles, self.mutation_pes), np.int64)
        self.active = None

    def flush(self):
        if self.active is None:
            return
        row_tile = self.active[0]
        self.tile_nnz[row_tile] += self.stripe.sum(axis=1)
        np.maximum(self.tile_peak[row_tile], self.stripe.max(axis=1), out=self.tile_peak[row_tile])
        self.stripe.fill(0)
        self.active = None

    def consume(self, first, block):
        stop = first + block.shape[0]
        row = first
        while row < stop:
            row_tile, local = divmod(row, self.tile_rows)
            group = local // self.hap_step
            if self.active != (row_tile, group):
                self.flush()
                self.active = (row_tile, group)
            end = min(stop, (row_tile + 1) * self.tile_rows,
                      row_tile * self.tile_rows + (group + 1) * self.hap_step)
            begin_i, end_i = block.indptr[[row - first, end - first]]
            cols = block.indices[begin_i:end_i].astype(np.int64, copy=False)
            bins = (cols // self.tile_cols) * self.mutation_pes + (cols % self.tile_cols) // self.mut_step
            self.stripe += np.bincount(bins, minlength=self.stripe.size).reshape(self.stripe.shape)
            row = end

    def report(self):
        self.flush()
        rb = row_bits_for(self.r)
        peak = int(self.tile_peak.max())
        result = {"rows_per_PE": self.r, "cols_per_PE": self.c, "row_bits": rb,
                  "max_nnz_per_PE": peak, "tile_nnz": self.tile_nnz.tolist(),
                  "tile_max_nnz_per_PE": self.tile_peak.tolist()}
        if rb > 15 or self.c > 32767:
            result["compile_blocker"] = "row field or signed 16-bit column extent exceeded"
            return result
        max_words = max_words_for(peak, self.c, rb)
        combined = 4 * (max_words + 1 + self.r)
        words_per_row = (max_words + 1) * self.width
        rows_per_call = ((1 << 31) - 1) // words_per_row
        result.update(max_words=max_words, matrix_and_output_bytes_per_PE=combined,
                      padded_matrix_bytes_per_tile=4 * words_per_row * self.height,
                      matrix_load_min_bands=ceildiv(self.height, rows_per_call) if rows_per_call else None)
        if combined >= 48 * 1024 or max_words + 1 > 32767 or not rows_per_call:
            result["compile_blocker"] = "device storage or SDK integer bound exceeded"
        return result


def make_inputs(path, length, seed):
    """Store signed/zero/signed weights exactly as replayed by every implementation."""
    rng = np.random.Generator(np.random.PCG64(seed))
    inputs = np.lib.format.open_memmap(path, mode="w+", dtype=np.int8, shape=(3, length))
    inputs[0] = rng.integers(-3, 4, size=length, dtype=np.int8)
    inputs[1] = 0
    inputs[2] = rng.integers(-3, 4, size=length, dtype=np.int8)
    inputs.flush()


class Reference:
    def __init__(self, vectors, n_in, n_out, transpose):
        self.path = vectors
        self.transposed = transpose
        self.v = np.load(vectors, mmap_mode="r", allow_pickle=False)
        if (self.v.ndim not in (1, 2) or self.v.shape[-1] != n_in or self.v.dtype.kind not in "fiu"
                or not np.isfinite(self.v).all()):
            raise ValueError(f"{vectors} must contain finite numeric vectors with length {n_in}")
        self.inputs = np.atleast_2d(self.v)
        self.nonzero_indices = [i for i, v in enumerate(self.inputs) if np.any(v)]
        self.output = np.zeros((self.inputs.shape[0], n_out), np.float64)

    def consume(self, first, block):
        stop = first + block.shape[0]
        if self.transposed:
            counts = np.diff(block.indptr)
            for i in self.nonzero_indices:
                weights = np.repeat(self.inputs[i, first:stop], counts)
                if len(weights) >= len(self.output[i]) // 16:
                    # Histogram in C when the cost of a dense scratch vector is
                    # amortized by a sufficiently large input slab.
                    active = int(block.indices.max(initial=-1)) + 1
                    self.output[i, :active] += np.bincount(block.indices, weights)
                else:
                    np.add.at(self.output[i], block.indices, weights)
        else:
            nonempty = np.diff(block.indptr) != 0
            starts = block.indptr[:-1][nonempty]
            if len(starts):
                for i in self.nonzero_indices:
                    # Gather a bounded block. Accumulate in FP64 without upcasting the full input repeatedly.
                    self.output[i, first:stop][nonempty] = np.add.reduceat(
                        self.inputs[i, block.indices], starts, dtype=np.float64)

    def save(self, dest):
        np.save(dest, self.output[0] if self.v.ndim == 1 else self.output)
        return {"input": str(self.path), "input_sha256": sha256(self.path),
                "output": dest.name, "output_sha256": sha256(dest), "dtype": "float64"}


def scan(args):
    if min(args.width, args.height, args.tile_rows, args.tile_cols, args.block_entries) <= 0:
        raise ValueError("grid, tile shape and block size must be positive")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        raise ValueError("output directory must be empty or new")
    args.out.mkdir(exist_ok=True, parents=True)
    started = time.monotonic()
    with args.source.open("rb") as raw, zipfile.ZipFile(raw) as archive:
        source = BinaryCSR(raw, archive)
        nrow, ncol = source.shape
        stop = args.scan_rows if args.scan_rows is not None else nrow
        if not 0 < stop <= nrow:
            raise ValueError("--scan-rows must be within the input")
        trackers, references = {}, {}
        for direction, transpose, vectors in (("gv", False, args.gv_input), ("gtw", True, args.gtw_input)):
            trackers[direction] = PeakCounts(stop, ncol, args.tile_rows, args.tile_cols,
                                            args.width, args.height, transpose)
            if args.generate_inputs in (direction, "both"):
                if vectors:
                    raise ValueError(f"conflict between --generate-inputs and supplied {direction} weights")
                vectors = args.out / (direction + "_inputs.npy")
                make_inputs(vectors, stop if transpose else ncol, args.seed + int(transpose))
            if vectors:
                references[direction] = Reference(vectors, (stop if transpose else ncol),
                                                  (ncol if transpose else stop), transpose)
        last_report = started
        for first, block in source.blocks(0, stop, args.block_entries):
            for tracker in trackers.values():
                tracker.consume(first, block)
            for reference in references.values():
                reference.consume(first, block)
            now = time.monotonic()
            if now - last_report >= 60:
                print(f"checked rows {first + block.shape[0]}/{stop}, elapsed {now-started:.1f}s", flush=True)
                last_report = now
        nnz = int(source.indptr[stop])
        report = {"source": str(args.source.resolve()), "source_shape": source.shape,
                  "source_member_crc32": source.source_member_crc32,
                  "rows_scanned": stop, "cols_scanned": ncol, "observed_nnz": nnz,
                  "complete": stop == nrow, "source_bytes_read": source.bytes_read,
                  "generated_inputs": args.generate_inputs, "input_seed_gv": args.seed,
                  "input_seed_gtw": args.seed + 1, "tile_shape": [args.tile_rows, args.tile_cols], "grid_WH": [args.width, args.height]}
        for direction, tracker in trackers.items():
            report[direction] = tracker.report()
            if tracker.tile_nnz.sum() != nnz:
                raise RuntimeError(f"{direction}: missing or double counted source entries")
            if direction in references:
                report[direction]["reference"] = references[direction].save(args.out / (direction + "_fp64.npy"))
        report.update(elapsed_s=time.monotonic() - started, peak_rss_bytes=rss_bytes())
    target = args.out / "scan.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{target}: {stop} rows, {nnz} nonzeros, {report['elapsed_s']:.2f}s, peak RSS {rss_bytes()} bytes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--width", type=int, required=True, help="PE columns")
    ap.add_argument("--height", type=int, required=True, help="PE rows")
    ap.add_argument("--tile-rows", type=int, required=True, help="haplotype dimension of a tile")
    ap.add_argument("--tile-cols", type=int, required=True, help="mutation dimension of a tile")
    ap.add_argument("--block-entries", type=int, default=2_000_000)
    ap.add_argument("--scan-rows", type=int, help="calibration prefix; reported as partial when smaller than source")
    ap.add_argument("--generate-inputs", choices=("gv", "gtw", "both"),
                    help="create reproducible signed/zero/signed int8 input rows and FP64 outputs")
    ap.add_argument("--seed", type=int, default=20261122, help="PCG64 seed for generated corpus")
    ap.add_argument("--gv-input", type=Path, help="optional (.npy) mutation weights, shape (mutations,) or (vectors,mutations)")
    ap.add_argument("--gtw-input", type=Path, help="optional (.npy) haplotype weights, shape (scanned rows,) or (vectors,scanned rows)")
    scan(ap.parse_args())
