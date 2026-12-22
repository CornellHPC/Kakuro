"""Losslessly stage contiguous rows of a binary CSR for an SDK worker.

Each independently decodable block stores row lengths, one byte per sorted
column gap and uint32 excesses for gaps >= 255, then compresses with zlib.
A small JSON index locates each block in one of the capped-size part files.
"""
import argparse
import bisect
import hashlib
import json
from threading import local
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np
from scipy import sparse

from prepare_direct_tiles import BinaryCSR, rss_bytes


def encode(block, level):
    counts = np.diff(block.indptr).astype("<u4")
    cols = block.indices
    gaps = np.empty(len(cols), dtype=np.uint32)
    if len(cols):
        np.subtract(cols[1:], cols[:-1], out=gaps[1:], casting="unsafe")
        starts = block.indptr[:-1][counts != 0]
        gaps[starts] = cols[starts]
    bytes8 = np.minimum(gaps, 255).astype(np.uint8)
    large = (gaps[gaps >= 255] - 255).astype("<u4")
    codec = zlib.compressobj(level)
    return b"".join([codec.compress(counts), codec.compress(bytes8), codec.compress(large), codec.flush()])


def decode(data, rows, cols, nnz, index_decoder=None):
    raw = zlib.decompress(data)
    begin = rows * 4
    if len(raw) < begin + nnz:
        raise ValueError("Truncated encoded block")
    lengths = np.frombuffer(raw, dtype="<u4", count=rows)
    ptr = np.zeros(rows + 1, dtype=np.int64)
    np.cumsum(lengths, dtype=np.int64, out=ptr[1:])
    if ptr[-1] != nnz:
        raise ValueError("Encoded block row-count sum differs from index")
    gaps = np.frombuffer(raw, dtype=np.uint8, offset=begin, count=nnz)
    excess = np.frombuffer(raw, dtype="<u4", offset=begin + nnz)
    if index_decoder is not None and max(rows, cols, nnz) <= 2**31 - 1:
        indices = index_decoder(ptr, gaps, excess, cols)
        return sparse.csr_matrix((np.ones(nnz, dtype=np.uint8), indices, ptr), shape=(rows, cols))
    gaps = gaps.astype(np.int64)
    mask = gaps == 255
    if mask.sum() != len(excess):
        raise ValueError("Encoded block excess count differs from escapes")
    gaps[mask] += excess
    if nnz:
        # Restart the prefix sum at each nonempty row with one subtraction.
        prefix = np.cumsum(gaps, dtype=np.int64)
        starts = ptr[:-1][lengths != 0]
        offsets = prefix[starts] - gaps[starts]
        prefix -= np.repeat(offsets, lengths[lengths != 0])
        if np.any(prefix >= cols):
            raise ValueError("Reconstructed column outside matrix")
        indices = prefix.astype(np.int32 if cols <= 2**31-1 else np.int64)
    else:
        indices = np.empty(0, dtype=np.int32)
    return sparse.csr_matrix((np.ones(nnz, dtype=np.uint8), indices, ptr), shape=(rows, cols))


def column_shards(slab, extent):
    """Partition sorted CSR rows into column windows without sorting or rescanning values."""
    rows, cols = slab.shape
    edges = np.minimum(np.arange((cols + extent - 1) // extent + 1, dtype=np.int64)*extent, cols)
    pointers = np.empty((rows, len(edges)), dtype=np.int64)
    for i, (first, last) in enumerate(zip(slab.indptr[:-1], slab.indptr[1:])):
        pointers[i] = first + np.searchsorted(slab.indices[first:last], edges)
    for shard, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        start = pointers[:, shard]
        lengths = pointers[:, shard + 1] - start
        indptr = np.r_[0, lengths.cumsum()]
        positions = np.repeat(start - indptr[:-1], lengths) + np.arange(indptr[-1])
        indices = slab.indices[positions] - lo
        yield shard, sparse.csr_matrix(
            (np.ones(len(indices), dtype=np.uint8), indices, indptr), shape=(rows, hi-lo))


class StagedBinaryCSR:
    def __init__(self, manifest_path, index_decoder=None, *, manifest=None):
        self.index_decoder = index_decoder
        self.path = Path(manifest_path)
        info = json.loads(self.path.read_text()) if manifest is None else manifest
        if info["format"] not in ("binary-csr-gaps-v1", "binary-csr-column-shards-v1"):
            raise ValueError("Unsupported staged matrix")
        self.shape = tuple(info["source_shape"])
        self.source_member_crc32 = info.get("source_member_crc32")
        self.nnz = info["source_nnz"]
        self.coverage = tuple(info["coverage"])
        self.shard_width = info.get("shard_width") or self.shape[1]
        shards = (self.shape[1] + self.shard_width - 1) // self.shard_width
        self.records = [[] for _ in range(shards)]
        for record in info["blocks"]:
            self.records[record.get("shard", 0)].append(record)
        self.ends = []
        for records in self.records:
            pos = self.coverage[0]
            for record in records:
                if record["start"] != pos or record["stop"] <= pos:
                    raise ValueError("Incomplete row index")
                pos = record["stop"]
            if pos != self.coverage[1]:
                raise ValueError("Index differs from declared coverage")
            self.ends.append([r["stop"] for r in records])
        self.cache = local()

    def _decode_record(self, shard, index, cols):
        key = (shard, index)
        if key != getattr(self.cache, "key", None):
            record = self.records[shard][index]
            with (self.path.parent / record["file"]).open("rb") as f:
                f.seek(record["offset"])
                data = f.read(record["bytes"])
            if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
                raise ValueError(f"Compressed block integrity failure at row {record['start']}")
            self.cache.block = decode(data, record["stop"]-record["start"], cols, record["nnz"], self.index_decoder)
            self.cache.key = key
        return self.cache.block

    def blocks_window(self, start, stop, col_start, col_stop, max_entries=2_000_000):
        if not (0 <= col_start < col_stop <= self.shape[1]):
            raise ValueError("Invalid column window")
        shard = col_start // self.shard_width
        offset = shard * self.shard_width
        end_col = min(offset + self.shard_width, self.shape[1])
        if col_stop > end_col:
            raise ValueError("Column window crosses staged shard boundary")
        if not self.coverage[0] <= start <= stop <= self.coverage[1] or max_entries <= 0:
            raise ValueError("Invalid row window or max_entries")
        i = bisect.bisect_right(self.ends[shard], start)
        records = self.records[shard]
        while i < len(records) and records[i]["start"] < stop:
            r = records[i]
            slab = self._decode_record(shard, i, end_col-offset)
            first = max(0, start-r["start"])
            bound = min(slab.shape[0], stop-r["start"])
            while first < bound:
                last = min(bound, max(first + 1, int(np.searchsorted(
                    slab.indptr, int(slab.indptr[first])+max_entries, side="right"))-1))
                portion = slab if first == 0 and last == slab.shape[0] else slab[first:last]
                if (col_start, col_stop) != (offset, end_col):
                    portion = portion[:, col_start-offset:col_stop-offset]
                yield r["start"] + first, portion
                first = last
            i += 1

    def blocks(self, start, stop, max_entries=2_000_000):
        yield from self.blocks_window(start, stop, 0, self.shape[1], max_entries)


def existing_frames(parts):
    """Read complete concatenated zlib frames without changing part files."""
    for path in parts:
        with path.open("rb") as f:
            while True:
                offset = f.tell()
                chunk = f.read(64 * 1024)
                if not chunk:
                    break
                codec = zlib.decompressobj()
                payload = []
                while True:
                    if not chunk:
                        raise ValueError(f"Truncated frame in {path.name} at byte {offset}")
                    codec.decompress(chunk)
                    if codec.eof:
                        tail = len(codec.unused_data)
                        payload.append(chunk[:len(chunk) - tail])
                        f.seek(-tail, 1)
                        break
                    payload.append(chunk)
                    chunk = f.read(64 * 1024)
                yield path.name, offset, b"".join(payload)


def pack(args):
    out = args.output
    if min(args.block_entries, args.part_mib, args.byte_limit) < 1 or args.shard_width < 0:
        raise ValueError("All resource bounds must be positive")
    part_limit = args.part_mib * 1024**2
    with args.source.open("rb") as raw, zipfile.ZipFile(raw) as archive:
        src = BinaryCSR(raw, archive)
        start = args.start
        stop = src.shape[0] if args.rows is None else start + args.rows
        if not 0 <= start < stop <= src.shape[0]:
            raise ValueError("Invalid source row range")
        out.mkdir(parents=True, exist_ok=True)
        parts = sorted(out.iterdir())
        if args.resume:
            names = [f"csr-part-{i:06d}.bin" for i in range(len(parts))]
            if not parts or [p.name for p in parts] != names or not all(p.is_file() for p in parts):
                raise ValueError("Resume requires only a contiguous set of existing part files")
            if sum(p.stat().st_size for p in parts) > args.byte_limit:
                raise ValueError("Existing parts already exceed the requested byte budget")
        elif parts:
            raise ValueError("Output directory must be new or empty")
        frames = iter(existing_frames(parts))
        saved = next(frames, None)
        t = time.monotonic()
        stored = entries = part_size = 0
        verify_s = encode_s = 0.0
        records = []
        part = len(parts)
        verified_nnz = reused_bytes = 0
        for first, slab in src.blocks(start, stop, args.block_entries):
            windows = column_shards(slab, args.shard_width) if args.shard_width else [(0, slab)]
            for shard, window in windows:
                reuse = saved is not None
                if reuse:
                    name, offset, data = saved
                    saved = next(frames, None)
                    reused_bytes += len(data)
                else:
                    t0 = time.monotonic()
                    data = encode(window, args.level)
                    encode_s += time.monotonic() - t0
                    if len(data) > part_limit:
                        raise ValueError("A block exceeds the maximum part size; decrease --block-entries")
                    if stored + len(data) > args.byte_limit:
                        raise ValueError(f"Staging byte budget {args.byte_limit} exceeded before row {first}")
                    if part_size + len(data) > part_limit:
                        part += 1
                        part_size = 0
                    name = f"csr-part-{part:06d}.bin"
                    offset = part_size
                if args.verify or reuse:
                    t0 = time.monotonic()
                    other = decode(data, *window.shape, window.nnz)
                    if not (np.array_equal(other.indices, window.indices) and np.array_equal(other.indptr, window.indptr)):
                        raise ValueError(f"Lossless round trip failed at row {first}, shard {shard}")
                    verify_s += time.monotonic() - t0
                    verified_nnz += window.nnz
                if not reuse:
                    with (out / name).open("ab" if offset else "xb") as f:
                        f.write(data)
                    part_size += len(data)
                records.append(dict(start=first, stop=first+slab.shape[0], nnz=window.nnz, file=name, shard=shard,
                                    offset=offset, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
                entries += window.nnz
                stored += len(data)
            if first == start or first // 7500 != (first + slab.shape[0]) // 7500:
                print(f"rows {first+slab.shape[0]}/{stop}, compressed {stored:,} bytes", flush=True)
        if saved is not None:
            raise ValueError("Existing archive has more frames than the requested source range")
        if entries != int(src.indptr[stop] - src.indptr[start]):
            raise RuntimeError("column windows do not cover all source entries")
        elapsed = time.monotonic() - t
        fmt = "binary-csr-column-shards-v1" if args.shard_width else "binary-csr-gaps-v1"
        info = dict(format=fmt, shard_width=args.shard_width, source_shape=src.shape, source_nnz=src.nnz,
                    source_path=str(args.source.resolve()), coverage=[start, stop], source_member_crc32=src.source_member_crc32,
                    blocks=records, stored_bytes=stored, stored_nnz=entries,
                    level=None if reused_bytes else args.level, new_part_level=args.level,
                    part_limit=part_limit, roundtrip_verified_nnz=verified_nnz, elapsed_s=elapsed,
                    verify_s=verify_s, encode_s=encode_s, source_bytes_read=src.bytes_read,
                    resumed_bytes=reused_bytes)
        target = out / "csr-index.json"
        staging = out / "csr-index.json.tmp"
        staging.write_text(json.dumps(info, separators=(",", ":")) + "\n")
        staging.rename(target)
        estimate = int(stored / entries * src.nnz) if entries else None
        print(json.dumps(dict(manifest=str(target), coverage=[start, stop], nnz=entries,
                 bytes=stored, bytes_per_nnz=stored / entries if entries else None,
                 extrapolated_full_bytes=estimate, verify_s=verify_s, encode_s=encode_s,
                 elapsed_s=elapsed, read_bytes=src.bytes_read, peak_rss_bytes=rss_bytes(),
                 verified_nnz=verified_nnz, resumed_bytes=reused_bytes)), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pack", help="stage a binary ZIP_STORED SciPy CSR")
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--rows", type=int)
    p.add_argument("--level", type=int, choices=range(10), default=1)
    p.add_argument("--part-mib", type=int, default=64)
    p.add_argument("--block-entries", type=int, default=2_000_000)
    p.add_argument("--shard-width", type=int, default=0,
                   help="align compressed column windows to the worker's tile width")
    p.add_argument("--byte-limit", type=int, required=True, help="hard cap on compressed payload bytes")
    p.add_argument("--verify", action="store_true", help="decode and compare each block before saving")
    p.add_argument("--resume", action="store_true",
                   help="verify and reuse finished frames from a byte-budget stop, then append missing frames")
    pack(ap.parse_args())
