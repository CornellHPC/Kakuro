"""Extract consecutive mutation-column tiles from a binary ZIP_STORED SciPy CSR on PSC."""
import argparse
import hashlib
import json
import os
import re
import resource
import struct
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy import sparse


def check_scan_source(member_crc32, scan, *, allow_unrecorded=False):
    """Match the original CSR members without rereading the chromosome."""
    if allow_unrecorded and "source_member_crc32" not in scan:
        return None
    if (not isinstance(member_crc32, dict) or set(member_crc32) != {"indptr", "indices", "data"}
            or not all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{8}", v) for v in member_crc32.values())
            or member_crc32 != scan.get("source_member_crc32")):
        raise ValueError("original CSR member CRCs differ from the sizing scan or are incomplete")
    return member_crc32


def vector_member(raw, archive, name):
    """Find the payload without copying or decompressing an entire member."""
    info = archive.getinfo(name + ".npy")
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{name} is compressed; need the original ZIP_STORED CSR")
    raw.seek(info.header_offset)
    header = raw.read(30)
    if header[:4] != b"PK\x03\x04":
        raise ValueError("invalid ZIP local header")
    namesize, extrasize = struct.unpack_from("<HH", header, 26)
    raw.seek(namesize + extrasize, os.SEEK_CUR)
    start = raw.tell()
    version = np.lib.format.read_magic(raw)
    readers = {(1, 0): np.lib.format.read_array_header_1_0,
               (2, 0): np.lib.format.read_array_header_2_0}
    shape, _, dtype = readers[version](raw)
    if len(shape) != 1 or dtype.hasobject or raw.tell() + shape[0] * dtype.itemsize != start + info.file_size:
        raise ValueError(f"invalid {name} member extent or dtype")
    return raw.tell(), dtype, int(shape[0])


class BinaryCSR:
    """Random access to stored members, with bounded reads and no decompressed files."""
    def __init__(self, raw, archive):
        self.raw = raw
        with archive.open("format.npy") as f:
            if np.load(f, allow_pickle=False).item() != b"csr":
                raise ValueError("source format must be CSR")
        with archive.open("shape.npy") as f:
            self.shape = tuple(map(int, np.load(f, allow_pickle=False)))
        self.members = {name: vector_member(raw, archive, name)
                        for name in ("indices", "indptr", "data")}
        self.source_member_crc32 = {name: f"{archive.getinfo(name + '.npy').CRC:08x}" for name in self.members}
        self.bytes_read = 0
        self.indptr = self.read("indptr", 0, self.shape[0] + 1).astype(np.int64, copy=False)
        self.nnz = self.members["indices"][2]
        if (len(self.shape) != 2 or min(self.shape) < 1 or self.members["indices"][1].kind not in "iu"
                or self.members["indptr"][1].kind not in "iu" or self.indptr[0] != 0
                or self.indptr[-1] != self.nnz or self.members["indptr"][2] != self.shape[0] + 1
                or self.members["data"][2] != self.nnz or np.any(np.diff(self.indptr) < 0)):
            raise ValueError("inconsistent CSR shape, pointers or indices")

    def read(self, name, first, last):
        offset, dtype, count = self.members[name]
        if not 0 <= first <= last <= count:
            raise ValueError(f"invalid {name} extent [{first},{last})/{count}")
        size = int(last - first) * dtype.itemsize
        self.raw.seek(offset + int(first) * dtype.itemsize)
        data = self.raw.read(size)
        if len(data) != size:
            raise EOFError(name)
        self.bytes_read += size
        return np.frombuffer(data, dtype=dtype)

    def blocks(self, start, stop, max_entries=2_000_000):
        """Contiguous row groups; source working memory scales with max(block, largest row)."""
        first = start
        while first < stop:
            limit = self.indptr[first] + max_entries
            last = min(stop, max(first + 1, int(np.searchsorted(self.indptr, limit, side="right") - 1)))
            begin, end = self.indptr[[first, last]]
            columns = self.read("indices", begin, end)
            values = self.read("data", begin, end)
            if columns.size and (columns.min() < 0 or columns.max() >= self.shape[1] or np.any(values != 1)):
                raise ValueError(f"invalid column ID or nonbinary value in rows [{first},{last})")
            ptr = self.indptr[first:last + 1] - begin
            block = sparse.csr_matrix((values, columns, ptr), shape=(last - first, self.shape[1]))
            if not block.has_canonical_format:
                raise ValueError(f"unsorted columns or repeated coordinate in rows [{first},{last})")
            yield first, block
            first = last


def rss_bytes():
    scale = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest()


def prepare(args):
    start = time.perf_counter()
    out = args.out
    if min(args.rows, args.cols, args.tiles, args.max_selected_nnz) < 1:
        raise ValueError("positive extent required")
    with args.source.open("rb") as raw, zipfile.ZipFile(raw) as archive:
        source = BinaryCSR(raw, archive)
        end_row = args.row_start + args.rows
        end_col = args.col_start + args.cols * args.tiles
        if not (0 <= args.row_start < end_row <= source.shape[0] and 0 <= args.col_start < end_col <= source.shape[1]):
            raise ValueError(f"rectangle exceeds {source.shape}")
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise ValueError(f"output must be a new or empty directory: {out}")
        out.mkdir(parents=True, exist_ok=True)
        pieces = [[] for _ in range(args.tiles)]
        total = 0
        for _, block in source.blocks(args.row_start, end_row):
            # SciPy slices CSR by column; blocks cover all selected rows in order.
            for tile, retained in enumerate(pieces):
                first = args.col_start + tile * args.cols
                part = block[:, first:first + args.cols]
                total += part.nnz
                if total > args.max_selected_nnz:
                    raise ValueError(f"selected nonzeros exceed {args.max_selected_nnz}; reduce the rectangle")
                retained.append(part)
        read_s = time.perf_counter() - start
        manifest = {"source": str(args.source.resolve()), "source_shape": source.shape, "source_nnz": source.nnz,
                    "source_member_crc32": source.source_member_crc32,
                    "source_bytes_read": source.bytes_read, "read_and_slice_s": read_s,
                    "row_start": args.row_start, "row_stop": end_row, "tiles": []}
    for tile, retained in enumerate(pieces):
        started = time.perf_counter()
        mat = sparse.vstack(retained, format="csr")
        retained.clear()
        name = f"tile_{tile:04d}.npz"
        sparse.save_npz(out / name, mat, compressed=False)
        entry = {"file": name, "sha256": sha256(out / name), "shape": mat.shape, "nnz": mat.nnz,
                 "bytes": (out / name).stat().st_size, "col_start": args.col_start + tile * args.cols,
                 "col_stop": args.col_start + (tile + 1) * args.cols}
        if args.transpose:
            tname = f"tile_{tile:04d}_T.npz"
            sparse.save_npz(out / tname, mat.T.tocsr(), compressed=False)
            entry.update(transpose_file=tname, transpose_sha256=sha256(out / tname),
                         transpose_bytes=(out / tname).stat().st_size)
        entry["assemble_write_hash_s"] = time.perf_counter() - started
        manifest["tiles"].append(entry)
    manifest.update(peak_rss_bytes=rss_bytes(), elapsed_s=time.perf_counter() - start)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--row-start", type=int, default=0)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--col-start", type=int, default=0)
    parser.add_argument("--cols", type=int, required=True, help="mutation columns per tile")
    parser.add_argument("--tiles", type=int, default=2)
    parser.add_argument("--max-selected-nnz", type=int, default=32_000_000)
    parser.add_argument("--transpose", action="store_true")
    prepare(parser.parse_args())
