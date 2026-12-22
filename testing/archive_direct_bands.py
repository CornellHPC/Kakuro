"""Prepack copy-mode SpMV word planes outside a CS-3 allocation."""

import argparse
from functools import partial
from io import BytesIO
import json
import time
import zlib
from pathlib import Path

import numpy as np

from pack_direct_tile import Geometry, map_bands, open_source, packed_bands
from prepare_direct_tiles import check_scan_source, rss_bytes, sha256


KEYS = ("W", "H", "rows_per_PE", "cols_per_PE", "row_bits", "max_words", "max_nnz")
ZLIB_FORMATS = ("spmv-packed-bands-v1", "spmv-packed-bands-v2")
ZSTD_FORMAT = "spmv-packed-bands-zstd-v1"
PACKED_BAND_FORMATS = (*ZLIB_FORMATS, ZSTD_FORMAT)


def zstd_encoder():
    from zstandard import ZstdCompressor
    return ZstdCompressor(level=3, write_checksum=True)


def checked_zstd_frame(encoder, raw):
    frame = encoder.compress(raw)
    restored = decode_payload(frame, ZSTD_FORMAT)
    if isinstance(raw, bytes):
        equal = restored == raw
    else:
        # Compare the NumPy-backed byte view without a second frame-sized copy.
        step = 8 * 1024**2
        equal = len(restored) == len(raw) and all(
            restored[i:i + step] == bytes(raw[i:i + step]) for i in range(0, len(raw), step))
    if not equal:
        raise ValueError("Zstandard band did not round-trip to the original device words")
    return frame


def load_transcoded_archive(original_path, original, transcoded_path):
    transcoded = json.loads(transcoded_path.read_text())
    if (original["format"] not in ZLIB_FORMATS or transcoded["format"] != ZSTD_FORMAT
            or transcoded.get("original_manifest_sha256") != sha256(original_path)):
        raise ValueError("Zstandard archive was not made from the selected zlib archive")
    identity = ("direction", "source_shape", "source_member_crc32", "geometry", "stored_nnz")
    if any(original[key] != transcoded[key] for key in identity):
        raise ValueError("Zstandard archive has a different matrix or geometry")
    def layout(archive):
        return [[[(band["rectangle"], band["nnz"]) for band in tile] for tile in row]
                for row in archive["tiles"]]
    if layout(original) != layout(transcoded):
        raise ValueError("Zstandard archive has a different ordered band layout")
    return transcoded


def geometry(params):
    return Geometry(*(int(params[k]) for k in KEYS))


def read_payload(manifest_path, band):
    with (manifest_path.parent / band["part"]).open("rb") as f:
        f.seek(band["offset"])
        payload = f.read(band["length"])
    if len(payload) != band["length"]:
        raise ValueError("packed band file is truncated")
    return payload


def decode_payload(payload, encoding):
    if encoding == ZSTD_FORMAT:
        from zstandard import ZstdDecompressor
        return ZstdDecompressor().decompress(payload)
    return zlib.decompress(payload)


def _read_band(manifest_path, uniform_words, encoding, band):
    x, y, w, h = band["rectangle"]
    payload = read_payload(manifest_path, band)
    # The SDK needs writable contiguous words. BytesIO can reuse the fresh
    # decompressed bytes on CPython, and its view keeps the storage alive.
    buffer = BytesIO(decode_payload(payload, encoding)).getbuffer()
    plane = np.frombuffer(buffer, dtype="<u4").reshape(-1, w, h)
    if uniform_words is not None and len(plane) < uniform_words:
        padded = np.zeros((uniform_words, w, h), np.uint32)
        padded[:len(plane)] = plane
        plane = padded
    return x, y, w, h, plane, band["nnz"]


def read_bands(manifest_path, manifest, row, col, uniform_words=None, prefetch=0):
    """Return bands in manifest order, with at most prefetch extra reads in flight."""
    read = partial(_read_band, manifest_path, uniform_words, manifest["format"])
    yield from map_bands(read, manifest["tiles"][row][col], prefetch)


def read_across_tiles(manifest_path, manifest, prefetch):
    """Read the complete archive in tile and band order with one bounded queue."""
    records = (band for row in manifest["tiles"] for tile in row for band in tile)
    read = partial(_read_band, manifest_path, None, manifest["format"])
    return map_bands(read, records, prefetch)


def create(args):
    started = time.perf_counter()
    scan = json.loads(args.scan.read_text())
    params = json.loads(args.build.read_text())["params"]
    g = geometry(params)
    g.validate()
    tile_rows, tile_cols = scan["tile_shape"]
    transpose = args.direction == "gtw"
    dims = [tile_cols, tile_rows] if transpose else [tile_rows, tile_cols]
    if (not scan["complete"] or scan["grid_WH"] != [g.width, g.height]
            or dims != [params["num_rows"], params["num_cols"]]):
        raise ValueError("build does not match full scan")
    source_info = None
    if args.source.suffix == ".json":
        source_info = json.loads(args.source.read_text())
    elif Path(scan["source"]).resolve() != args.source.resolve():
        raise ValueError("source path does not match scan")
    use_zstd = getattr(args, "codec", "zlib") == "zstd"
    encoder = zstd_encoder() if use_zstd else None
    strip_encoder = None
    if getattr(args, "native_library", None):
        from native_word_encoder import NativeEncoder
        strip_encoder = NativeEncoder(args.native_library)
    part_prefix = "spmv-zstd-bands" if use_zstd else "spmv-bands"
    stored = offset = part = 0
    tiles = []
    with open_source(args.source, manifest=source_info) as source:
        del source_info
        check_scan_source(source.source_member_crc32, scan)
        rows, cols = source.shape
        if [rows, cols] != scan["source_shape"] or source.nnz != scan["observed_nnz"]:
            raise ValueError("source dimensions or nnz changed")
        args.out.mkdir()
        for i, r0 in enumerate(range(0, rows, tile_rows)):
            tile_row = []
            tiles.append(tile_row)
            r1 = min(r0 + tile_rows, rows)
            for j, c0 in enumerate(range(0, cols, tile_cols)):
                mark = time.perf_counter()
                c1 = min(c0 + tile_cols, cols)
                records = []
                tile_row.append(records)
                for x, y, w, h, plane, nnz in packed_bands(
                        source, r0, r1, c0, c1, args.direction, g, args.band_mib * 2**20,
                        encoder=strip_encoder):
                    # No PE reads words beyond its encoded entry count. Persist
                    # only the prefix needed by the busiest PE in this band.
                    words = 1 + (int(plane[0].max()) + 1) // 2
                    raw = memoryview(plane[:words]).cast("B")
                    payload = checked_zstd_frame(encoder, raw) if use_zstd else zlib.compress(raw, level=1)
                    del raw
                    if stored + len(payload) > args.byte_limit:
                        raise ValueError(f"packed staging budget exceeded before tile ({i}, {j})")
                    if offset and offset + len(payload) > 512 * 2**20:
                        offset = 0
                        part += 1
                    name = f"{part_prefix}-{part:04d}.bin"
                    with (args.out / name).open("ab" if offset else "xb") as f:
                        f.write(payload)
                    records.append(dict(rectangle=[x, y, w, h], part=name, offset=offset,
                                        length=len(payload), nnz=nnz))
                    offset += len(payload)
                    stored += len(payload)
                if sum(record["nnz"] for record in records) != scan[args.direction]["tile_nnz"][i][j]:
                    raise ValueError(f"tile ({i}, {j}) does not match scan")
                print(f"PACKED_BANDS tile=({i},{j}) seconds={time.perf_counter()-mark:.3f} "
                      f"total_stored_bytes={stored}", flush=True)
    manifest = dict(format=ZSTD_FORMAT if use_zstd else "spmv-packed-bands-v2", direction=args.direction,
                    source_shape=[rows, cols], stored_nnz=source.nnz,
                    source_member_crc32=scan["source_member_crc32"], geometry=vars(g),
                    tiles=tiles, stored_bytes=stored, elapsed_s=time.perf_counter()-started,
                    peak_rss_bytes=rss_bytes())
    pending = args.out / "bands.json.pending"
    with pending.open("x") as f:
        json.dump(manifest, f)
    pending.rename(args.out / "bands.json")
    print("RESULT_BAND_PREP", json.dumps({k: v for k, v in manifest.items() if k != "tiles"}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "scan", "build", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--codec", choices=("zlib", "zstd"), default="zlib",
                   help="compress the packed words directly in this format")
    p.add_argument("--native-library", type=Path,
                   help="use the compiled native_pack encoder to produce the same device words")
    p.add_argument("--direction", choices=("gv", "gtw"), required=True)
    p.add_argument("--band-mib", type=int, default=256)
    p.add_argument("--byte-limit", type=int, required=True)
    a = p.parse_args()
    if not (1 <= a.band_mib <= 256 and a.byte_limit > 0):
        p.error("invalid band size or disk budget")
    create(a)
