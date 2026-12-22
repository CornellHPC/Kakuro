"""Convert a prepacked SpMV archive to Zstandard without changing device words."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from archive_direct_bands import ZLIB_FORMATS, ZSTD_FORMAT, checked_zstd_frame, decode_payload, read_payload, zstd_encoder


def transcode(source, out, limit):
    started = time.perf_counter()
    manifest_bytes = source.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["format"] not in ZLIB_FORMATS:
        raise ValueError("expected a zlib packed-band archive")
    encoder = zstd_encoder()
    out.mkdir()
    entries = stored = part = offset = 0
    tiles = []
    for i, row in enumerate(manifest["tiles"]):
        converted_row = []
        for j, tile in enumerate(row):
            converted_tile = []
            for band in tile:
                raw = decode_payload(read_payload(source, band), manifest["format"])
                compressed = checked_zstd_frame(encoder, raw)
                if stored + len(compressed) > limit:
                    raise ValueError(f"transcode byte cap {limit} exceeded at tile ({i}, {j})")
                if offset and offset + len(compressed) > 512 * 2**20:
                    part += 1
                    offset = 0
                name = f"spmv-zstd-bands-{part:04d}.bin"
                with (out / name).open("ab" if offset else "xb") as dest:
                    dest.write(compressed)
                converted_tile.append(dict(band, part=name, offset=offset, length=len(compressed)))
                offset += len(compressed)
                stored += len(compressed)
                entries += band["nnz"]
            print(f"TRANSCODE_TILE {i} {j} bytes={stored}", flush=True)
            converted_row.append(converted_tile)
        tiles.append(converted_row)
    if entries != manifest["stored_nnz"]:
        raise ValueError("source tile records do not cover the declared nonzeros")
    result = dict(manifest, format=ZSTD_FORMAT, stored_bytes=stored, tiles=tiles,
                  original_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                  transcode_seconds=time.perf_counter()-started)
    pending = out / "bands.json.pending"
    with pending.open("x") as dest:
        json.dump(result, dest)
    pending.rename(out / "bands.json")
    print("RESULT_TRANSCODE", json.dumps({
        key: result[key] for key in ("format", "direction", "stored_nnz", "stored_bytes",
                                     "original_manifest_sha256", "transcode_seconds")
    }), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--byte-limit", type=int, required=True)
    args = parser.parse_args()
    if args.byte_limit < 1:
        parser.error("byte limit must be positive")
    transcode(args.source, args.out, args.byte_limit)
