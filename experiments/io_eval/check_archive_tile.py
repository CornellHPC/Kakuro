"""Check one production-sized tile against its archived device words.

Read the original staged CSR and the zlib archive. Also compare compressed bytes
when the original paired Zstandard archive is available. Uses the median by
nonzero count among full-sized tiles, and writes no matrix data.
"""
import argparse
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "testing"))
from archive_direct_bands import (ZSTD_FORMAT, checked_zstd_frame, decode_payload, load_transcoded_archive,
                                  read_payload, zstd_encoder)
from pack_direct_tile import Geometry, open_source, packed_bands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "scan", "archive"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--zstd", type=Path, help="transcoded archive used on the CS-3")
    parser.add_argument("--band-mib", type=int, default=256)
    parser.add_argument("--native-library", type=Path, help="use the compiled native packer")
    args = parser.parse_args()
    scan = json.loads(args.scan.read_text())
    metadata = json.loads(args.source.read_text())
    original = json.loads(args.archive.read_text())
    if not (metadata["source_member_crc32"] == original["source_member_crc32"] == scan["source_member_crc32"]):
        raise ValueError("source fingerprints differ")
    transcode = load_transcoded_archive(args.archive, original, args.zstd) if args.zstd else None
    op = original["direction"]
    geometry = Geometry(**original["geometry"])
    nr, nc = scan["tile_shape"]
    full = sorted((v, i, j) for i, counts in enumerate(scan[op]["tile_nnz"]) for j, v in enumerate(counts)
                  if (i + 1) * nr <= scan["source_shape"][0] and (j + 1) * nc <= scan["source_shape"][1])
    if not full:
        parser.error("the scan must contain a full-sized tile")
    nnz, row, col = full[len(full) // 2]
    bands = original["tiles"][row][col]
    digest = hashlib.sha256()
    encoder = zstd_encoder()
    strip_encoder = None
    if args.native_library:
        from native_word_encoder import NativeEncoder
        strip_encoder = NativeEncoder(args.native_library)
    entries = unpacked = encoded = 0
    pack_seconds = 0.0
    with open_source(args.source, manifest=metadata) as source:
        actual = packed_bands(source, row * nr, (row + 1) * nr, col * nc, (col + 1) * nc,
                              op, geometry, args.band_mib * 2**20, encoder=strip_encoder)
        start = perf_counter()
        for i, (current, old) in enumerate(zip_longest(actual, bands)):
            if current is None or old is None:
                raise ValueError("different number of bands")
            x, y, w, h, plane, count = current
            if [x, y, w, h] != old["rectangle"] or count != old["nnz"]:
                raise ValueError("different band geometry or entry count")
            words = 1 + (int(plane[0].max()) + 1) // 2
            raw = memoryview(plane[:words]).cast("B")
            frame = checked_zstd_frame(encoder, raw)
            pack_seconds += perf_counter() - start
            previous = decode_payload(read_payload(args.archive, old), original["format"])
            if decode_payload(frame, ZSTD_FORMAT) != previous:
                raise ValueError("decoded words differ from the archived run")
            if transcode and frame != read_payload(args.zstd, transcode["tiles"][row][col][i]):
                raise ValueError("Zstandard frames differ from the archived run")
            digest.update(frame)
            entries += count
            unpacked += len(raw)
            encoded += len(frame)
            del raw, previous, frame
            start = perf_counter()
    if entries != nnz:
        raise ValueError("entry count differs from the scan")
    print(json.dumps(dict(direction=op, tile=[row, col], bands=len(bands), entries=entries,
                          uncompressed_bytes=unpacked, zstd_bytes=encoded, compressed_sha256=digest.hexdigest(),
                          packer="native" if strip_encoder else "numpy", pack_encode_s=pack_seconds,
                          compared_to_full_zstd=bool(transcode))))


if __name__ == "__main__":
    main()
