"""Time complete Zstandard archive preparation on one staged or raw matrix.

Supply a verified scan and corresponding artifact parameters. Each trial reads
the same matrix, packs all tiles, and verifies its compressed frames. Compare
the resulting archive layout and payload bytes outside the timer.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

TESTING = Path(__file__).resolve().parents[2] / "testing"
sys.path.insert(0, str(TESTING))
from archive_direct_bands import create, decode_payload, read_payload
from prepare_direct_tiles import sha256
from transcode_direct_bands import transcode


def signature(directory):
    manifest = json.loads((directory / "bands.json").read_text())
    metadata = {k: manifest[k] for k in ("format", "direction", "source_shape", "source_member_crc32",
                                        "geometry", "stored_nnz", "tiles", "stored_bytes")}
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
    for name in sorted({b["part"] for row in manifest["tiles"] for tile in row for b in tile}):
        digest.update(sha256(directory / name).encode())
    return digest.hexdigest(), manifest


def device_layout(directory, manifest, reference=None):
    """Fingerprint each ordered upload independently of compressor and file layout."""
    result = {key: manifest[key] for key in
              ("direction", "source_shape", "source_member_crc32", "geometry", "stored_nnz")}
    result["tile_lengths"] = [[len(tile) for tile in row] for row in manifest["tiles"]]
    if reference is not None:
        for key, value in result.items():
            if value != reference[key]:
                raise ValueError(f"historical archive mismatch in {key}")
    result["bands"] = []
    for row, tiles in enumerate(manifest["tiles"]):
        for col, bands in enumerate(tiles):
            for index, band in enumerate(bands):
                raw = decode_payload(read_payload(directory / "bands.json", band), manifest["format"])
                x, y, width, height = band["rectangle"]
                geometry = manifest["geometry"]
                stride = 4 * width * height
                if (min(x, y) < 0 or min(width, height) < 1 or x + width > geometry["width"]
                        or y + height > geometry["height"] or len(raw) % stride
                        or not 1 <= len(raw) // stride <= geometry["words"] + 1):
                    raise ValueError(f"invalid word planes at tile ({row},{col}) band {index}")
                entry = [band["rectangle"], band["nnz"], len(raw), hashlib.sha256(raw).hexdigest()]
                del raw
                if reference is not None and entry != reference["bands"][len(result["bands"])]:
                    raise ValueError(f"device input differs at tile ({row},{col}) band {index}: "
                                     f"expected {reference['bands'][len(result['bands'])]}, got {entry}")
                result["bands"].append(entry)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "scan", "build"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--direction", choices=("gv", "gtw"), required=True)
    parser.add_argument("--byte-limit", type=int, required=True)
    parser.add_argument("--band-mib", type=int, default=8)
    parser.add_argument("--order", nargs="+", choices=("direct", "two-step", "direct-native"),
                        default=("two-step", "direct", "direct", "two-step") * 2)
    parser.add_argument("--native-library", type=Path,
                        help="compiled native_pack library for direct-native trials")
    parser.add_argument("--expected-signature", help="digest from a previously validated archive")
    parser.add_argument("--reference-archive", type=Path,
                        help="directory of the historical archive whose decoded words must match")
    parser.add_argument("--min-temp-free-bytes", type=int, default=0)
    args = parser.parse_args()
    if "direct-native" in args.order and not args.native_library:
        parser.error("direct-native requires --native-library")
    import zstandard
    historical = None
    logical_sha = None
    reference_sha = args.expected_signature
    expected = reference_sha
    if args.reference_archive:
        archive_sha, archived = signature(args.reference_archive)
        if reference_sha is not None and archive_sha != reference_sha:
            raise ValueError(f"staged historical archive differs: expected {reference_sha}, got {archive_sha}")
        reference_sha = archive_sha
        historical = device_layout(args.reference_archive, archived)
        logical_sha = hashlib.sha256(json.dumps(historical, sort_keys=True).encode()).hexdigest()
        expected = None
    for mode in args.order:
        if shutil.disk_usage(tempfile.gettempdir()).free < args.min_temp_free_bytes:
            raise OSError("insufficient scratch space for the requested archive comparison")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            final = root / "zstd"
            first = root / "zlib" if mode == "two-step" else final
            cfg = SimpleNamespace(**vars(args), codec="zlib" if mode == "two-step" else "zstd", out=first)
            if mode != "direct-native":
                cfg.native_library = None
            start = perf_counter()
            create(cfg)
            if mode == "two-step":
                transcode(first / "bands.json", final, args.byte_limit)
            seconds = perf_counter() - start
            actual, info = signature(final)
            if expected is None and historical is not None:
                device_layout(final, info, historical)
            elif expected is not None and expected != actual:
                raise ValueError(f"archive payload or layout differs: expected {expected}, got {actual}")
            expected = actual
            print("ARCHIVE_BUILD " + json.dumps(dict(mode=mode, direction=args.direction,
                  seconds=seconds, sha256=actual, source_shape=info["source_shape"],
                  nnz=info["stored_nnz"], payload_bytes=info["stored_bytes"],
                  reference_sha256=reference_sha, device_layout_sha256=logical_sha,
                  zstandard_binding=zstandard.__version__, zstd_version=zstandard.ZSTD_VERSION)), flush=True)


if __name__ == "__main__":
    main()
