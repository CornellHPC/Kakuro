"""Check packed archive identity and bounded, ordered read-ahead."""
import copy
from contextlib import closing
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import zstandard

from compare_archive_build import device_layout, signature
import archive_direct_bands as archive


def write(directory, checksum, last_entry=4):
    directory.mkdir()
    manifest = dict(format="spmv-packed-bands-zstd-v1", direction="gv", source_shape=[2, 4],
                    source_member_crc32={"indices": "abcd"}, stored_nnz=2,
                    geometry=dict(width=2, height=1, r=2, c=2, bits=2, words=1, max_nnz=1))
    bands = []
    frames = bytearray()
    for x, entry in enumerate((1, last_entry)):
        frame = zstandard.ZstdCompressor(write_checksum=checksum).compress(struct.pack("<II", 1, entry))
        bands.append(dict(rectangle=[x, 0, 1, 1], part="part.bin", offset=len(frames), length=len(frame), nnz=1))
        frames.extend(frame)
    manifest.update(tiles=[[bands]], stored_bytes=len(frames))
    (directory / "bands.json").write_text(json.dumps(manifest))
    (directory / "part.bin").write_bytes(frames)
    return manifest


def rejects(directory, manifest, reference, message):
    try:
        device_layout(directory, manifest, reference)
    except ValueError as exc:
        assert message in str(exc), str(exc)
    else:
        raise AssertionError(f"unexpectedly accepted {message}")


def main():
    # Pause the consumer after tile 0. Only the queued bands may start, including
    # the next tile when cross-tile read-ahead is enabled.
    layout = {"format": "spmv-packed-bands-v2", "tiles": [[[0], [1, 2]], [[3, 4, 5]]]}
    started = [Event() for _ in range(6)]
    def observe(path, uniform, fmt, band):
        started[band].set()
        return band
    with patch.object(archive, "_read_band", observe):
        with closing(archive.read_bands(None, layout, 0, 0, prefetch=2)) as bands:
            assert next(bands) == 0 and not any(e.is_set() for e in started[1:])
        with closing(archive.read_across_tiles(None, layout, prefetch=2)) as bands:
            assert next(bands) == 0 and started[2].wait(5)
            assert not any(e.is_set() for e in started[3:])
            assert list(bands) == [1, 2, 3, 4, 5]
    with TemporaryDirectory() as temp:
        original, candidate, damaged = (Path(temp) / n for n in ("original", "candidate", "damaged"))
        reference = device_layout(original, write(original, False))
        m = write(candidate, True)
        assert signature(original)[0] != signature(candidate)[0]
        assert device_layout(candidate, m, reference) == reference
        rejects(damaged, write(damaged, True, last_entry=5), reference, "tile (0,0) band 1")
        wrong = copy.deepcopy(m)
        wrong["tiles"][0][0].reverse()
        rejects(candidate, wrong, reference, "tile (0,0) band 0")
        wrong["tiles"][0].append([])
        rejects(candidate, wrong, reference, "tile_lengths")
        wrong = dict(m, source_shape=[4, 2])
        rejects(candidate, wrong, reference, "source_shape")
    print("PASS bounded cross-tile prefetch, equivalent layouts, changed word, reordered bands, extra tile and source mismatch")


if __name__ == "__main__":
    main()
