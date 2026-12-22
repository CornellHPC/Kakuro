"""Create two local synthetic archives for timing band decoding across tile boundaries."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import zlib

import numpy as np
import zstandard


def create(root):
    """Use the same 134.5 MB of decoded word planes for both codecs."""
    root.mkdir()
    rng = np.random.default_rng(20261207)
    formats = {"zlib": "spmv-packed-bands-v2", "zstd": "spmv-packed-bands-zstd-v1"}
    encoders = {"zlib": zlib.compress, "zstd": zstandard.ZstdCompressor(write_checksum=True).compress}
    with ExitStack() as files:
        parts, tiles = {}, {key: [] for key in formats}
        for codec in formats:
            folder = root / codec
            folder.mkdir()
            parts[codec] = files.enter_context((folder / "frames.bin").open("xb"))
        for row in range(4):
            for grid in tiles.values():
                grid.append([])
            for col in range(10):
                for grid in tiles.values():
                    grid[row].append([])
                for y in np.array_split(np.arange(80), (5, 8, 10)[(row + col) % 3]):
                    words = rng.integers(58, 105)
                    counts = rng.integers(45, 2 * words + 1, size=(128, len(y)), dtype=np.uint32)
                    counts[0, 0] = 2 * words
                    plane = np.zeros((words + 1, *counts.shape), dtype="<u4")
                    plane[0] = counts
                    for k in range(words):
                        a, b = rng.integers(0, 32, size=(2, *counts.shape), dtype=np.uint32)
                        plane[k + 1] = np.where(2*k < counts, a, 0) | (np.where(2*k + 1 < counts, b, 0) << 16)
                    for codec, part in parts.items():
                        frame = encoders[codec](memoryview(plane).cast("B"))
                        tiles[codec][row][col].append(dict(rectangle=[0, int(y[0]), 128, len(y)],
                              part="frames.bin", offset=part.tell(), length=len(frame), nnz=int(counts.sum())))
                        part.write(frame)
        for codec, fmt in formats.items():
            (root / codec / "bands.json").write_text(json.dumps(dict(format=fmt, direction="gv", tiles=tiles[codec])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_directory", type=Path)
    create(parser.parse_args().new_directory)
