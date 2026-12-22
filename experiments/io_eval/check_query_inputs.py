"""Check that explicit and GRG product trials use identical vectors and FP64 references."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np


def same_member(archive, name, direct_path):
    direct = np.load(direct_path, allow_pickle=False, mmap_mode="r")
    with archive.open(name + ".npy") as stream:
        version = np.lib.format.read_magic(stream)
        reader = {(1, 0): np.lib.format.read_array_header_1_0,
                  (2, 0): np.lib.format.read_array_header_2_0}[version]
        shape, fortran, dtype = reader(stream)
        if direct.ndim != 2 or tuple(direct.shape) != shape or dtype.kind not in "ifu":
            raise ValueError(f"{name}: incompatible array layout")
        if name == "expected" and not (dtype == direct.dtype == np.float64):
            raise ValueError("expected FP64 references")
        # Keep both chromosome-sized arrays on the usernode and bound the work buffer.
        if fortran:
            elements = max(1, 131072 // shape[0])
            for col in range(0, shape[1], elements):
                ref = direct[:, col:col+elements]
                chunk = np.frombuffer(stream.read(ref.size * dtype.itemsize), dtype=dtype)
                if not np.array_equal(chunk.reshape(ref.shape, order="F"), ref):
                    raise ValueError(f"{name}: values disagree at or after column {col}")
        else:
            for row in direct:
                for first in range(0, row.size, 131072):
                    ref = row[first:first+131072]
                    raw = stream.read(ref.size * dtype.itemsize)
                    if not np.array_equal(np.frombuffer(raw, dtype=dtype), ref):
                        raise ValueError(f"{name}: values disagree at or after column {first}")
        if stream.read(1):
            raise ValueError(f"{name}: trailing bytes")
    digest = hashlib.sha256()
    with direct_path.open("rb") as data:
        for block in iter(lambda: data.read(1 << 20), b""):
            digest.update(block)
    return dict(shape=list(shape), direct_file_sha256=digest.hexdigest(), exact=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "inputs", "expected"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        print(json.dumps({name: same_member(archive, name, path) for name, path in
                          (("vectors", args.inputs), ("expected", args.expected))}))
