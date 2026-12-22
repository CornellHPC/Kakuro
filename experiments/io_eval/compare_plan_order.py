"""Compare complete host table plans on a bounded prefix of a mirrored binary GRG build."""
import argparse
from contextlib import redirect_stdout
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
from scipy import sparse

DLD = Path(__file__).resolve().parents[2] / "trsv/dld"
sys.path.insert(0, str(DLD))
from dld_plan import plan_dld


def prefix(archive, name, length):
    """Read only the requested leading elements from a one-dimensional NPY member."""
    with archive.open(name + ".npy") as src:
        fmt = np.lib.format
        version = fmt.read_magic(src)
        reader = {(1, 0): fmt.read_array_header_1_0, (2, 0): fmt.read_array_header_2_0}[version]
        shape, _, dtype = reader(src)
        if len(shape) != 1 or dtype.kind not in "biuf":
            raise ValueError(f"invalid numeric member {name}")
        n = min(shape[0], length)
        data = src.read(n * dtype.itemsize)
        return np.frombuffer(data, dtype=dtype, count=n)


def fingerprint(value, digest):
    if isinstance(value, np.ndarray):
        digest.update(value.dtype.str.encode())
        digest.update(str(value.shape).encode())
        digest.update(np.ascontiguousarray(value).view(np.uint8))
    elif isinstance(value, (list, tuple)):
        for item in value:
            fingerprint(item, digest)
    elif isinstance(value, dict):
        for key in sorted(value):
            digest.update(str(key).encode())
            fingerprint(value[key], digest)
    else:
        digest.update(repr(value).encode())


def load_prefix(build, max_edges, max_rows):
    cfg = json.loads((build / "artifact_path.json").read_text())
    pcfg, matrix = cfg["plan"], cfg["matrix"]
    if min(max_edges, max_rows) < 1 or not pcfg["mirror"]:
        raise ValueError("supply positive prefix limits and a mirrored binary GRG build")
    with ZipFile(build / matrix["file"]) as z:
        ptr = prefix(z, "indptr", max_rows + 1)
        rows = int(np.searchsorted(ptr, max_edges, side="right")) - 1
        ne = int(ptr[rows])
        col, values = (prefix(z, member, ne) for member in ("indices", "data"))
        if not ne or np.any(col >= rows) or not np.all(values == 1):
            raise ValueError("prefix must be a nonempty closed binary graph")
        graph = sparse.csr_matrix((values, col, ptr[:rows + 1]), shape=(rows, rows))
    with ZipFile(build / pcfg["schedule"]) as z:
        classes, rounds = (prefix(z, name, rows) for name in ("pi", "rnd"))
    mapped = np.zeros(rows, dtype=bool)
    outputs = np.load(build / matrix["outputs"], mmap_mode="r", allow_pickle=False)
    for i in range(0, len(outputs), 250_000):
        block = outputs[i:i+250_000]
        mapped[block[(block >= 0) & (block < rows)]] = True
    return graph, classes, rounds, pcfg, mapped


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("build", type=Path, help="the original build directory with artifact_path.json and schedule.npz")
    args.add_argument("--chromosome", type=int, required=True)
    args.add_argument("--max-edges", type=int, default=4_000_000)
    args.add_argument("--max-rows", type=int, default=1_800_000)
    args.add_argument("--stage", choices=("column", "slots", "bounds", "both"), default="column",
                      help="select column ordering, row slots, chunk dependency bounds, or the last two together")
    a = args.parse_args()
    graph, classes, rounds, pcfg, mapped = load_prefix(a.build, a.max_edges, a.max_rows)
    rows, ne = graph.shape[0], graph.nnz
    reference = None
    for enabled in (False, True, True, False) * 2:
        gc.collect()
        os.environ["DLD_PLAN_BUCKETS"] = "1" if enabled or a.stage != "column" else "0"
        os.environ["DLD_PLAN_SLOTS"] = "1" if enabled and a.stage in ("slots", "both") else "0"
        os.environ["DLD_PLAN_BOUNDS"] = "1" if enabled and a.stage in ("bounds", "both") else "0"
        output = io.StringIO()
        with redirect_stdout(output):
            start = time.perf_counter()
            plan = plan_dld(graph, classes, rounds, pcfg["S"], pcfg["chunk"], G=pcfg["G"], valued=False,
                            y_rows=mapped, b_sources=True, x_homes="balanced", y_homes="balanced",
                            y_order="natural", x_cols="auto", packnz=True, mirror=True, verbose=True)
            seconds = time.perf_counter() - start
        markers = {"column": ["stable bucket order:"], "slots": ["CSR row slots:"],
                   "bounds": ["CSR chunk bounds:"], "both": ["CSR row slots:", "CSR chunk bounds:"]}
        if any((marker in output.getvalue()) != enabled for marker in markers[a.stage]):
            raise RuntimeError("prefix did not exercise the requested sort; check library and bin density")
        digest = hashlib.sha256()
        fingerprint(vars(plan), digest)
        actual = digest.hexdigest()
        if reference is None:
            reference = actual
        if actual != reference:
            raise ValueError("candidate changed a plan table")
        print(json.dumps(dict(chromosome=a.chromosome, K=rows, nnz=ne, S=pcfg["S"], chunk=pcfg["chunk"],
                              stage=a.stage, mode=("bucket" if a.stage == "column" else a.stage) if enabled else "original",
                              s=seconds, sha256=actual)), flush=True)
        del plan


if __name__ == "__main__":
    main()
