"""Prepare and check a matched one-pass explicit SpMV and GRG product request.

prepare QUERY.npz INPUTS.npy NEW_DIR extracts the identical FP32 vector file and
removes the expected product from the query. check INPUTS.npy FP64.npy DIRECT_DIR
GRG_DIR checks the delivered files, worker events and session clocks. Each run
directory contains worker.log and products.npy.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "trsv"))
from product_output import file_digest
from check_query_inputs import same_member


def prepare(query, inputs, destination):
    with zipfile.ZipFile(query) as src:
        match = same_member(src, "vectors", inputs)
        members = ["vectors.npy", "sample_new_ids.npy", "mut_node_new.npy"]
        if "direction.npy" in src.namelist():
            members.append("direction.npy")
        if any(src.namelist().count(m) != 1 for m in members):
            raise ValueError("query archive has missing or repeated input members")
        if destination.exists():
            raise FileExistsError(destination)
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            staged = Path(tmp) / "prepared"
            staged.mkdir()
            with zipfile.ZipFile(staged / "query.npz", "x") as dst:
                for member in members:
                    with src.open(member) as r, dst.open(member, "w", force_zip64=True) as w:
                        shutil.copyfileobj(r, w, 1 << 20)
            with src.open("vectors.npy") as r, (staged / "inputs.npy").open("xb") as w:
                shutil.copyfileobj(r, w, 1 << 20)
            if np.load(staged / "inputs.npy", allow_pickle=False, mmap_mode="r").dtype != np.float32:
                raise ValueError("this paired benchmark requires FP32 inputs for both representations")
            staged.rename(destination)
    print(json.dumps(dict(**match, prepared_input_sha256=file_digest(destination / "inputs.npy"))))


def audit(inputs, reference, direct, graph):
    x = np.load(inputs, mmap_mode="r", allow_pickle=False)
    ref = np.load(reference, mmap_mode="r", allow_pickle=False)
    if x.ndim != 2 or x.dtype != np.float32 or ref.ndim != 2 or ref.dtype != np.float64 or len(x) != len(ref) or not len(x):
        raise ValueError("expected matched FP32 input and FP64 reference rows")
    vector_hash = hashlib.sha256()
    for row in x:
        vector_hash.update(np.ascontiguousarray(row))
    evidence = {}
    for name, path in (("explicit", direct), ("graph", graph)):
        lines = (path / "worker.log").read_text().splitlines()
        def records(tag):
            return [json.loads(line[len(tag)+1:]) for line in lines if line.startswith(tag+" ")]
        published, = records("PRODUCT_FILE")
        delivered, = records("PRODUCT_DELIVERY")
        mode = delivered["direction"]
        out = path / "products.npy"
        sha = file_digest(out)
        if (sha != published["sha256"] or sha != delivered["sha256"] or
                published["reference_checked"] is not False or delivered["reference_checked"] is not False
                or published["direction"] != mode or published["shape"] != list(ref.shape)
                or not out.stat().st_size == delivered["bytes"] == published["bytes"]):
            raise ValueError(f"{name}: published and downloaded product metadata disagree")
        product = np.load(out, mmap_mode="r", allow_pickle=False)
        if product.dtype != np.float32 or product.shape != ref.shape:
            raise ValueError(f"{name}: unexpected product")
        for v, expected in zip(product, ref):
            for start in range(0, v.size, 131072):
                idx = slice(start, start+131072)
                if not np.isfinite(v[idx]).all() or not np.array_equal(v[idx], expected[idx]):
                    raise ValueError(f"{name}: wrong output near index {start}")
        if name == "explicit":
            hashes = [s.split()[1] for s in lines if s.startswith("DIRECT_INPUT_SHA256 ")]
            groups = records("DIRECT_APPLY")
            ids = [i for r in groups for i in r["vectors"]]
            if (hashes != [file_digest(inputs)] or any(r["reference_checked"] is not False for r in groups)
                    or mode not in ("gv", "gtw")):
                raise ValueError("explicit input identity or timing mode disagrees")
        else:
            layout, = records("QUERY_LAYOUT")
            groups = records("QUERY_APPLY")
            ids = [r["vector"] for r in groups]
            if (layout["vectors_sha256"] != vector_hash.hexdigest() or layout["expected_sha256"] is not None
                    or records("QUERY_REP") or mode != {"gv": "down", "gtw": "up"}[evidence["explicit"]["direction"]]):
                raise ValueError("graph input identity, direction or timing mode disagrees")
        if ids != list(range(len(x))) or any(r["direction"] != mode for r in groups):
            raise ValueError(f"{name}: input rows were skipped, repeated or reordered")
        opened, ready, from_start, download, total = (delivered[k] for k in
            ("session_open_s","session_ready_to_download_s","session_start_to_download_s","download_s","launcher_to_file_s"))
        if not (0 <= download <= ready <= from_start <= total and abs(from_start-ready-opened) <= 1e-6):
            raise ValueError(f"{name}: inconsistent delivery clocks")
        evidence[name] = dict(direction=mode, sha256=sha, session_open_s=opened, session_ready_to_download_s=ready,
                              session_start_to_download_s=from_start, download_s=download, launcher_to_file_s=total)
    return dict(rows=len(x), outputs=ref.shape[1], input_sha256=vector_hash.hexdigest(), **evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    for cmd, names in (("prepare", ("query","inputs","destination")), ("check", ("inputs","reference","direct","graph"))):
        sub = commands.add_parser(cmd)
        for name in names:
            sub.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.operation == "prepare":
        prepare(args.query, args.inputs, args.destination)
    else:
        print("PRODUCT_REQUEST_PAIR", json.dumps(audit(args.inputs, args.reference, args.direct, args.graph)))
