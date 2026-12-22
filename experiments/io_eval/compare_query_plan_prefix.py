"""Time complete standalone UP or DOWN host planning on a closed prefix of its own graph."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from scipy import sparse

from compare_plan_order import fingerprint, prefix
from compile_dld import make_plan


def inputs(build, destination, edge_limit, row_limit):
    cfg = json.loads((build / "artifact_path.json").read_text())
    matrix, plan = cfg["matrix"].copy(), cfg["plan"].copy()
    if plan.get("mirror") or matrix.get("fused") or not matrix.get("file") or not matrix.get("outputs"):
        raise ValueError("provide a standalone genotype-query build with a graph and output selectors")
    with ZipFile(build / matrix["file"]) as z:
        ptr = prefix(z, "indptr", row_limit + 1)
        k = int(np.searchsorted(ptr, edge_limit, side="right")) - 1
        edges = int(ptr[k])
        col = prefix(z, "indices", edges)
        data = prefix(z, "data", edges)
        if not edges or col.min() < 0 or col.max() >= k or not np.all(data == 1):
            raise ValueError("expected a nonempty closed binary graph prefix")
        G = sparse.csr_matrix((data, col, ptr[:k+1]), shape=(k, k))
        sparse.save_npz(destination / "graph.npz", G, compressed=False)
    cut = np.load(build / matrix["cutoffs"], allow_pickle=False)
    np.save(destination / "cut.npy", np.r_[cut[cut < k], k])
    outputs = np.load(build / matrix["outputs"], mmap_mode="r", allow_pickle=False)
    np.save(destination / "output.npy", outputs[(outputs >= 0) & (outputs < k)])
    matrix.update(file=str(destination / "graph.npz"), cutoffs=str(destination / "cut.npy"),
                  outputs=str(destination / "output.npy"))
    if plan.get("schedule"):
        with ZipFile(build / plan["schedule"]) as z:
            pi, rnd = (prefix(z, name, k) for name in ("pi", "rnd"))
        if len(pi) != k or len(rnd) != k:
            raise ValueError("schedule does not cover this prefix")
        np.savez(destination / "schedule.npz", pi=pi, rnd=rnd, spec="prefix of compiled schedule")
        plan["schedule"] = str(destination / "schedule.npz")
        plan.pop("schedule_md5", None)  # The full schedule's digest belongs to the original artifact.
    return matrix, plan, k, edges


def compare(build, chromosome, edge_limit, row_limit):
    os.environ["DLD_PLAN_BUCKETS"] = "1"
    with TemporaryDirectory() as tmp:
        matrix, options, k, edges = inputs(build, Path(tmp), edge_limit, row_limit)
        graph_hash = None
        for trial, mode in enumerate(("control", "csr", "csr", "control") * 2, 1):
            enabled = mode == "csr"
            os.environ["DLD_PLAN_SLOTS"] = os.environ["DLD_PLAN_BOUNDS"] = str(int(enabled))
            output = StringIO()
            with redirect_stdout(output):
                t0 = perf_counter()
                system, plan, _ = make_plan(dict(matrix), dict(options))
                seconds = perf_counter() - t0
            digest = sha256()
            fingerprint(vars(plan), digest)
            current = digest.hexdigest()
            if graph_hash is not None and current != graph_hash:
                raise ValueError("changed standalone plan")
            graph_hash = current
            logs = output.getvalue()
            slots, bounds = "CSR row slots:" in logs, "CSR chunk bounds:" in logs
            if bounds != enabled or (not enabled and slots) or (system["K"], system["nnz"]) != (k, edges):
                raise ValueError("wrong planner or graph prefix")
            print(json.dumps(dict(chromosome=chromosome, direction="down" if matrix["down"] else "up",
                                  mode=mode, trial=trial, seconds=seconds, edges=edges, rows=k, grid=plan.S,
                                  rounds=plan.NR, row_slots_used=slots, chunk_bounds_used=bounds,
                                  column_bucket_used="stable bucket order:" in logs, plan_sha256=current)), flush=True)
            del system, plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--chromosome", type=int, required=True)
    parser.add_argument("--max-edges", type=int, default=4_000_000)
    parser.add_argument("--max-rows", type=int, default=2_500_000)
    args = parser.parse_args()
    if min(args.max_edges, args.max_rows) < 1:
        parser.error("positive edge and row limits required")
    compare(args.build.resolve(), args.chromosome, args.max_edges, args.max_rows)
