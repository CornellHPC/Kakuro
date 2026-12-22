"""Compare FP64 checks with a saved dld_pca.py baseline on a real GRG prefix."""
import argparse
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from compare_plan_order import load_prefix
from dld_pca import MirrorOp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("baseline", type=Path, help="original dld_pca.py, e.g. from d3e6086")
    parser.add_argument("--chromosome", required=True, type=int)
    parser.add_argument("--edges", type=int, default=4_000_000)
    a = parser.parse_args()
    spec = spec_from_file_location("baseline_pca", a.baseline)
    baseline = module_from_spec(spec)
    spec.loader.exec_module(baseline)
    graph, _, _, _, mapped = load_prefix(a.build, a.edges, 2_400_000)
    cfg = json.loads((a.build / "artifact_path.json").read_text())["matrix"]
    cuts = np.minimum(np.load(a.build / cfg["cutoffs"]), graph.shape[0])
    height = np.repeat(np.arange(len(cuts) - 1), np.diff(cuts))
    samples = np.flatnonzero(np.diff(graph.indptr) == 0)
    weights = np.load(a.build / cfg["fused_scale"], mmap_mode="r")[:graph.shape[0]]
    params = (graph, height, samples, np.flatnonzero(mapped), weights)
    ops = {"original": baseline.MirrorOp(*params), "reuse": MirrorOp(*params)}
    vectors = np.random.default_rng(73).standard_normal((8, len(samples))).astype(np.float32).astype(np.float64)
    vectors[2:4] = np.array([[0], [1]])
    expected = np.stack([ops["original"].centered(v) for v in vectors])
    assert np.any(expected) and np.all(expected[2:4] == 0)
    digest = hashlib.sha256(expected.view(np.uint8)).hexdigest()
    answer = np.empty_like(expected)
    for mode in ("original", "reuse", "reuse", "original") * 2:
        start = perf_counter()
        for col, vector in enumerate(vectors):
            answer[col] = ops[mode].centered(vector)
        seconds = perf_counter() - start
        if not np.array_equal(answer, expected):
            raise ValueError("double-precision products differ from the original operator")
        print(json.dumps(dict(chromosome=a.chromosome, nnz=int(graph.nnz), levels=int(height.max()) + 1,
                              samples=len(samples), mode=mode, vectors=len(vectors),
                              seconds=seconds, sha256=digest)), flush=True)


if __name__ == "__main__":
    main()
