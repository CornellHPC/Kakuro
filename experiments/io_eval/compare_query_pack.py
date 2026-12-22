"""Benchmark DOWN grouping on real mutation weights in reduced graph-node order.

This isolates host indexing. Device placement and transfers are measured separately
by launch_dld.py --down-queries ... --query-pack paired-compact --solves 30.
"""
import argparse
import hashlib
import json
from itertools import permutations
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "trsv/dld"))
import dld_io
from down_query import GroupedPack


def compare(query, library, threads, pairs):
    if not dld_io.load_native(str(library.resolve())):
        raise RuntimeError(f"cannot load {library}")
    threads = dld_io.set_threads(threads)
    with np.load(query, allow_pickle=False) as z:
        if str(z["direction"] if "direction" in z else "down") != "down":
            raise ValueError("expected a mutation-to-haplotype query")
        mut, vectors = z["mut_node_new"], np.ascontiguousarray(z["vectors"])
    if (mut.ndim != 1 or mut.dtype.kind != "i" or np.any(mut < -1)
            or vectors.ndim != 2 or vectors.shape[1] != len(mut) or vectors.dtype != np.float32
            or not len(vectors) or pairs < len(vectors) or not np.isfinite(vectors).all()):
        raise ValueError("invalid mutation selectors, inputs or pair count")
    nodes, slots = np.unique(mut, return_inverse=True)
    if len(nodes) and nodes[0] == -1:
        words = len(nodes) - 1
        slots = (slots - 1) % len(nodes)
    else:
        words = len(nodes)
    slots = slots.reshape(-1)
    packers = {}
    labels = ("original", "grouped", "compact")
    # Reverse the build order on the second pass as each setup touches the same keys.
    for trial, order in enumerate((labels, labels[::-1], labels[1:]+labels[:1],
                                   (labels[1:]+labels[:1])[::-1]), 1):
        for mode in order:
            t0 = perf_counter()
            obj = GroupedPack(slots, words, compact=mode == "compact", use_buckets=mode != "original")
            sec = perf_counter() - t0
            print(json.dumps(dict(stage="setup", trial=trial, mode=mode, seconds=sec,
                                  index_bytes=obj.indices.nbytes + obj.offsets.nbytes)), flush=True)
            packers[mode] = obj
    for mode in ("grouped", "compact"):
        np.testing.assert_array_equal(packers["original"].indices, packers[mode].indices)
        np.testing.assert_array_equal(packers["original"].offsets, packers[mode].offsets)
    results = {mode: np.empty(words, np.float32) for mode in labels}
    # Full numerical references before timing. A bitwise check after each pair
    # also catches stale output in repeated calls on the same allocation.
    expected = []
    for v in vectors:
        ref = np.bincount(slots, weights=v, minlength=words + 1)[:words].astype(np.float32)
        expected.append(hashlib.sha256(ref).hexdigest())
        for mode in labels:
            packers[mode].pack(v, results[mode])
            np.testing.assert_array_equal(ref.view(np.uint32), results[mode].view(np.uint32))
    orders = tuple(permutations(labels))
    for i in range(pairs):
        rhs = i % len(vectors)
        # Every RHS gets all six orderings in six complete cycles of the inputs.
        order = orders[(i // len(vectors) + rhs) % len(orders)]
        for position, mode in enumerate(order):
            t0 = perf_counter()
            packers[mode].pack(vectors[rhs], results[mode])
            ms = (perf_counter() - t0) * 1000
            print(json.dumps(dict(stage="pack", pair=i+1, position=position, vector=rhs, mode=mode, ms=ms)))
        for out in results.values():
            if hashlib.sha256(out).hexdigest() != expected[rhs]:
                raise ValueError(f"incorrect packed output for vector {rhs}")
    print(json.dumps(dict(stage="validated", order="ascending_reduced_node", threads=threads,
                          words=words, mutations=len(mut), unmapped=int(np.count_nonzero(mut == -1)),
                          pairs=pairs, vectors_sha256=hashlib.sha256(vectors).hexdigest(),
                          expected_sha256=expected)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("query", type=Path)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--pairs", type=int, default=36)
    a = p.parse_args()
    if min(a.threads, a.pairs) < 1:
        p.error("positive thread and pair counts required")
    compare(a.query, a.library, a.threads, a.pairs)
