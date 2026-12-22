"""Time original-order FP32 CPU graph queries using the CS-3 benchmark's inputs and FP64 answers.

Example: python benchmark_grg_query_cpu.py FILE.grg down.npz --solves 30
For the original CSR and metadata export, use --backend scipy-export with its common prefix.
A timed call starts with a host vector and ends with its original-order host result.
Repetition zero is the first call. Verification and optional NPY publication are separate.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "trsv"))
from product_output import product_writer


def load_operator(path, direction, backend):
    down = direction == "down"
    if backend == "pygrgl":
        import pygrgl
        graph = pygrgl.load_immutable_grg(str(path))
        traversal = pygrgl.TraversalDirection.DOWN if down else pygrgl.TraversalDirection.UP

        def apply(v):
            return pygrgl.matmul(graph, v, traversal)

        return apply, graph.num_samples, graph.num_mutations, graph.num_nodes, graph.num_edges

    from scipy import sparse
    adjacency = sparse.load_npz(str(path) + "_A.npz").tocsr()
    with np.load(str(path) + "_meta.npz", allow_pickle=False) as meta:
        hap, mut, sizes = meta["sample_new_ids"], meta["mut_node_new"], meta["level_sizes"]
    if sizes.ndim != 1 or sizes.dtype.kind not in "iu" or not len(sizes) or np.any(sizes < 1):
        raise ValueError("invalid level sizes in the original graph export")
    cut = np.r_[0, sizes.cumsum(dtype=np.int64)]
    n = int(cut[-1])
    if (adjacency.shape != (n, n) or hap.ndim != 1 or hap.dtype.kind not in "iu" or not len(hap)
            or hap.min() < 0 or hap.max() >= n or len(np.unique(hap)) != len(hap)
            or mut.ndim != 1 or mut.dtype.kind != "i" or not len(mut) or mut.min() < -1 or mut.max() >= n):
        raise ValueError("original graph dimensions, levels, or selectors disagree")
    edges = adjacency.nnz
    if edges and (adjacency.data.min() != 1 or adjacency.data.max() != 1):
        raise ValueError("the original graph export must contain unit-weight edges")
    matrix = adjacency.T.tocsr() if down else adjacency
    matrix = matrix.astype(np.float32, copy=False)
    del adjacency
    blocks = []
    for lo, hi in zip(cut[:-1], cut[1:]):
        first, last = matrix.indptr[[lo, hi]]
        if first == last:
            continue
        cols = matrix.indices[first:last]
        if (down and cols.min() < hi) or (not down and cols.max() >= lo):
            raise ValueError("an edge contradicts the exported level order")
        # Each level produces only its own rows, also for the transpose.
        # The index and value slices share storage with the resident CSR.
        block = sparse.csr_matrix((matrix.data[first:last], cols, matrix.indptr[lo:hi+1] - first),
                                  shape=(hi-lo, n), copy=False)
        blocks.append((slice(lo, hi), block))
    if down:
        blocks.reverse()
    # Slot -1 is isolated, giving zero for unmapped UP variants and absorbing
    # unmapped DOWN weights. Duplicate mutation selectors add in original order.
    values = np.zeros(n + 1, np.float32)

    def apply(v):
        values.fill(0)
        if down:
            np.add.at(values, mut, v[0])
        else:
            values[hap] = v[0]
        for rows, block in blocks:
            values[rows] += block @ values[:n]
        return values[hap if down else mut][None, :]

    return apply, len(hap), len(mut), n, edges


def benchmark(graph_path, query_path, solves, output=None, backend="pygrgl"):
    """Replay the strictly checked CS-3 signed/zero benchmark at one input per call."""
    start = perf_counter()
    with np.load(query_path, allow_pickle=False) as z:
        direction = z["direction"].item() if "direction" in z else "down"
        vectors, expected = np.ascontiguousarray(z["vectors"]), z["expected"]
    if direction not in ("up", "down") or backend not in ("pygrgl", "scipy-export"):
        raise ValueError("unknown graph direction or CPU backend")
    if (vectors.ndim != 2 or vectors.dtype != np.float32 or not 0 < len(vectors) <= solves
            or expected.ndim != 2 or expected.dtype != np.float64 or len(expected) != len(vectors)):
        raise ValueError("expected matching FP32 inputs and FP64 answers with at least one trial per input")
    query_read = perf_counter()
    apply, haplotypes, mutations, nodes, edges = load_operator(graph_path, direction, backend)
    loaded = perf_counter()
    inputs, outputs = (mutations, haplotypes) if direction == "down" else (haplotypes, mutations)
    if vectors.shape[1] != inputs or expected.shape[1] != outputs:
        raise ValueError("input or output width disagrees with graph direction and dimensions")
    if not all(np.isfinite(row).all() for array in (vectors, expected) for row in array):
        raise ValueError("benchmark vectors and reference products must be finite")
    ready = perf_counter()
    times, checks = [], []
    writer = (product_writer(output, expected.shape, direction, backend=backend, reference_checked=True)
              if output else nullcontext())
    with writer as write:
        for rep in range(solves + 1):
            rhs = rep % len(vectors)
            v = vectors[rhs:rhs + 1]
            before = perf_counter()
            result = apply(v)
            returned = perf_counter()
            if result.shape != (1, outputs) or result.dtype != np.float32:
                raise ValueError("CPU did not return one FP32 product in biological order")
            # Bound temporary comparison storage even on a multi-million-variant return.
            for first in range(0, outputs, 262144):
                part = slice(first, first + 262144)
                if not np.array_equal(result[0, part], expected[rhs, part]):
                    raise ValueError(f"wrong {direction} product for input {rhs}, columns starting at {first}")
            checks.append(perf_counter() - returned)
            if output and rep < len(vectors):
                write(rhs, result)
            elapsed = 1000 * (returned - before)
            if rep == 0:
                first_ms, first_from_start = elapsed, returned - start
            else:
                times.append(elapsed)
            print("CPU_QUERY_REP", json.dumps(dict(rep=rep, vector=rhs, direction=direction,
                  host_to_host_ms=elapsed, verify_s=checks[-1])), flush=True)
            del result
    complete = perf_counter()
    summary = dict(direction=direction, backend=backend, version=sys.modules["pygrgl" if backend == "pygrgl" else "scipy"].__version__,
                   graph=graph_path.name, query=query_path.name, dtype="float32",
                   system=platform.system(), machine=platform.machine(), processor=platform.processor(),
                   affinity_cpus=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                   haplotypes=haplotypes, mutations=mutations, nodes=nodes, edges=edges, solves=solves, independent_inputs=len(vectors),
                   vectors_sha256=hashlib.sha256(np.ascontiguousarray(vectors)).hexdigest(),
                   expected_sha256=hashlib.sha256(np.ascontiguousarray(expected)).hexdigest(),
                   query_read_s=query_read-start, graph_setup_s=loaded-query_read, input_check_s=ready-loaded, first_call_ms=first_ms,
                   start_to_first_host_result_s=first_from_start, host_to_host_median_ms=float(np.median(times)),
                   host_to_host_p95_ms=float(np.percentile(times, 95)), total_verify_s=sum(checks),
                   start_through_verified_replay_s=complete-start, file_written=output is not None, exact=True)
    print("RESULT_CPU_QUERY", json.dumps(summary), flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("graph", type=Path, help="original .grg file or prefix of the matched _A.npz and _meta.npz")
    p.add_argument("query", type=Path, help="the same checked query archive used on the CS-3")
    p.add_argument("--backend", choices=("pygrgl", "scipy-export"), default="pygrgl")
    p.add_argument("--solves", type=int, default=30)
    p.add_argument("--output", type=Path, help="publish one verified FP32 row per distinct input")
    a = p.parse_args()
    sources = [a.graph, a.query]
    if a.backend == "scipy-export":
        sources.extend(Path(str(a.graph) + suffix) for suffix in ("_A.npz", "_meta.npz"))
    if a.output and (not a.output.parent.is_dir() or a.output.is_dir() or
                     a.output.resolve() in {p.resolve() for p in sources}):
        p.error("choose an output file in an existing directory distinct from graph and query")
    benchmark(a.graph, a.query, a.solves, a.output, a.backend)
