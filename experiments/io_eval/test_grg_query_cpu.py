"""Match both FP32 CPU backends to explicit products on the CSL delivery fixture."""
from contextlib import redirect_stdout
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pygrgl
from scipy import sparse

from benchmark_grg_query_cpu import benchmark


def small_fixture(root):
    native = root / "fixture.grg"
    # These three leaves are in biological order. The separate CSR export
    # numbers those same leaves [2, 0, 1], as in sim_product_delivery.sh.
    graph = pygrgl.MutableGRG(3, 1)
    shared = graph.make_node()
    graph.connect(shared, 1)
    graph.connect(shared, 2)
    parent = graph.make_node()
    graph.connect(parent, shared)
    graph.connect(parent, 0)
    for j, node in enumerate((parent, shared, shared, pygrgl.INVALID_NODE, 0)):
        graph.add_mutation(pygrgl.Mutation(1 + j, "T", "A"), node)
    pygrgl.save_grg(graph, str(native), False)
    edges = sparse.csr_matrix((np.ones(5), ([3, 3, 4, 5, 5], [0, 1, 2, 3, 4])), shape=(6, 6))
    sparse.save_npz(root / "fixture_A.npz", edges)
    np.savez(root / "fixture_meta.npz", level_sizes=[3, 2, 1], sample_new_ids=[2, 0, 1],
             mut_node_new=[5, 3, 3, -1, 4])
    genotype = np.array([[1,0,0,0,1], [1,1,1,0,0], [1,1,1,0,0]], dtype=np.float64)
    return genotype, np.random.default_rng(1911)


def tree_fixture(root):
    # A balanced binary tree. A node's carriers occupy a known interval in
    # the permuted leaves, giving an explicit oracle without a graph traversal.
    rng = np.random.default_rng(34)
    samples = 1024
    graph = pygrgl.MutableGRG(samples, 2)
    leaves = rng.permutation(samples)
    hap = np.empty(samples, np.int32)
    hap[leaves] = np.arange(samples)
    nodes = list(map(int, leaves))
    layer = list(range(samples))
    edges, sizes = [], [samples]
    while len(layer) > 1:
        parents = []
        for first in range(0, len(layer), 2):
            parent = graph.make_node()
            row = len(nodes)
            nodes.append(parent)
            for child in layer[first:first + 2]:
                graph.connect(parent, nodes[child])
                edges.append((row, child))
            parents.append(row)
        layer = parents
        sizes.append(len(layer))
    mut = rng.integers(-1, len(nodes), 4096, dtype=np.int32)
    mut[:7] = [-1, len(nodes) - 1, samples, samples, 0, 0, -1]
    offsets = np.r_[0, np.cumsum(sizes)]
    rows, cols = [], []
    for j, row in enumerate(mut):
        graph.add_mutation(pygrgl.Mutation(1 + j, "T", "A"), pygrgl.INVALID_NODE if row < 0 else nodes[row])
        if row >= 0:
            level = int(np.searchsorted(offsets[1:], row, side="right"))
            count = 1 << level
            start = int(row - offsets[level]) * count
            rows.extend(leaves[start:start + count])
            cols.extend([j] * count)
    pygrgl.save_grg(graph, str(root / "fixture.grg"), False)
    parent_rows, child_cols = np.array(edges).T
    adjacency = sparse.csr_matrix((np.ones(len(edges), bool), (parent_rows, child_cols)), shape=(len(nodes),) * 2)
    sparse.save_npz(root / "fixture_A.npz", adjacency)
    np.savez(root / "fixture_meta.npz", level_sizes=sizes, mut_node_new=mut, sample_new_ids=hap)
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(samples, len(mut))), rng


def compare(root, build, directions, low, high):
    genotype, rng = build(root)
    for direction in directions:
        matrix = genotype if direction == "down" else genotype.T
        v = rng.integers(low, high, size=(5, matrix.shape[1])).astype(np.float32) / 8
        v[1] = 0
        v[4] = -v[0]
        expected = (matrix @ v.T).T
        query, bad = root / (direction + ".npz"), root / (direction + "-bad.npz")
        np.savez(query, direction=direction, vectors=v, expected=expected)
        changed = expected.copy()
        changed[-1, -1] += 1
        np.savez(bad, direction=direction, vectors=v, expected=changed)
        arrays, digests = [], []
        for backend, source in (("pygrgl", root / "fixture.grg"), ("scipy-export", root / "fixture")):
            output = root / f"{backend}-{direction}.npy"
            with redirect_stdout(io.StringIO()):
                summary = benchmark(source, query, 30, output, backend)
            assert summary["exact"] and summary["independent_inputs"] == 5 and summary["solves"] == 30
            actual = np.load(output, allow_pickle=False)
            assert actual.dtype == np.float32
            np.testing.assert_array_equal(actual, expected)
            before = output.read_bytes()
            with redirect_stdout(io.StringIO()), np.testing.assert_raises_regex(ValueError, "wrong .* product"):
                benchmark(source, bad, 5, output, backend)
            assert output.read_bytes() == before
            arrays.append(actual)
            digests.append(hashlib.sha256(before).hexdigest())
        different = arrays[0].view(np.uint32) != arrays[1].view(np.uint32)
        assert np.all(arrays[0][different] == 0) and np.all(arrays[1][different] == 0)
        if build is small_fixture:
            assert digests[0] == digests[1]
        print("CPU_QUERY_PARITY", build.__name__, direction, int(different.sum()), *digests)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        compare(root, small_fixture, ("down", "up"), -19, 20)
        tree = root / "tree"
        tree.mkdir()
        compare(tree, tree_fixture, ("up", "down"), -16, 17)
