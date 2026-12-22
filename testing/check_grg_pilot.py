"""Validate two mutation tiles against independent, level-ordered GRG traversals.

--adjacency, --cutoffs and --selectors must come from the same graph export.
Use the original unreduced export to test two mutations sharing a biological
node. The direct tiles have local indices; the starts identify their global IDs.
Writes reference vectors/output only after all checks pass.
"""
import argparse

import numpy as np
from scipy import sparse


def shared_pair(matrix, mut_nodes):
    degree = np.bincount(matrix.indices, minlength=matrix.shape[1])
    seen = {}
    for col in np.flatnonzero((degree > 0) & (mut_nodes >= 0)):
        node = int(mut_nodes[col])
        if node in seen:
            return seen[node], int(col)
        seen[node] = int(col)
    raise ValueError("No shared mapped node has two observed mutation columns. "
                     "Select a wider or different real tile or more haplotypes.")


def vectors(matrix, pair, seed):
    n, m = matrix.shape
    rng = np.random.default_rng(seed)
    labels = ["signed_a", "zero", "signed_b", "onehot", "shared_node"]
    v = np.zeros((len(labels), m), dtype=np.float32)
    w = np.zeros((len(labels), n), dtype=np.float32)
    for i in (0, 2):
        v[i] = rng.integers(-3, 4, m)
        w[i] = rng.integers(-3, 4, n)
    i, j = pair
    carriers = matrix[:, [i]].nonzero()[0]
    v[3, i] = 1
    w[3, carriers[0]] = 1
    v[4, [i, j]] = [2, -3]
    w[4, carriers] = 1
    return np.array(labels), v, w


def traverse(adjacency, cutoffs, starts, ends, weights, down):
    """Solve each level with SciPy FP64, outside the device's packer and layout."""
    values = np.zeros((adjacency.shape[0], weights.shape[0]), dtype=np.float64)
    assigned = starts >= 0
    np.add.at(values, starts[assigned], weights[:, assigned].T)
    levels = zip(cutoffs[:-1], cutoffs[1:])
    if down:
        levels = reversed(list(levels))
    for lo, hi in levels:
        first, last = adjacency.indptr[[lo, hi]]
        if first == last:
            continue
        indices = adjacency.indices[first:last]
        if indices.min() < 0 or indices.max() >= lo:
            raise ValueError(f"Invalid dependency in GRG level [{lo},{hi})")
        block = sparse.csr_matrix(
            (adjacency.data[first:last], indices, adjacency.indptr[lo:hi+1] - first),
            shape=(hi-lo, lo),
        )
        if down:
            values[:lo] += block.T @ values[lo:hi]
        else:
            values[lo:hi] += block @ values[:lo]
    valid = ends >= 0
    selected = np.zeros((len(ends), weights.shape[0]), dtype=np.float64)
    selected[valid] = values[ends[valid]]
    return selected.T


def require_equal(label, direct, graph):
    if direct.shape != graph.shape:
        raise ValueError(f"{label} output shape mismatch {direct.shape} vs {graph.shape}")
    errors = np.flatnonzero(direct != graph)
    if errors.size:
        i = int(errors[0])
        raise ValueError(f"{label}: {len(errors)} mismatches, first local output {i}: "
                         f"direct={direct[i]}, graph={graph[i]}")


def verify_carriers(matrix, adjacency, cutoffs, hap_nodes, mut_nodes):
    """Compare every selected haplotype's carrier bit for every selected mutation.

    In a binary GRG a node sums a subset of the probe's powers of two.
    Each sum is below 2**48 and is exactly representable as float64. Three
    probe words per graph traversal keep temporary node state bounded.
    """
    bits = 48
    probes = 3
    n = len(hap_nodes)
    for start in range(0, n, probes * bits):
        positions = np.arange(min(probes * bits, n - start))
        words = 1 + positions[-1] // bits
        w = np.zeros((words, n), dtype=np.float64)
        w[positions // bits, start + positions] = np.exp2(positions % bits)
        graph = traverse(adjacency, cutoffs, hap_nodes, mut_nodes, w, down=False)
        direct = (matrix.T @ w.T).T
        for i in range(words):
            require_equal(f"carrier bits starting at local haplotype {start+i*bits}", direct[i], graph[i])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for opt in ["tile-a", "tile-b", "adjacency", "cutoffs", "selectors", "out"]:
        ap.add_argument("--" + opt, required=True)
    ap.add_argument("--hap-start", type=int, default=0)
    ap.add_argument("--mut-start-a", type=int, default=0)
    ap.add_argument("--mut-start-b", type=int,
                    help="defaults to the first mutation immediately following tile A")
    ap.add_argument("--seed", type=int, default=2907)
    args = ap.parse_args()
    a = sparse.load_npz(args.tile_a).tocsr()
    b = sparse.load_npz(args.tile_b).tocsr()
    if a.shape[0] != b.shape[0]:
        raise ValueError("Tiles have different haplotype counts")
    for tile in [a, b]:
        tile.sum_duplicates()
        if not np.all(tile.data == 1):
            raise ValueError("Pilot requires binary genotype input")
    start_b = args.mut_start_b
    if start_b is None:
        start_b = args.mut_start_a + a.shape[1]
    hap_ids = args.hap_start + np.arange(a.shape[0])
    mut_ids = np.r_[args.mut_start_a + np.arange(a.shape[1]), start_b + np.arange(b.shape[1])]
    if not len(mut_ids) or not len(hap_ids) or len(np.unique(mut_ids)) != len(mut_ids):
        raise ValueError("Both dimensions must be nonempty and tile mutation IDs must be disjoint")
    with np.load(args.selectors, allow_pickle=False) as meta:
        samples, mutations = meta["sample_new_ids"], meta["mut_node_new"]
        if min(hap_ids) < 0 or max(hap_ids) >= len(samples):
            raise ValueError("Haplotype range outside dataset")
        if min(mut_ids) < 0 or max(mut_ids) >= len(mutations):
            raise ValueError("Mutation range outside dataset")
        hap_nodes, mut_nodes = samples[hap_ids], mutations[mut_ids]
    matrix = sparse.hstack([a, b], format="csr")
    pair = shared_pair(matrix, mut_nodes)
    if (matrix[:, [pair[0]]] != matrix[:, [pair[1]]]).nnz:
        raise ValueError("Mutations on a shared graph node have different direct carriers")
    labels, v, w = vectors(matrix, pair, args.seed)
    adjacency = sparse.load_npz(args.adjacency).tocsr()
    n = adjacency.shape[0]
    if adjacency.shape != (n, n) or np.any((hap_nodes < 0) | (hap_nodes >= n)):
        raise ValueError("Invalid graph shape or haplotype-node mapping")
    if np.any((mut_nodes < -1) | (mut_nodes >= n)):
        raise ValueError("Invalid mutation-node mapping")
    cutoffs = np.load(args.cutoffs, allow_pickle=False)
    if cutoffs.ndim != 1 or cutoffs[0] != 0 or cutoffs[-1] != n or np.any(np.diff(cutoffs) <= 0):
        raise ValueError("Cutoffs do not partition the graph")
    verify_carriers(matrix, adjacency, cutoffs, hap_nodes, mut_nodes)
    gv = traverse(adjacency, cutoffs, mut_nodes, hap_nodes, v, down=True)
    gtw = traverse(adjacency, cutoffs, hap_nodes, mut_nodes, w, down=False)
    direct_gv = (matrix @ v.astype(np.float64).T).T
    direct_gtw = (matrix.T @ w.astype(np.float64).T).T
    for i, label in enumerate(labels):
        require_equal("Gv " + label, direct_gv[i], gv[i])
        require_equal("Gtw " + label, direct_gtw[i], gtw[i])
    shared = mut_ids[list(pair)]
    np.savez(args.out, labels=labels, v=v, w=w, gv=gv, gtw=gtw, hap_ids=hap_ids,
             mut_ids=mut_ids, shared_mut_ids=shared, shared_node=mut_nodes[pair[0]],
             seed=args.seed, tile_widths=[a.shape[1], b.shape[1]],
             verified_carrier_cells=len(hap_ids)*len(mut_ids))
    print(f"RESULT_PILOT_REFERENCE,rows={len(hap_ids)},cols={len(mut_ids)},nnz={matrix.nnz},"
          f"carrier_cells={len(hap_ids)*len(mut_ids)},unmapped={np.sum(mut_nodes < 0)},"
          f"shared_mutations={shared.tolist()},"
          f"shared_node={mut_nodes[pair[0]]},comparisons={2*len(labels)},max_abs_error=0,PASS")


if __name__ == "__main__":
    main()
