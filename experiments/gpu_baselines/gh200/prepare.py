"""Validate a source GRG, a benchmark artifact, or a public level-ordered NPZ export."""

import argparse
import itertools
from pathlib import Path

import numpy as np

from benchmark import GRAPHS, QUERIES, checked_weights, digest, require_equal, sha256

# A supplied pre-converted file must be one of the measured operators.
# Fresh conversions are bound to their source files instead, since serialization
# may vary across software versions.
ARTIFACTS = {
    "chr1_1M": "c56ccdfc18b6e15d347f15b56496a92db5dc33e3c99cac19739ded9bcffed660",
    "chr1_400k": "f401404b6ddce4b1d13a9f1ace082190ffef70d7307bec2336a8961850c321e7",
    "chr21_400k": "16b8939f14ca9a9679c2eae1b5d628c4de7a04215ec24f597bc6c2bfb98fbefd",
    "kgp_chr1": "0ef5a23acaf5783b79e28c2212822d62bdeea628d76067fd489c3c8870fa9dc5",
    "kgp_chr21": "9357143e9a16adc69f614299d806fc9257de900aaf9ec96fcb1fc97090c3978e",
}
REFERENCE = "530bf6a3be2a12453ebf29f0079e382229cb552a5c402f47f4377553b034f0f5"
# SHA-256 of the original unreduced adjacency and metadata files, then edge count.
PUBLIC = {
    "kgp_chr1": (
        "187617befbe548232be8479cc7e8c68411ab26ed96688972e055f58215bc1ac7",
        "431c44108ecf04cf6a974e0077ff4af0ca3d599cb8952d03d5aeca2699c445d1",
        95697894,
    ),
    "kgp_chr21": (
        "ba8e1f82da3156585a8f65105caf19ceb6fe29e835cfe48749dbddb2b511c930",
        "e05961a044175d733000081bc5637601c9a313c6d99c2fb36ac842f7cb690618",
        20626977,
    ),
}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def build_public(graph, folder, out):
    """Rebuild only the numerical map. These exports lack variant annotations."""
    import scipy.sparse as sp
    from pygrgl_spmv.grg import _build_init_biases
    from pygrgl_spmv.grg.artifact import save_grg_spmv
    from pygrgl_spmv.grg.compile import CompiledOperatorState

    meta = GRAPHS[graph]["grg_digests"] if graph in GRAPHS else QUERIES[graph]
    a_hash, meta_hash, edges = PUBLIC[graph]
    adj = folder / f"{graph}_A.npz"
    mapping = folder / f"{graph}_meta.npz"
    require_equal(sha256(adj), a_hash, "adjacency hash")
    require_equal(sha256(mapping), meta_hash, "metadata hash")
    A = sp.load_npz(adj)
    n, m, k = [meta[x] for x in ("samples", "mutations", "nodes")]
    check(A.shape == (k, k) and A.nnz == edges and (A.data == 1).all(), "adjacency")
    A.sort_indices()
    check(A.has_canonical_format, "duplicate edges")
    with np.load(mapping) as f:
        perm, inv, mut, sizes, heights = [
            f[key] for key in ("perm", "inv", "mut_node_new", "level_sizes", "heights")
        ]
        check(np.array_equal(f["sample_new_ids"], np.arange(n)), "sample map")
    check(np.array_equal(inv[perm], np.arange(k)), "permutation")
    check(np.array_equal(perm[:n], np.arange(n)), "sample order")
    check(np.array_equal(heights, np.repeat(np.arange(len(sizes)), sizes)), "levels")
    check(mut.shape == (m,) and mut.min() >= 0 and mut.max() < k, "mutation map")
    offsets = np.r_[0, sizes.cumsum()].astype(np.int32)
    check(offsets[1] == n and offsets[-1] == k, "level boundaries")
    blocks = []
    counts = np.zeros(k, dtype="<i4")
    counts[:n] = 1
    # Each block reads only earlier levels. Propagate ones before trusting the mutation map.
    for i, (start, end) in enumerate(itertools.pairwise(offsets)):
        rows = A[start:end]
        check(not rows.nnz or rows.indices.max() < start, "level dependency")
        if i:
            counts[start:end] = rows @ counts
        blocks.append([rows[:, offsets[j] : offsets[j + 1]] for j in range(i)])
    check(sum(b.nnz for row in blocks for b in row) == A.nnz, "edge total")
    if graph == "kgp_chr21":
        require_equal(digest(counts[mut]), meta["allele_counts_int32_sha256"], "carriers")
    else:
        scale = checked_weights(counts[mut], meta)
        ref_path = folder / "ref_std.npz"
        require_equal(sha256(ref_path), REFERENCE, "reference")
        with np.load(ref_path) as ref:
            check(np.array_equal(ref["x_rows"], np.arange(n)), "reference sample order")
            for j in (0, 29):
                v, lam = ref["vec"][:, j], ref["lam"][j]
                b = np.zeros(k)
                b[:n] = v - v.mean()
                for i in range(1, len(blocks)):
                    lo, hi = offsets[i : i + 2]
                    b[lo:hi] = A[lo:hi] @ b
                z = np.bincount(mut, weights=scale * b[mut], minlength=k)
                for i in range(len(blocks) - 1, 0, -1):
                    lo, hi = offsets[i : i + 2]
                    z += A[lo:hi].T @ z[lo:hi]
                y = z[:n] - z[:n].mean()
                err = np.linalg.norm(y - lam * v) / (lam * np.linalg.norm(v))
                print("Independent operator reference", j + 1, "relative residual", err)
                check(err < 1e-8, "reference eigenpair mismatch")
    # Only the numerical operator is reconstructed. No genotype variant annotations.
    sel = sp.csr_matrix((np.ones(m, np.uint8), mut, np.arange(m + 1, dtype=np.int32)), shape=(m, k))
    empty = np.empty(0, np.uint8)
    off = np.zeros(m + 1, np.uint32)
    state = CompiledOperatorState(
        A_blocks=blocks,
        level_offsets=offsets,
        node_perm=perm,
        inv_node_perm=inv,
        sel_mut=sel,
        sel_miss=sp.csr_matrix((m, k), dtype=np.uint8),
        num_samples=n,
        num_mutations=m,
        num_nodes=k,
        ploidy=2,
        num_individuals=n // 2,
        num_edges=A.nnz,
        has_missing_data=False,
        sample_to_individual=np.arange(n, dtype=np.int32) // 2,
        mutation_positions=np.full(m, np.nan),
        mutation_times=np.full(m, np.nan),
        mutation_alleles=empty,
        mutation_allele_offsets=off,
        mutation_ref_alleles=empty,
        mutation_ref_allele_offsets=off,
        coalescence_counts=None,
    )
    _build_init_biases(state, np.dtype(np.float64))
    save_grg_spmv(state, out)


def prepare(graph, source, target):
    if source.suffix == ".grg_spmv":
        require_equal(sha256(source), ARTIFACTS[graph], "preconverted operator")
        return source
    if target.exists():
        raise FileExistsError(target)
    if source.is_dir() and graph in PUBLIC:
        build_public(graph, source, target)
    elif source.suffix == ".grg":
        expected = (
            GRAPHS[graph]["grg_digests"]["file_sha256"]
            if graph in GRAPHS
            else QUERIES[graph]["grg_sha256"]
        )
        require_equal(sha256(source), expected, "source GRG")
        from pygrgl_spmv import simple_convert

        simple_convert(str(source), str(target))
    else:
        raise ValueError("Expected a .grg, .grg_spmv or a public NPZ directory")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", choices=sorted(ARTIFACTS))
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path, help="Fresh job output directory")
    args = parser.parse_args()
    artifact = prepare(args.graph, args.source, args.directory / (args.graph + ".grg_spmv"))
    # A separate digest file avoids parsing compiler messages on stdout.
    value = ARTIFACTS[args.graph] if artifact == args.source else sha256(artifact)
    (args.directory / "artifact.sha256").write_text(value + "  " + str(artifact) + "\n")
