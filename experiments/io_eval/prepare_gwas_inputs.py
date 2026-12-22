"""Prepare one complete-data diploid GWAS request and its independent original-GRG reference.

The trusted control is a signed haplotype query already verified against the explicit
export. Only its physical selectors go into the new device request. The ground truth
and dosage moments stay on the caller. Inputs and outputs are in original variant order.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


def hash_array(values):
    return hashlib.sha256(np.ascontiguousarray(values)).hexdigest()


def save_bundle(output, mut, hap, y, counts, squares, cross, report):
    report["selector_sha256"] = dict(mutation=hash_array(mut), haplotype=hash_array(hap))
    with TemporaryDirectory(dir=output.parent) as tmp:
        bundle = Path(tmp) / "request"
        bundle.mkdir()
        np.savez(bundle / "selectors.npz", mut_node_new=mut, sample_new_ids=hap)
        for name, arr in (("phenotype", y), ("counts", counts), ("squares", squares), ("cross", cross)):
            np.save(bundle / (name + ".npy"), arr, allow_pickle=False)
        (bundle / "reference.json").write_text(json.dumps(report, indent=2) + "\n")
        bundle.rename(output)


def prepare(graph, control, output, seed=0, phenotype=None):
    import pygrgl

    n, m = graph.num_individuals, graph.num_mutations
    if graph.ploidy != 2 or graph.num_samples != 2 * n or n < 3:
        raise ValueError("this regression requires at least three diploid individuals")
    if graph.has_missing_data or not graph.has_individual_coals:
        raise ValueError("this regression requires complete genotypes and observed individual coalescences")
    if output.exists():
        raise FileExistsError(output)
    up = pygrgl.TraversalDirection.UP
    start = perf_counter()
    with np.load(control, allow_pickle=False) as old:
        if old["direction"].item() != "up":
            raise ValueError("expected a verified UP query as the ordering control")
        mut, hap = old["mut_node_new"], old["sample_new_ids"]
        codes = old["vectors"][0]
        if (len(mut), len(hap), codes.shape) != (m, 2 * n, (2 * n,)) or not (codes.min() < 0 < codes.max()):
            raise ValueError("ordering control does not describe this cohort and a signed input")
        target = old["expected"][0]
    recovered = pygrgl.matmul(graph, codes.astype(np.float64)[None, :], up)[0]
    if target.dtype != np.float64 or not np.array_equal(target, recovered):
        raise ValueError("original graph does not reproduce the explicit signed product in variant order")
    identity_s = perf_counter() - start
    order_hash = hash_array(recovered)
    del recovered, target
    original = np.random.default_rng(seed).standard_normal(n) if phenotype is None else np.load(phenotype, allow_pickle=False)
    if original.shape != (n,) or original.dtype.kind not in "fi":
        raise ValueError("supply one real phenotype per individual in the original cohort order")
    y = np.asarray(original, dtype=np.float32)
    if not np.isfinite(y).all() or y.max() == y.min():
        raise ValueError("phenotypes must be finite and nonconstant at the device precision")
    ones = np.ones((1, 2 * n), dtype=np.int32)
    start = perf_counter()
    counts = pygrgl.matmul(graph, ones, up)[0]
    squares = pygrgl.matmul(graph, ones, up, init="xtx")[0]
    cross = pygrgl.matmul(graph, y.astype(np.float64)[None, :], up, by_individual=True)[0]
    moments_s = perf_counter() - start
    if counts.shape != (m,) or counts.dtype != np.int32 or squares.shape != (m,) or squares.dtype != np.int32:
        raise ValueError("unexpected count or dosage-square representation")
    if cross.shape != (m,) or cross.dtype != np.float64 or not np.isfinite(cross).all():
        raise ValueError("invalid independent phenotype product")
    # For dosages 0, 1, 2, square-count is twice the number of alternate homozygotes.
    for begin in range(0, m, 262144):
        c, s = counts[begin:begin+262144].astype(np.int64), squares[begin:begin+262144].astype(np.int64)
        twice_hom = s - c
        if (np.any((c < 0) | (c > 2*n) | (twice_hom < 0) | (twice_hom > c) | (twice_hom % 2 != 0))
                or np.any(c - twice_hom//2 > n)):
            raise ValueError("inconsistent exact diploid dosage moments")

    report = dict(individuals=n, haplotypes=2*n, variants=m, nodes=graph.num_nodes,
                  edges=graph.num_edges, missing=graph.has_missing_data, coals=graph.has_individual_coals,
                  seed=seed if phenotype is None else None, control_sha256=order_hash,
                  phenotype_sha256=hash_array(y), max_phenotype_rounding=float(np.max(np.abs(y.astype(np.float64)-original))),
                  counts_sha256=hash_array(counts), squares_sha256=hash_array(squares), cross_sha256=hash_array(cross),
                  variants_with_homozygotes=int(np.count_nonzero(squares != counts)),
                  identity_s=identity_s, reference_products_s=moments_s)
    save_bundle(output, mut, hap, y, counts, squares, cross, report)
    return report


if __name__ == "__main__":
    import pygrgl

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("graph", type=Path)
    p.add_argument("verified_query", type=Path)
    p.add_argument("output", type=Path, help="new private directory")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--seed", type=int, default=0, help="Mikado's generated per-individual normal phenotype")
    source.add_argument("--phenotype", type=Path, help="complete person-ordered real NPY")
    a = p.parse_args()
    graph = pygrgl.load_immutable_grg(str(a.graph))
    print("GWAS_INPUT_REFERENCE", json.dumps(prepare(graph, a.verified_query, a.output, a.seed, a.phenotype)))
