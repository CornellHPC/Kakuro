"""Check the UP product used by Mikado's diploid, intercept-only association benchmark.

This four-person fixture has complete diploid genotypes, no covariates and exact
sample variances. The chip supplies the allele count and dosage–phenotype product.
The host supplies the squared dosage sum from the known fixture and fits each SNP.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse, stats


# Columns are variants in original order. Each adjacent pair of rows is one person.
GENOTYPES = np.array([[1, 1, 0, 0, 0, 0, 0, 0],
                      [1, 0, 1, 0, 0, 0, 0, 0],
                      [1, 0, 0, 0, 1, 0, 1, 0],
                      [0, 0, 1, 1, 0, 0, 1, 0]], dtype=np.uint8).T
PHENOTYPE = np.array([1., 1., 3., 5.])


def prepare(root):
    root.mkdir()
    samples, variants = GENOTYPES.shape
    nodes = np.arange(samples, samples + variants)
    haplotypes, mutation = np.nonzero(GENOTYPES)
    rows = nodes[mutation]
    edges = sparse.csr_matrix((np.ones(len(rows)), (rows, haplotypes)), shape=(samples + variants,) * 2)
    sparse.save_npz(root / "graph.npz", edges)
    np.save(root / "cutoffs.npy", [0, samples, samples + variants])
    np.save(root / "outputs.npy", nodes)
    vectors = np.stack([np.ones(samples), np.repeat(PHENOTYPE, 2)]).astype(np.float32)
    np.savez(root / "query.npz", direction="up", mut_node_new=nodes,
             sample_new_ids=np.arange(samples), vectors=vectors)


def fixture_graph():
    import pygrgl

    graph = pygrgl.MutableGRG(len(GENOTYPES), 2)
    for j, carriers in enumerate(GENOTYPES.T):
        node = graph.make_node()
        for hap in np.flatnonzero(carriers):
            graph.connect(node, int(hap))
        graph.set_num_individual_coals(node, int(carriers[::2] @ carriers[1::2]))
        graph.add_mutation(pygrgl.Mutation(10 + j, "T", "A"), node)
    return graph


def upstream_reference():
    from grapp.assoc import linear_assoc_no_covar

    return linear_assoc_no_covar(fixture_graph(), PHENOTYPE, dist="sample", return_raw=True)


def check(path, use_upstream):
    results = np.load(path, allow_pickle=False)
    dosage = GENOTYPES[::2].astype(np.float64) + GENOTYPES[1::2]
    if results.dtype != np.float32 or results.shape != (2, dosage.shape[1]):
        raise ValueError("expected two FP32 products in original variant order")
    count, cross = results.astype(np.float64)
    np.testing.assert_array_equal(count, dosage.sum(axis=0))
    np.testing.assert_array_equal(cross, dosage.T @ PHENOTYPE)

    # Each copy of a homozygous alternate allele contributes to the same dosage.
    # Its square is four. Allele counts alone cannot supply this moment.
    squares = np.sum(dosage**2, axis=0)
    n = len(PHENOTYPE)
    ssx = squares - count**2 / n
    ssy = np.sum((PHENOTYPE - PHENOTYPE.mean())**2)
    sxy = cross - count * PHENOTYPE.mean()
    slope = sxy / ssx
    intercept = PHENOTYPE.mean() - slope * count / n
    sse = ssy - slope * sxy
    stderr = np.sqrt(sse / ((n - 2) * ssx))
    t = slope / stderr
    p = 2 * stats.t.sf(np.abs(t), n - 2)
    computed = dict(COUNT=count, BETA=slope, B0=intercept, SE=stderr, R2=1-sse/ssy, T=t, P=p)
    for j, x in enumerate(dosage.T):
        ref = stats.linregress(x, PHENOTYPE)
        np.testing.assert_allclose([slope[j], intercept[j], stderr[j], p[j], computed["R2"][j]],
                                   [ref.slope, ref.intercept, ref.stderr, ref.pvalue, ref.rvalue**2],
                                   atol=1e-13, rtol=1e-13)
    if use_upstream:
        frame = upstream_reference()
        for name, values in computed.items():
            np.testing.assert_allclose(values, frame[name], atol=1e-13, rtol=1e-13)
    return dict(individuals=n, haplotypes=len(GENOTYPES), variants=len(count), fp32_products=2,
                count=count.tolist(), phenotype_product=cross.tolist(), dosage_squares=squares.tolist(),
                beta=slope.tolist(), p=p.tolist(), scipy_checked=True, grapp_checked=use_upstream)


def paired_inputs(path):
    weights = np.load(path, allow_pickle=False, mmap_mode="r")
    if weights.ndim != 2 or not weights.flags.c_contiguous or weights.shape[1] % 2 or not min(weights.shape):
        raise ValueError("expected contiguous rows with two ordered haplotypes per person")
    if weights.dtype not in (np.int8, np.float32) or not np.isfinite(weights).all():
        raise ValueError("expected finite int8 or FP32 weights")
    return dict(individuals=weights.shape[1] // 2, sha256=hashlib.sha256(weights).hexdigest(),
                pairs_with_unequal_weights=[int(np.count_nonzero(v[::2] != v[1::2])) for v in weights],
                nonzero_weights=[int(np.count_nonzero(v)) for v in weights])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare").add_argument("output", type=Path)
    sub.add_parser("audit-inputs").add_argument("weights", type=Path)
    audit = sub.add_parser("check")
    audit.add_argument("products", type=Path)
    audit.add_argument("--grapp", action="store_true", help="check all seven output columns against Mikado v0.2's GRApp")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.output)
    elif args.action == "audit-inputs":
        print("GWAS_INPUT_PAIRS", json.dumps(paired_inputs(args.weights)))
    else:
        print("GWAS_PRODUCT_CHECK", json.dumps(check(args.products, args.grapp)))
