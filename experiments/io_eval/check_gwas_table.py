"""Cross-check an explicit diploid bundle using independent UP and DOWN solves on the original GRG adjacency."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "testing"))
from check_grg_pilot import traverse


def check(prefix, bundle):
    y, counts, squares, cross = (np.load(bundle / (key + ".npy"), mmap_mode="r", allow_pickle=False)
                                for key in ("phenotype", "counts", "squares", "cross"))
    with np.load(str(prefix) + "_meta.npz", allow_pickle=False) as z:
        hap, mut = z["sample_new_ids"], z["mut_node_new"]
        cut = np.r_[0, np.cumsum(z["level_sizes"], dtype=np.int64)]
    a = sparse.load_npz(str(prefix) + "_A.npz").tocsr()
    if (len(hap) != 2*len(y) or len(mut) != len(counts) or a.shape != (cut[-1], cut[-1])
            or min(hap) < 0 or max(hap) >= len(a.indptr)-1 or mut.min() < -1 or mut.max() >= a.shape[0]):
        raise ValueError("adjacency, metadata and cohort dimensions disagree")
    mapped = mut >= 0
    inputs = np.stack([np.ones(len(hap)), np.repeat(y.astype(np.float64), 2)])
    observed = traverse(a, cut, hap, mut[mapped], inputs, down=False)
    np.testing.assert_array_equal(observed[0], counts[mapped])
    np.testing.assert_allclose(observed[1], cross[mapped], rtol=1e-12, atol=1e-9)
    if np.any(counts[~mapped]) or np.any(squares[~mapped]) or np.any(cross[~mapped]):
        raise ValueError("unmapped variants have nonzero dosage moments")
    # Recover actual carrier pairs for variants spanning frequency and homozygosity.
    # Select real mutant alleles, including variants without homozygotes when present.
    selected = []
    for mask in (mapped & (counts > 0) & (squares == counts), mapped & (squares > counts)):
        ids = np.flatnonzero(mask)
        if len(ids):
            ranked = ids[np.argsort(counts[ids], kind="stable")]
            selected.extend(ranked[np.linspace(0, len(ranked)-1, min(4,len(ranked)), dtype=int)])
    selected = np.unique(selected).astype(np.int64)
    if not len(selected):
        raise ValueError("no nonzero variants for the carrier check")
    indicators = traverse(a, cut, mut[selected], hap, np.eye(len(selected)), down=True)
    if not np.all((indicators == 0) | (indicators == 1)):
        raise ValueError("single-variant DOWN did not produce binary carrier values")
    dosages = indicators[:, ::2] + indicators[:, 1::2]
    np.testing.assert_array_equal((dosages**2).sum(axis=1), squares[selected])
    return dict(individuals=len(y), variants=len(mut), nodes=a.shape[0], edges=a.nnz,
                counts_all_exact=True, max_abs_cross_difference=float(np.max(np.abs(observed[1] - cross[mapped]))),
                dosage_variant_ids=selected.tolist(), dosage_square_sums=squares[selected].tolist(),
                dosage_squares_exact=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix", type=Path, help="original pre-reduction _A.npz and _meta.npz prefix")
    p.add_argument("bundle", type=Path)
    a = p.parse_args()
    print("GWAS_ORIGINAL_GRAPH_CHECK", json.dumps(check(a.prefix, a.bundle)))
