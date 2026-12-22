"""Compare host-side eigenvector diagnostics using a saved FP64 PCA reference.

Run with OPENBLAS_NUM_THREADS=1. The 30 candidate columns are perturbed reference
vectors rounded to the worker's FP32 output format. The graph operator, residual
checks, SDK, and file I/O are outside the measurement.
"""
import argparse
import json
from time import perf_counter

import numpy as np


def per_component(returned, reference):
    vectors = [np.asarray(v, dtype=np.float64) for v in returned]
    rows = []
    for j, v in enumerate(vectors):
        norm = np.linalg.norm(v)
        window = reference[:, max(0, j - 2):j + 3]
        cosine = abs(v @ reference[:, j]) / (norm * np.linalg.norm(reference[:, j]))
        rows.append([norm, cosine, np.linalg.norm(reference.T @ v) / norm, np.linalg.norm(window.T @ v) / norm])
    matrix = np.column_stack(vectors)
    return np.asarray(rows), matrix.T @ matrix


def batched(returned, reference):
    matrix = np.asarray(returned, dtype=np.float64).T
    gram = matrix.T @ matrix
    norms = np.sqrt(gram.diagonal())
    products = reference.T @ matrix
    ref_norms = np.sqrt(np.einsum("ij,ij->j", reference, reference, dtype=np.float64))
    rows = []
    for j, norm in enumerate(norms):
        col = products[:, j]
        cosine = abs(col[j]) / (norm * ref_norms[j])
        rows.append([norm, cosine, np.linalg.norm(col) / norm, np.linalg.norm(col[max(0, j - 2):j + 3]) / norm])
    return np.asarray(rows), gram


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    args = parser.parse_args()
    with np.load(args.reference, allow_pickle=False) as archive:
        reference = archive["vec"]
    if reference.dtype != np.float64 or reference.shape[1] < 30:
        parser.error("expected at least 30 FP64 reference components")
    rng = np.random.default_rng(121)
    perturbed = reference[:, :30] + 1e-7 * rng.standard_normal((len(reference), 30))
    returned = np.asarray(perturbed.T, dtype=np.float32, order="C")
    del perturbed
    expected = None
    for fn in (per_component, batched, batched, per_component, per_component, batched):
        start = perf_counter()
        diagnostics = fn(returned, reference)
        elapsed = perf_counter() - start
        if expected is None:
            expected = diagnostics
        error = max(float(np.max(np.abs(a - b))) for a, b in zip(diagnostics, expected))
        if not error < 1e-11:
            raise ValueError(f"reference comparisons differ by {error}")
        print(json.dumps(dict(mode=fn.__name__, seconds=elapsed, max_abs=error,
                              samples=len(reference), returned=30, reference=reference.shape[1])), flush=True)


if __name__ == "__main__":
    main()
