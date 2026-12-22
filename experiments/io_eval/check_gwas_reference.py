"""Compare the prepared caller moments to GRApp's independent regression on the original GRG."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pygrgl
from grapp.assoc import linear_assoc_no_covar

from run_gwas_query import COLUMNS, finish, fit, moments, verify


def check_return(bundle):
    """Isolate caller reconstruction on reference products rounded once to FP32."""
    counts, cross = (np.load(bundle / (name + ".npy"), mmap_mode="r", allow_pickle=False)
                     for name in ("counts", "cross"))
    products = np.empty((2, len(cross)), np.float32)
    products[0], products[1] = counts, cross
    baseline = finish(products, bundle)
    single = products[1:]
    cached = finish(single, bundle, reuse_counts=True)
    check = verify(cached, single, bundle)
    for first in range(0, len(cross), 131072):
        sl = slice(first, first+131072)
        if baseline[sl].tobytes() != cached[sl].tobytes():
            raise ValueError("cached and freshly returned counts produced different caller statistics")
    return dict(**check, control_bytes=products.nbytes, cached_bytes=single.nbytes, identical_statistics=True,
                source="original GRG FP64 reference products rounded once to FP32 on the host")


def compare(graph_file, bundle):
    start = perf_counter()
    graph = pygrgl.load_immutable_grg(str(graph_file))
    y = np.load(bundle / "phenotype.npy", allow_pickle=False).astype(np.float64)
    ready = perf_counter()
    frame = linear_assoc_no_covar(graph, y, dist="sample", return_raw=True)
    returned = perf_counter()
    if tuple(frame.columns) != COLUMNS or len(frame) != graph.num_mutations:
        raise ValueError("unexpected GRApp output")
    counts, cross = (np.load(bundle / (name + ".npy"), mmap_mode="r", allow_pickle=False)
                     for name in ("counts", "cross"))
    if not (len(counts) == len(cross) == len(frame)):
        raise ValueError("caller and GRApp output shapes differ")
    squares, pheno = moments(bundle, len(frame))
    max_abs = {name: 0. for name in COLUMNS}
    for first in range(0, len(frame), 131072):
        sl = slice(first, first+131072)
        values = fit(counts[sl], cross[sl], squares[sl], *pheno)
        for name, value in zip(COLUMNS, values):
            reference = frame[name].to_numpy(copy=False)[sl]
            np.testing.assert_allclose(value, reference, rtol=1e-10, atol=1e-11,
                                       equal_nan=True, err_msg=f"{name} at variants starting {first}")
            finite = np.isfinite(reference)
            difference = np.max(np.abs(value[finite] - reference[finite]), initial=0)
            max_abs[name] = max(max_abs[name], float(difference))
    return dict(variants=len(frame), individuals=len(y), max_abs=max_abs,
                undefined_effects=int(frame.BETA.isna().sum()), graph_and_phenotype_load_s=ready-start,
                regression_s=returned-ready, load_to_statistics_s=returned-start,
                check_s=perf_counter()-returned)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("graph", type=Path)
    p.add_argument("bundle", type=Path)
    p.add_argument("--check-return", action="store_true", help="also compare caller reconstruction for one or two returned rows")
    args = p.parse_args()
    print("GWAS_GRAPP_REFERENCE", json.dumps(compare(args.graph, args.bundle)))
    if args.check_return:
        print("GWAS_HOST_RETURN_CHECK", json.dumps(check_return(args.bundle)))
