"""Run a complete-data, intercept-only diploid association request on a prepared UP build.

The one-time caller bundle comes from prepare_gwas_inputs.py. The application clock
starts before reading the person-level phenotype and stops with all seven columns in caller memory.
File publication and independent FP64 validation have separate clocks.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.special import stdtr

from prepare_gwas_inputs import hash_array

ROOT = Path(__file__).resolve().parents[2]
COLUMNS = ("COUNT", "BETA", "B0", "SE", "R2", "T", "P")
DTYPE = np.dtype([(col, np.float64) for col in COLUMNS])


def prepare_request(bundle, query, phenotype_path=None, reuse_counts=False, center_phenotype=False):
    original = np.load(phenotype_path or bundle / "phenotype.npy", allow_pickle=False)
    if original.dtype.kind not in "fi":
        raise ValueError("expected a real-valued phenotype")
    # A new FP64 phenotype may have variation below the FP32 spacing at its
    # original mean. Preserve that variation until after centering.
    dtype = np.float64 if center_phenotype and original.dtype != np.float32 else np.float32
    y = original.astype(dtype, copy=False)
    with np.load(bundle / "selectors.npz", allow_pickle=False) as z:
        hap, mut = z["sample_new_ids"], z["mut_node_new"]
    recorded = json.loads((bundle / "reference.json").read_text()).get("selector_sha256")
    if recorded is not None and recorded != dict(mutation=hash_array(mut), haplotype=hash_array(hap)):
        raise ValueError("biological selectors differ from the prepared cohort")
    if (y.ndim != 1 or len(y) < 3 or not np.isfinite(y).all()
            or y.max() == y.min() or hap.shape != (2 * len(y),) or mut.ndim != 1):
        raise ValueError("invalid person-level phenotype or cohort selectors")
    vectors = np.empty((1 if reuse_counts else 2, len(hap)), np.float32)
    if not reuse_counts:
        vectors[0].fill(1)
    weights = y
    if center_phenotype:
        # Subtract in double precision before the FP32 upload. Keep y in the
        # original units for the intercept and total sum of squares.
        weights = y.astype(np.float64, copy=False) - y.mean(dtype=np.float64)
        if np.any(np.abs(weights) > np.finfo(np.float32).max):
            raise ValueError("centered phenotype exceeds the FP32 transfer range")
    vectors[-1, ::2] = vectors[-1, 1::2] = weights
    with query.open("xb") as f:
        np.savez(f, direction="up", vectors=vectors, mut_node_new=mut, sample_new_ids=hap)
    return y


def fit(counts, cross, squares, n, mean, syy, centered_product=False):
    """Return seven FP64 columns in variant order. Fixed-dosage variants have undefined fits."""
    count = np.asarray(counts, dtype=np.float64)
    xx = np.asarray(squares, dtype=np.float64) - count * count / n
    xy = np.asarray(cross, dtype=np.float64)
    if not centered_product:
        xy = xy - count * mean
    if np.any(xx < 0):
        raise ValueError("negative genotype variance")
    beta = np.divide(xy, xx, out=np.full_like(xx, np.nan), where=xx > 0)
    b0 = mean - beta * count / n
    sse = syy - beta * xy
    # A finite-precision cross product can put a perfectly fitted column just
    # beyond the correlation bound. Reject gross errors before rounding to zero.
    if np.any(sse < -1e-5 * syy):
        raise ValueError("phenotype product violates the correlation bound")
    sse = np.maximum(sse, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.sqrt(sse / ((n - 2) * xx))
        t = beta / se
    return count, beta, b0, se, 1 - sse / syy, t, 2 * stdtr(n - 2, -np.abs(t))


def moments(bundle, m, phenotype=None):
    if phenotype is None:
        phenotype = np.load(bundle / "phenotype.npy", allow_pickle=False)
    phenotype = phenotype.astype(np.float64, copy=False)
    squares = np.load(bundle / "squares.npy", mmap_mode="r", allow_pickle=False)
    if phenotype.ndim != 1 or len(phenotype) < 3 or squares.shape != (m,) or squares.dtype != np.int32:
        raise ValueError("genotype moments and phenotype do not describe this request")
    mean = phenotype.mean()
    centered = phenotype - mean
    syy = centered @ centered
    if not np.isfinite(syy) or syy <= 0:
        raise ValueError("invalid or constant phenotype")
    return squares, (len(phenotype), mean, syy)


def finish(products, bundle, phenotype=None, reuse_counts=False, center_phenotype=False):
    if products.ndim != 2 or products.shape[0] != (1 if reuse_counts else 2) or products.dtype != np.float32:
        raise ValueError("unexpected number or precision of original-order UP products")
    m = products.shape[1]
    counts = products[0]
    reference = json.loads((bundle / "reference.json").read_text())
    if reuse_counts:
        counts = np.load(bundle / "counts.npy", mmap_mode="r", allow_pickle=False)
        if counts.shape != (m,) or counts.dtype != np.int32 or hash_array(counts) != reference["counts_sha256"]:
            raise ValueError("cached allele counts do not match the prepared cohort")
    squares, y = moments(bundle, m, phenotype)
    if hash_array(squares) != reference["squares_sha256"]:
        raise ValueError("dosage squares do not match the prepared cohort")
    result = np.empty(m, dtype=DTYPE)
    for first in range(0, m, 131072):
        sl = slice(first, first+131072)
        c, p = counts[sl], products[-1, sl]
        if not np.isfinite(p).all() or not np.isfinite(c).all():
            raise ValueError("nonfinite wafer product")
        for col, values in zip(COLUMNS, fit(c, p, squares[sl], *y, centered_product=center_phenotype)):
            result[col][sl] = values
    return result


def verify(result, products, bundle, phenotype=None, cross_path=None, center_phenotype=False):
    counts = np.load(bundle / "counts.npy", mmap_mode="r", allow_pickle=False)
    if counts.shape != result.shape or counts.dtype != np.int32:
        raise ValueError("reference dimensions or precision disagree")
    np.testing.assert_array_equal(result["COUNT"], counts)
    common = dict(variants=len(result), columns=list(COLUMNS))
    if cross_path is None:
        known = json.loads((bundle / "reference.json").read_text())["phenotype_sha256"]
        if phenotype is not None and hash_array(phenotype) != known:
            return dict(**common, validation="count-only for new phenotype")
        cross_path = bundle / "cross.npy"
    cross = np.load(cross_path, mmap_mode="r", allow_pickle=False)
    if cross.shape != counts.shape or cross.dtype != np.float64:
        raise ValueError("expected an original-order FP64 phenotype reference")
    squares, y = moments(bundle, len(result), phenotype)
    max_cross_scaled = 0.
    max_p_error = 0.
    for first in range(0, len(result), 131072):
        sl = slice(first, first+131072)
        c = counts[sl]
        target = cross[sl] - c * y[1] if center_phenotype else cross[sl]
        error = np.abs(products[-1, sl].astype(np.float64) - target)
        max_cross_scaled = max(max_cross_scaled, float(np.max(error / np.maximum(1., c))))
        for name, values in zip(COLUMNS, fit(c, cross[sl], squares[sl], *y)):
            actual = result[name][sl]
            if name == "P":
                finite = np.isfinite(values)
                max_p_error = max(max_p_error, float(np.max(np.abs(actual[finite] - values[finite]), initial=0)))
            np.testing.assert_allclose(actual, values, rtol=3e-4, atol=3e-5, equal_nan=True, err_msg=name)
    if max_cross_scaled > 1e-5:
        raise ValueError(f"phenotype product error per carried allele: {max_cross_scaled}")
    return dict(**common, validation="full", max_abs_p_error=max_p_error,
                max_cross_error_per_allele=max_cross_scaled)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    p.add_argument("bundle", type=Path)
    p.add_argument("output", type=Path, help="new caller directory for logs and returned arrays")
    p.add_argument("--local-sim", action="store_true", help="run a local SDK fabric build inside its SDK container")
    p.add_argument("--query-transfer", choices=("blocking", "queued"), default="blocking",
                   help="SDK transfer sequence for each resident UP product")
    p.add_argument("--mem-gb", type=int, help="memory for the scheduled SDK worker, in GiB")
    p.add_argument("--reuse-counts", action="store_true", help="use prepared cohort allele counts and return only the phenotype product")
    p.add_argument("--center-phenotype", action="store_true",
                   help="subtract the cohort mean before the FP32 UP sum; return centered-products.npy")
    p.add_argument("--phenotype", type=Path, help="a new finite person-level NPY in the same cohort order")
    p.add_argument("--reference-cross", type=Path, help="independent FP64 product for a new phenotype, used after timing")
    a = p.parse_args()
    build, bundle = a.build.resolve(strict=True), a.bundle.resolve(strict=True)
    cfg = json.loads((build / "artifact_path.json").read_text())
    if cfg.get("kernel") != "dld" or cfg["matrix"].get("down") or (a.local_sim and not (cfg.get("local") and cfg["sim"])):
        p.error("choose an UP build compatible with the requested runtime")
    if a.mem_gb is not None and (a.local_sim or a.mem_gb < 1):
        p.error("--mem-gb requires a scheduled job and a positive worker memory request")
    dest = a.output.resolve()
    dest.mkdir()
    runner = "run_dld_test.py" if a.local_sim else "launch_dld.py"
    cmd = [sys.executable, str(ROOT / "trsv/dld" / runner)]
    if a.local_sim:
        cmd.extend(["--name", cfg["name"]])
    if a.mem_gb is not None:
        cmd.extend(["--mem-gb", str(a.mem_gb)])
    query = dest / "up.npz"
    product_file = dest / ("centered-products.npy" if a.center_phenotype else "products.npy")
    cmd.extend(["--up-queries", str(query), "--query-transfer", a.query_transfer, "--query-apply", "--query-output", str(product_file)])
    start = perf_counter()
    phenotype = prepare_request(bundle, query, a.phenotype, a.reuse_counts, a.center_phenotype)
    packed = perf_counter()
    with (dest / "worker.log").open("x") as log:
        subprocess.run(cmd, cwd=build, stdout=log, stderr=subprocess.STDOUT, check=True)
    returned = perf_counter()
    products = np.load(product_file, mmap_mode="r", allow_pickle=False)
    result = finish(products, bundle, phenotype, a.reuse_counts, a.center_phenotype)
    complete = perf_counter()
    check = verify(result, products, bundle, phenotype, a.reference_cross, a.center_phenotype)
    checked = perf_counter()
    with TemporaryDirectory(dir=dest) as tmp:
        staged = Path(tmp) / "statistics.npy"
        np.save(staged, result, allow_pickle=False)
        staged.replace(dest / staged.name)
    report = dict(**check, simulator=bool(cfg["sim"]), reuse_counts=a.reuse_counts, product_bytes=products.nbytes,
                  product_file=product_file.name, query_transfer=a.query_transfer,
                  phenotype_offset=float(phenotype.mean(dtype=np.float64)) if a.center_phenotype else 0.,
                  prepare_query_s=packed-start, launcher_to_products_s=returned-packed,
                  caller_fit_s=complete-returned, request_to_statistics_s=complete-start,
                  verify_s=checked-complete, write_s=perf_counter()-checked)
    if not a.local_sim:
        records = [json.loads(line.split(" ", 1)[1]) for line in (dest / "worker.log").read_text().splitlines()
                   if line.startswith("PRODUCT_DELIVERY ")]
        if len(records) != 1 or records[0]["direction"] != "up":
            raise ValueError("missing UP product delivery record")
        report["sdk_session_open_s"] = records[0]["session_open_s"]
        report["sdk_download_s"] = records[0]["download_s"]
    (dest / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print("GWAS_REQUEST", json.dumps(report))


if __name__ == "__main__":
    main()
