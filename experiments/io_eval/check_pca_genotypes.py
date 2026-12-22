"""Check delivered PCA component projections against the original table and unreduced GRG.

prepare samples raw genotype rows, using the existing complete explicit transpose scan.
worker evaluates the independent DOWN traversals once. check can be repeated on any
later component download for the same build, without another graph traversal.
"""
import argparse
import json
import shlex
import tempfile
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "testing"))


def save_new(path, **arrays):
    with Path(path).open("xb") as f:
        np.savez(f, **arrays)


def prepare(scan_dir, prefix, output):
    from prepare_direct_tiles import BinaryCSR, sha256

    scan = json.loads((scan_dir / "scan.json").read_text())
    n, m = scan["source_shape"]
    if not scan["complete"] or [scan["rows_scanned"], scan["cols_scanned"]] != [n, m]:
        raise ValueError("expected a full scan of the genotype table")
    probe_path = scan_dir / "gtw_inputs.npy"
    product_path = scan_dir / "gtw_fp64.npy"
    ref = scan["gtw"]["reference"]
    if sha256(probe_path) != ref["input_sha256"] or sha256(product_path) != ref["output_sha256"]:
        raise ValueError("explicit input or output differs from the complete scan")
    probes = np.load(probe_path, mmap_mode="r")
    products = np.load(product_path, mmap_mode="r")
    if probes.shape != (3, n) or products.shape != (3, m) or products.dtype != np.float64:
        raise ValueError("unexpected explicit reference layout")
    if n < 32:
        raise ValueError("at least 32 samples are required for the contrast design")
    rng = np.random.default_rng(20241207)
    selected = rng.choice(n, 32, replace=False)
    pairs = selected[:8].reshape(4, 2)
    with open(scan["source"], "rb") as raw, zipfile.ZipFile(raw.name) as archive:
        table = BinaryCSR(raw, archive)
        crc = {s: f"{archive.getinfo(s+'.npy').CRC:08x}" for s in table.members}
        if crc != scan["source_member_crc32"] or tuple(table.shape) != (n, m):
            raise ValueError("genotype export differs from the scanned table")
        G = sparse.vstack([next(table.blocks(i, i + 1))[1] for i in selected], format="csr")
    # A contrast e_a - e_b is already centered. Its UP product is exactly
    # the difference between rows a and b of the original binary table.
    contrasts = G[:8:2].astype(np.int8) - G[1:8:2].astype(np.int8)
    variants = np.unique(contrasts.indices)
    with np.load(str(prefix) + "_rhs.npz", allow_pickle=False) as rhs:
        ones = np.flatnonzero(rhs["labels"] == "ones")
        if len(ones) != 1 or not np.all(rhs["w"][ones[0]] == 1):
            raise ValueError("missing independent pygrgl allele-count traversal")
        nodes = rhs["mut_node_new"][variants]
        if np.any(nodes < 0):
            raise ValueError("an observed variant has no GRG node")
        counts = rhs["y_grg"][ones[0], nodes]
        sample_ids = rhs["sample_new_ids"]
    if not np.array_equal(sample_ids, np.arange(n)):
        raise ValueError("align the PCA sample row IDs to the original export before comparing")
    with np.load(str(prefix) + "_meta.npz", allow_pickle=False) as meta:
        if (not np.array_equal(meta["mut_node_new"][variants], nodes)
                or not np.array_equal(meta["sample_new_ids"], sample_ids)):
            raise ValueError("original selector metadata and count traversal disagree")
        cut = np.r_[0, np.cumsum(meta["level_sizes"], dtype=np.int64)]
    if np.any((counts <= 0) | (counts >= n) | (counts != np.rint(counts))):
        raise ValueError("a variant distinguishing two haplotypes must be polymorphic")
    freq = counts / n
    weighted = contrasts[:, variants].toarray() / (2.0 * freq * (1.0 - freq))
    # Population mean of G @ weighted.T from allele counts. For a dense
    # signed probe w, w.T @ G is available from the verified explicit scan.
    center = weighted @ freq
    expected_rows = G[:, variants] @ weighted.T - center
    indices = [0, 2]
    signed = np.asarray(probes[indices], dtype=np.float64)
    projected = products[np.ix_(indices, variants)]
    if not (np.isfinite(signed).all() and np.isfinite(projected).all()):
        raise ValueError("nonfinite value in explicit probe or reference product")
    dense_dots = projected @ weighted.T - signed.sum(axis=1)[:, None] * center
    save_new(output, pairs=pairs, selected=selected, nodes=nodes, weighted=weighted,
             cut=cut, sample_ids=sample_ids, signed=signed, center=center,
             expected_rows=expected_rows, expected_dots=dense_dots)
    print("PCA_GENOTYPE_SOURCE", json.dumps(dict(shape=[n, m], nnz=table.nnz, crc=crc,
          distinct_variants=len(variants), source_pairs=pairs.tolist(), sampled_rows=selected.tolist(),
          input_sha256=ref["input_sha256"], output_sha256=ref["output_sha256"])), flush=True)


def original_products(adjacency, prepared, output):
    from check_grg_pilot import traverse

    with np.load(prepared, allow_pickle=False) as p:
        A = sparse.load_npz(adjacency).tocsr()
        if A.shape != (p["cut"][-1],) * 2:
            raise ValueError("adjacency dimensions differ from original metadata")
        y = traverse(A, p["cut"], p["nodes"], p["sample_ids"], p["weighted"], down=True).T
        means = y.mean(axis=0)
        np.testing.assert_allclose(means, p["center"], rtol=1e-10, atol=1e-5, equal_nan=False)
        y -= means
        rows = y[p["selected"]]
        dots = p["signed"].astype(np.float64) @ y
        np.testing.assert_allclose(rows, p["expected_rows"], rtol=1e-9, atol=1e-4, equal_nan=False)
        np.testing.assert_allclose(dots, p["expected_dots"], rtol=1e-9, atol=1e-3, equal_nan=False)
        save_new(output, products=y, pairs=p["pairs"], sample_ids=p["sample_ids"])
        from prepare_direct_tiles import sha256
        print("PCA_GENOTYPE_PRODUCTS", json.dumps(dict(samples=len(y), contrasts=y.shape[1],
              sha256=sha256(output),
              direct_row_entries=rows.size, signed_projections=dots.size,
              max_abs_row_error=float(np.max(abs(rows - p["expected_rows"]))),
              max_abs_projection_error=float(np.max(abs(dots - p["expected_dots"]))))), flush=True)


def check_components(oracle, components, tolerance):
    with np.load(oracle, allow_pickle=False) as o, np.load(components, allow_pickle=False) as pcs:
        ids = pcs["x_rows"]
        order = np.argsort(ids)
        if not np.array_equal(ids[order], o["sample_ids"]):
            raise ValueError("PCA and original graph sample IDs differ")
        v = np.asarray(pcs["vec"][order], dtype=np.float64)
        lam = pcs["lam"]
        y = o["products"]
        pairs = o["pairs"]
        if (v.shape != (len(y), len(lam)) or not len(lam) or np.any(lam <= 0)
                or not np.all(np.isfinite(lam)) or not np.isfinite(tolerance) or tolerance <= 0):
            raise ValueError("invalid eigenpair dimensions, eigenvalues or tolerance")
        # v.T K (e_a-e_b) = lambda (v[a]-v[b]). Normalize to the scale of
        # entries of a unit vector. This probes four projections per residual.
        error = y.T @ v - lam * (v[pairs[:, 0]] - v[pairs[:, 1]])
        norms = np.linalg.norm(v, axis=0)
        if not np.all(np.abs(norms - 1) < 1e-3):
            raise ValueError("expected finite unit eigenvectors")
        rms_scaled = abs(error) / (abs(lam) * norms) * np.sqrt(len(y) / 2)
        record = dict(samples=len(y), components=len(lam), projections=error.size,
                      max_scaled_projection=float(rms_scaled.max()), tolerance=tolerance,
                      per_component_max=rms_scaled.max(axis=0).tolist())
        print("PCA_GENOTYPE_COMPONENTS", json.dumps(record), flush=True)
        if not np.all(rms_scaled <= tolerance):
            raise ValueError("projected residual against the original genotypes exceeds tolerance")


def service(sim_build, adjacency, prepared, output, memory_gib):
    from cerebras.sdk.client import SdkLauncher
    import prepare_direct_tiles
    import check_grg_pilot
    sys.path.insert(0, str(HERE.parent.parent / "trsv"))
    from launch_trsv import stage_big

    build = json.loads((sim_build / "artifact_path.json").read_text())
    if not build.get("sim") or memory_gib < 1 or output.exists():
        raise ValueError("a simulator build, positive memory request and fresh output path are required")
    artifact = (sim_build / build["artifact_path"]).resolve(strict=True)
    files = [Path(__file__), Path(check_grg_pilot.__file__), Path(prepare_direct_tiles.__file__),
             adjacency, prepared]
    if len({p.name for p in files}) != len(files):
        raise ValueError("staged filenames collide")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        partial = Path(tmp).absolute() / "original-products.npz"
        with SdkLauncher(str(artifact), simulator=True, disable_version_check=True,
                         resource_cpu=1000, resource_mem=memory_gib << 30) as launcher:
            joins = []
            for path in files:
                join = stage_big(launcher, str(path.absolute()))
                if join:
                    joins.append(join)
            cmd = ["env", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=1", "cs_python", Path(__file__).name,
                   "worker", adjacency.name, prepared.name, partial.name]
            response = launcher.run(" && ".join([*joins, shlex.join(cmd)]))
            print(response, flush=True)
            row, = [json.loads(s.split(" ", 1)[1]) for s in response.splitlines()
                    if s.startswith("PCA_GENOTYPE_PRODUCTS ")]
            launcher.download_artifact(partial.name, str(partial))
        if prepare_direct_tiles.sha256(partial) != row["sha256"]:
            raise ValueError("original graph product download differs from worker output")
        partial.rename(output)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="step", required=True)
    for name, args in (("prepare", ("scan_dir", "prefix", "output")),
                       ("worker", ("adjacency", "prepared", "output")),
                       ("service", ("sim_build", "adjacency", "prepared", "output")),
                       ("check", ("oracle", "components"))):
        s = sub.add_parser(name)
        for a in args:
            s.add_argument(a, type=Path)
        if name == "service":
            s.add_argument("--memory-gib", type=int, required=True)
        if name == "check":
            s.add_argument("--tolerance", type=float, required=True)
    opts = vars(ap.parse_args())
    step = opts.pop("step")
    {"prepare": prepare, "worker": original_products, "service": service, "check": check_components}[step](**opts)


if __name__ == "__main__":
    main()
