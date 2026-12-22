"""Recompute all 30 residuals per delivered result using the CPU reference.
Forked workers share the read-only sparse graph, each with private work buffers.
"""

import json
import multiprocessing as mp
import os
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from benchmark import (
    GRAPHS,
    TOL,
    TRIALS,
    checked_weights,
    digest,
    load_ops,
    product,
    require_equal,
    sha256,
)
from mikado_pca import centered


def check_delivery(path, spec, op, scale):
    meta = spec["grg_digests"]
    with np.load(path, allow_pickle=False) as data:
        require_equal(str(data["start"]), spec["start_sha256"], "saved start")
        vec, lam = data["vec"].astype(np.float64), data["lam"]
    require_equal(vec.shape, (30, meta["samples"]), "returned vectors")
    require_equal(lam.shape, (30,), "eigenvalues")
    if not np.all(np.isfinite(lam)) or np.any(lam <= 0):
        raise ValueError("invalid eigenvalues")
    residuals = []
    for v, theta in zip(vec, lam):
        r = centered(op, scale, v) - theta * v
        residuals.append(float(np.linalg.norm(r) / (abs(theta) * np.linalg.norm(v))))
    if not np.isfinite(residuals).all():
        raise ValueError("invalid residuals")
    return {
        "residuals": residuals,
        "max_residual": max(residuals),
        "components_passing": sum(r <= TOL for r in residuals),
        "max_gram_error": float(np.abs(vec @ vec.T - np.eye(30)).max()),
        "vec_sha256": digest(vec),
        "lam_sha256": digest(lam),
    }


def verify(path):
    # Module globals are inherited by Linux workers after loading the CPU graph.
    return check_delivery(path, spec, op, scale)


if __name__ == "__main__":
    graph, artifact_name, expected, *directories = sys.argv[1:]
    artifact = Path(artifact_name)
    if not directories:
        raise ValueError("missing delivery directory")
    spec = GRAPHS[graph]
    meta = spec["grg_digests"]
    require_equal(sha256(artifact), expected, "artifact hash")
    with ExitStack() as stack:
        (op,) = load_ops([artifact], [0], stack, True, np.float64)
        require_equal(
            (op.num_samples, op.num_mutations), (meta["samples"], meta["mutations"]), "shape"
        )
        scale = checked_weights(product(op, np.ones(op.num_samples), "up"), meta)
        job = os.environ["SLURM_JOB_ID"]
        with mp.get_context("fork").Pool(
            min(10, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
        ) as pool:
            for directory in map(Path, directories):
                identity = json.loads((directory / "identity.json").read_text())
                require_equal((identity["graph"], identity["sha256"]), (graph, expected), "source")
                require_equal(identity["mode"], directory.name, "mode")
                paths = [directory / f"pc-{i:02d}.npz" for i in range(TRIALS)]
                out = directory.parent / f"{directory.name}.verify.{job}.jsonl"
                with out.open("x") as log:

                    def record(name, **row):
                        print(
                            json.dumps(dict(record=name, **row), allow_nan=False),
                            file=log,
                            flush=True,
                        )

                    record(
                        "source",
                        graph=graph,
                        batch=identity["batch"],
                        artifact_sha256=expected,
                        job=job,
                    )
                    counts = []
                    for i, result in enumerate(pool.imap(verify, paths)):
                        counts.append(result["components_passing"])
                        record("independent_fp64", i=i, **result)
                        print(directory.name, i, counts[-1], result["max_residual"], flush=True)
                    record("accuracy", counts=counts, all_pass=min(counts) == 30, tol=TOL)
