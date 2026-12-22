"""Optional public chr1 precision controls. Never mix these trials into FP32 timings."""

import argparse
import json
import multiprocessing as mp
import os
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from benchmark import GRAPHS, TRIALS, checked_weights, digest, make_start, require_equal
from mikado_pca import (
    load_ops,
    matched_lanczos,
    pinned,
    product,
    raw_operator,
    sha256,
    sync,
)
from prepare import REFERENCE
from verify import check_delivery

spec = GRAPHS["kgp_chr1"]
meta = spec["grg_digests"]
start = make_start(spec)
FP32_MODES = ["fp32", "assembly64", "mixed", "step288", "step319"]
MODES = FP32_MODES + ["paired64", "paired32cast", "fp64"]


def record(file, **row):
    line = json.dumps(row, allow_nan=False)
    with open(outdir / (file + ".jsonl"), "a") as f:
        print(line, file=f)


def gpu(kind):
    import cupy as cp

    require_equal(sha256(artifact), expected, "graph")
    require_equal(cp.cuda.runtime.getDeviceCount(), 1, "GPUs")
    card = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    if "GH200" not in card:
        raise ValueError(card)
    gd = np.float64 if kind == "fp64" else np.float32
    print(time.ctime(), card, kind, "loading", expected, digest(start))
    with ExitStack() as stack:
        (op,) = load_ops([artifact], [0], stack, False, gd)
        scale = checked_weights(product(op, cp.ones(len(start), gd), "up").get(), meta)
        weights = cp.asarray(scale, dtype=gd)
        host = pinned(cp, start.shape, np.float32)
        host[:] = start

        def trial(name, i):
            # gd controls the graph and weights, ld the basis and dot products,
            # ad the final matrix multiply and output. The host eigensolve is FP64.
            ld = np.float64 if name in ("mixed", "fp64") else np.float32
            ad = np.float64 if name == "assembly64" else ld
            steps = {"step288": 288, "step319": 319}.get(name)

            def apply(v):
                return raw_operator(op, weights, v.astype(gd, copy=False)).astype(ld, copy=False)

            out = pinned(cp, (30, len(start)), ad)
            out.fill(0)
            sync(cp)
            t = time.perf_counter()
            lam, vec, checks, z, basis = matched_lanczos(
                cp,
                apply,
                cp.asarray(host),
                cap=319,
                dtype=ld,
                fixed_steps=steps,
                assembly=ad,
                return_basis=True,
            )
            cp.ascontiguousarray(vec.T).get(out=out, blocking=False)
            sync(cp)
            elapsed = time.perf_counter() - t
            if not all(np.isfinite(x).all() for x in (out, lam, checks)):
                raise ValueError("Nonfinite PCA result")
            print(time.ctime(), name, i, checks[-1], round(elapsed, 4))
            record(
                "timing",
                name=name,
                i=i,
                checks=checks,
                seconds=elapsed,
                job=os.environ["SLURM_JOB_ID"],
            )
            if i < 0:
                return

            def save(mode, values):
                np.savez(
                    outdir / f"{mode}-{i:02}.npz",
                    vec=values,
                    lam=lam,
                    checks=checks,
                    start=digest(host),
                )

            save(name, out)
            if name == "fp32":
                # Reassemble the identical basis after the timer to isolate this single change.
                paired = (cp.asarray(z.T, dtype=cp.float64) @ basis.astype(cp.float64)).get()
                save("paired64", paired)
                save("paired32cast", paired.astype(np.float32))

        modes = ["fp64"] if kind == "fp64" else FP32_MODES
        for i in range(-1, TRIALS):
            for name in modes:
                trial(name, i)
            if i == 0:
                for j, a in enumerate(
                    [start] + [ref[:, k] for k in (0, 6, 14, 20, 24, 26, 27, 28, 29)]
                ):
                    q = a.astype(np.float32).copy()
                    q -= q.mean()
                    q /= np.linalg.norm(q)
                    x = cp.asarray(q, dtype=gd)
                    u = product(op, x, "up").copy()
                    scaled = weights * u
                    d = product(op, scaled, "down").copy()
                    y = d - d.mean()
                    np.savez(
                        outdir / "probes" / f"{kind}-{j:02}.npz",
                        q=q,
                        u=u.get(),
                        scaled=scaled.get(),
                        d=d.get(),
                        y=y.get(),
                    )
                print(time.ctime(), kind, "10 probes saved")


def verify(path):
    result = check_delivery(path, spec, op, scale)
    with np.load(path) as f:
        V = f["vec"].astype(float)
    cosine = np.abs((V * ref.T).sum(axis=1)) / (
        np.linalg.norm(V, axis=1) * np.linalg.norm(ref.T, axis=1)
    )
    return {
        "name": path.stem,
        "residuals": result["residuals"],
        "passed": result["components_passing"],
        "gram_max": result["max_gram_error"],
        "min_cosine": float(min(cosine)),
    }


def probe(path):
    def rel(a, b):
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))

    with np.load(path) as f:
        q = f["q"].astype(float)
        u = product(op, q, "up").copy()
        # Feed DOWN the GPU's rounded intermediate to separate DOWN from UP error.
        d = product(op, f["scaled"].astype(float), "down").copy()
        y = product(op, scale * u, "down").copy()
        y -= y.mean()
        return {
            "name": path.stem,
            "up": rel(f["u"], u),
            "down": rel(f["d"], d),
            "combined": rel(f["y"], y),
        }


def summarize(folder):
    def rows(key):
        return [json.loads(line) for line in (folder / (key + ".jsonl")).read_text().splitlines()]

    probes = rows("probe")
    times = {(r["name"], r["i"]): r["seconds"] for r in rows("timing") if r["i"] >= 0}
    checks = {r["name"]: r for r in rows("verified")}
    summary = {}
    for name in MODES:
        results = [checks[f"{name}-{i:02}"] for i in range(TRIALS)]
        summary[name] = {
            "passing": sum(x["passed"] for x in results),
            "worst": max(max(x["residuals"]) for x in results),
        }
        if not name.startswith("paired"):
            seconds = [times[name, i] for i in range(TRIALS)]
            summary[name].update(
                mean_s=float(np.mean(seconds)), sample_sd_s=float(np.std(seconds, ddof=1))
            )
    for kind in ["fp32", "fp64"]:
        batch = [x for x in probes if x["name"].startswith(kind + "-")]
        require_equal(len(batch), 10, "probe count")
        summary[kind + "_median_relative_error"] = {
            key: float(np.median([r[key] for r in batch])) for key in ["up", "down", "combined"]
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["fp32", "fp64", "verify"])
    parser.add_argument("artifact", type=Path)
    parser.add_argument("expected")
    parser.add_argument("reference", type=Path)
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()
    artifact, expected, outdir = args.artifact, args.expected, args.outdir
    require_equal(sha256(args.reference), REFERENCE, "reference")
    with np.load(args.reference) as f:
        ref = f["vec"][:, :30]
    if args.phase != "verify":
        (outdir / "probes").mkdir(exist_ok=True)
        gpu(args.phase)
    else:
        require_equal(sha256(artifact), expected, "graph")
        with ExitStack() as stack:
            (op,) = load_ops([artifact], [0], stack, True, np.float64)
            scale = checked_weights(product(op, np.ones(op.num_samples), "up"), meta)
            with mp.get_context("fork").Pool(
                min(10, int(os.environ["SLURM_CPUS_PER_TASK"]))
            ) as pool:
                for row in pool.imap(probe, sorted((outdir / "probes").glob("*.npz"))):
                    record("probe", **row)
                paths = [outdir / f"{name}-{i:02}.npz" for i in range(TRIALS) for name in MODES]
                for row in pool.imap(verify, paths):
                    record("verified", **row)
        (outdir / "summary.json").write_text(
            json.dumps(summarize(outdir), indent=2, allow_nan=False) + "\n"
        )
