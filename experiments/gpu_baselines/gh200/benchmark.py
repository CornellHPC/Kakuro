"""Time one GH200 workload per process. Preflight uses NumPy alone."""

import argparse
import ctypes
import hashlib
import json
import os
import statistics
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

from mikado_pca import (
    emit,
    load_ops,
    matched_lanczos,
    pinned,
    product,
    raw_operator,
    sha256,
    sync,
)

# Reuse the same manifest as the wafer drivers. Query hashes are the portable
# subset of the records from matched_inputs/query_inputs.py.
HERE = Path(__file__).resolve().parent
GRAPHS = json.loads((HERE.parents[1] / "matched_inputs/manifest.json").read_text())["graphs"]
QUERIES = json.loads((HERE / "query_digests.json").read_text())
TRIALS = 10
TOL = 1e-6


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(values)).hexdigest()


def require_equal(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: got {actual}, expected {expected}")


def signed_inputs(meta, direction):
    size = meta["samples" if direction == "up" else "mutations"]
    v = np.random.default_rng(meta["seed"]).integers(-1, 2, size=(3, size), dtype=np.int8)
    require_equal(digest(v), meta[direction]["vectors_int8_sha256"], direction)
    v = v.astype("<f4")
    require_equal(digest(v), meta[direction]["vectors_float32_sha256"], direction)
    return v


def make_start(spec):
    n = spec["grg_digests"]["samples"]
    start = np.random.default_rng(2024).standard_normal(n).astype("<f4")
    require_equal(digest(start), spec["start_sha256"], "start")
    return start


def checked_weights(counts, spec):
    if not np.isfinite(counts).all() or not np.array_equal(counts, np.rint(counts)):
        raise ValueError("unexpected carrier counts")
    counts = counts.astype("<i8")
    require_equal(digest(counts), spec["carriers_sha256"], "carriers")
    freq = counts / float(spec["samples"])
    valid = (counts > 0) & (counts < spec["samples"])
    scale = np.zeros(len(freq), dtype="<f8")
    scale[valid] = 1.0 / (2.0 * freq[valid] * (1.0 - freq[valid]))
    require_equal(digest(scale), spec["std_weights_sha256"], "standardized weights")
    return scale


def stats(times):
    if len(times) != TRIALS or not all(np.isfinite(t) and t > 0 for t in times):
        raise ValueError("expected ten positive finite timings")
    return {
        "n": len(times),
        "mean_s": statistics.mean(times),
        "sd_s": statistics.stdev(times),
        "median_s": statistics.median(times),
        "min_s": min(times),
        "max_s": max(times),
    }


class Energy:
    """Read the allocated device's NVML counter by PCI address, never by ordinal."""

    def __init__(self, pci_bus):
        self.lib = None
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
            if lib.nvmlInit_v2():
                return
            self.handle = ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByPciBusId_v2(pci_bus.encode(), ctypes.byref(self.handle)):
                return
            self.lib = lib
        except (AttributeError, OSError):
            return

    def read(self):
        if self.lib is None:
            return None
        value = ctypes.c_ulonglong()
        try:
            status = self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handle, ctypes.byref(value))
        except AttributeError:
            return None
        return None if status else value.value


def pca_trial(cp, op, weights, host, output, cap, steps, profile=False):
    phases = []

    def mark(phase):
        sync(cp)
        phases.append((phase, perf_counter()))

    def profiled_apply(v):
        up = product(op, v, "up")
        mark("up")
        scaled = weights * up
        mark("weight")
        result = product(op, scaled, "down")
        mark("down")
        return result

    # Time the first upload through delivery of all 30 PCs in pinned host memory.
    sync(cp)
    t0 = perf_counter()
    x = cp.asarray(host)
    if profile:
        mark("upload")
    lam, vec, checks = matched_lanczos(
        cp,
        profiled_apply if profile else lambda v: raw_operator(op, weights, v),
        x,
        cap=cap,
        dtype=np.float32,
        fixed_steps=steps,
        mark=mark if profile else None,
    )
    cp.ascontiguousarray(vec.T).get(out=output, blocking=False)
    sync(cp)
    elapsed = perf_counter() - t0
    if profile:
        mark("readout")
        last = t0
        durations = {}
        for key, end in phases:
            durations.setdefault(key, []).append(end - last)
            last = end
        emit("synchronized_profile", phase_seconds=durations, steps=checks[-1][0])
    if not np.isfinite(output).all() or not np.isfinite(lam).all() or not np.isfinite(checks).all():
        raise ValueError("invalid PCA result")
    return lam, checks, elapsed


def run_pca(cp, op, spec, output_dir, mode, power):
    meta = spec["grg_digests"]
    cap = spec["basis_cap"]
    if mode == "fixed" and meta["samples"] == 6404:
        raise ValueError("public chr1 uses its own convergence trajectory")
    steps = 96 if mode == "fixed" else None
    t0 = perf_counter()
    counts = product(op, cp.ones(op.num_samples, cp.float32), "up").get()
    weight = cp.asarray(checked_weights(counts, meta), dtype=np.float32)
    sync(cp)
    emit(
        "validated_weights",
        seconds=perf_counter() - t0,
        carriers=meta["carriers_sha256"],
        std=meta["std_weights_sha256"],
    )
    host = pinned(cp, (op.num_samples,), np.float32)
    host[:] = make_start(spec)
    result = pinned(cp, (30, op.num_samples), np.float32)
    emit("start", seed=2024, sha256=digest(host), mode=mode, cap=cap, trial_count=TRIALS)
    _, checks, first = pca_trial(cp, op, weight, host, result, cap, steps)
    emit("first_call", seconds=first, checks=checks)
    # Buffer all deliveries to keep filesystem I/O and independent verification out of the batch.
    buffers = [pinned(cp, result.shape, np.float32) for _ in range(TRIALS)]
    for buf in buffers:
        buf.fill(0)
    records = []
    initial = power.read()
    for buf in buffers:
        records.append(pca_trial(cp, op, weight, host, buf, cap, steps))
    final = power.read()
    joules = (
        (final - initial) / 1000
        if initial is not None and final is not None and final > initial
        else None
    )
    emit(
        "nvml_device_energy",
        joules=joules,
        count=TRIALS,
        joules_per_pca=None if joules is None else joules / TRIALS,
        scope="allocated device counter over timed batch including inter-call checks",
    )
    for i, (lam, checks, elapsed) in enumerate(records):
        emit(
            "trial",
            i=i,
            seconds=elapsed,
            steps=checks[-1][0],
            checks=checks,
            estimate_pass=checks[-1][1] <= TOL,
        )
        np.savez(output_dir / f"pc-{i:02d}.npz", lam=lam, vec=buffers[i], start=digest(host))
    emit("time_only", **stats([r[2] for r in records]), validation="pending")
    if mode == "fixed":
        for _ in range(TRIALS):
            pca_trial(cp, op, weight, host, result, cap, steps, profile=True)


def queries(cp, op, meta):
    for direction in ("up", "down"):
        v = signed_inputs(meta, direction)
        host = pinned(cp, v.shape, np.float32)
        host[:] = v
        nout = op.num_mutations if direction == "up" else op.num_samples
        out = pinned(cp, (nout,), np.float32)
        expected = np.empty((3, nout), dtype="<f8")
        samples = [[], [], []]
        # One cold call on vector 0, then ten complete rounds of three signed inputs.
        for rep in range(-1, TRIALS):
            for i, x in enumerate(host):
                sync(cp)
                t = perf_counter()
                product(op, cp.asarray(x), direction).get(out=out, blocking=False)
                sync(cp)
                elapsed = perf_counter() - t
                if rep < 0:
                    expected[i] = out
                    emit("query_warmup", direction=direction, vector=i, seconds=elapsed)
                    break
                if rep == 0 and i > 0:
                    expected[i] = out
                else:
                    np.testing.assert_array_equal(out, expected[i])
                samples[i].append(elapsed)
            if rep == 0:
                require_equal(
                    digest(expected), meta[direction]["expected_float64_sha256"], "signed oracle"
                )
        if cp.any(product(op, cp.zeros(v.shape[1], dtype=cp.float32), direction)).item():
            raise ValueError("nonzero response to zero input")
        rounds = [statistics.mean(values) for values in zip(*samples)]
        emit(
            "queries",
            direction=direction,
            samples_s=samples,
            round_means_s=rounds,
            round_summary=stats(rounds),
            max_abs_error=0,
            median_s=statistics.median(t for sample in samples for t in sample),
            per_vector=[stats(s) for s in samples],
            inputs=digest(host),
            expected=digest(expected),
            zero_pass=True,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("graph", choices=sorted(GRAPHS.keys() | QUERIES.keys()))
    p.add_argument("mode", choices=["preflight", "fixed", "converge", "queries", "setup"])
    p.add_argument("--artifact", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    spec = GRAPHS.get(a.graph)
    query = QUERIES.get(a.graph)
    if spec:
        make_start(spec)
    if query and a.mode in ("preflight", "queries"):
        for direction in ("up", "down"):
            signed_inputs(query, direction)
    if a.mode == "preflight":
        emit("preflight", graph=a.graph, start=spec and spec["start_sha256"], signed=bool(query))
        return
    if not a.artifact or not a.sha256 or not a.output:
        p.error("artifact, pinned artifact hash and output directory are required")
    if (a.mode == "queries" and not query) or (a.mode != "queries" and not spec):
        p.error("no matched input for this graph and mode")
    require_equal(sha256(a.artifact), a.sha256, "converted graph")
    a.output.mkdir(parents=True, exist_ok=False)
    batch = uuid4().hex
    (a.output / "identity.json").write_text(
        json.dumps({"graph": a.graph, "sha256": a.sha256, "mode": a.mode, "batch": batch})
    )
    meta = query if a.mode == "queries" else spec["grg_digests"]
    import cupy as cp

    require_equal(cp.cuda.runtime.getDeviceCount(), 1, "GPU count")
    dev = cp.cuda.Device()
    gpu = cp.cuda.runtime.getDeviceProperties(dev.id)["name"].decode()
    if "GH200" not in gpu:
        raise ValueError(gpu)
    emit(
        "device",
        name=gpu,
        runtime=cp.cuda.runtime.runtimeGetVersion(),
        driver=cp.cuda.runtime.driverGetVersion(),
        cupy=cp.__version__,
        pci=dev.pci_bus_id,
    )
    emit(
        "source",
        graph=a.graph,
        artifact_sha256=a.sha256,
        batch=batch,
        expected_grg_sha256=meta.get("file_sha256", meta.get("grg_sha256")),
        job=os.getenv("SLURM_JOB_ID"),
    )
    with ExitStack() as stack:
        t = perf_counter()
        (op,) = load_ops([a.artifact], [0], stack, False, np.float32)
        sync(cp)
        emit("load_and_capture", seconds=perf_counter() - t)
        require_equal(
            (op.num_samples, op.num_mutations), (meta["samples"], meta["mutations"]), "shape"
        )
        if op.has_missing_data:
            raise ValueError("missing data in graph")
        if a.mode == "queries":
            queries(cp, op, query)
        elif a.mode != "setup":
            run_pca(cp, op, spec, a.output, a.mode, Energy(dev.pci_bus_id))


if __name__ == "__main__":
    main()
