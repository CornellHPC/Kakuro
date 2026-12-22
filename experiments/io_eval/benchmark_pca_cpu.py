"""Run the repository's FP64 PCA solver on a scheduled Neocortex CPU worker.

Use the same matrix description as the CS-3 PCA build. Each invocation creates
a fresh result directory and returns every component to the requesting host.
The simulator artifact selects a CPU service allocation; no fabric code runs.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
from time import perf_counter

import numpy as np


def check_components(path, reference, k, tol):
    with np.load(path, allow_pickle=False) as out, np.load(reference, allow_pickle=False) as ref:
        ids, ref_ids = out["x_rows"], ref["x_rows"]
        v, lam, resid = out["vec"], out["lam"], out["resid"]
        if (ids.ndim != 1 or ids.shape != ref_ids.shape or len(np.unique(ids)) != len(ids)
                or v.shape != (len(ids), k) or lam.shape != (k,) or resid.shape != (k,)):
            raise ValueError("unexpected PCA output dimensions or sample IDs")
        order = np.argsort(ref_ids)
        at = np.searchsorted(ref_ids[order], ids)
        if np.any(at >= len(ids)) or not np.array_equal(ref_ids[order[at]], ids):
            raise ValueError("sample sets differ")
        ref_vec = ref["vec"][order[at], :k]
        error = np.abs(lam / ref["lam"][:k] - 1)
        norms = np.linalg.norm(v, axis=0)
        cos = np.abs(np.einsum("ij,ij->j", v, ref_vec)) / (norms * np.linalg.norm(ref_vec, axis=0))
        gram_error = float(np.max(np.abs(v.T @ v - np.eye(k))))
        if not (np.all(error < 1e-5) and np.all(cos > .999) and np.all((0 <= resid) & (resid <= tol))
                and gram_error < 1e-8):
            raise ValueError(f"CPU validation failed: eigenvalue {error.max()}, cosine {cos.min()}, residual {resid.max()}")
        return dict(samples=len(ids), components=k, max_lam_rel=float(error.max()),
                    min_abs_cos=float(cos.min()), max_resid=float(resid.max()), max_gram_error=gram_error)


def worker(k, tol, seed, solver="arpack", check_steps=32, fp64_operator="scipy"):
    import scipy
    from product_output import file_digest

    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    quota = Path("/sys/fs/cgroup/cpu.max")
    if quota.is_file():
        cpu_quota = quota.read_text().strip()
    else:
        root = Path("/sys/fs/cgroup/cpu")
        cpu_quota = [p.read_text().strip() if p.is_file() else None
                     for p in (root / "cpu.cfs_quota_us", root / "cpu.cfs_period_us")]
    output = Path("cpu-pcs.npz")
    print("CPU_PLATFORM", json.dumps(dict(cpu=cpu, affinity=len(os.sched_getaffinity(0)), quota=cpu_quota,
          threads=os.environ["OPENBLAS_NUM_THREADS"], python=platform.python_version(),
          numpy=np.__version__, scipy=scipy.__version__)), flush=True)
    subprocess.run([sys.executable, "dld_pca.py", "ref", "--mirror", "--build", ".", "--k", str(k),
                    "--tol", str(tol), "--seed", str(seed), "--out", str(output),
                    "--solver", solver, "--check-steps", str(check_steps), "--fp64-operator", fp64_operator], check=True)
    print("CPU_FILE", json.dumps(dict(bytes=output.stat().st_size, sha256=file_digest(output))), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    p.add_argument("sim_build", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("out", type=Path, help="new result directory")
    p.add_argument("--components", type=int, default=30)
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--solver", choices=("arpack", "wafer-lanczos"), default="arpack")
    p.add_argument("--fp64-operator", choices=("auto", "scipy"), default="scipy")
    p.add_argument("--check-steps", type=int, choices=range(1, 33), default=32)
    p.add_argument("--cores", type=int, default=4)
    p.add_argument("--mem-gib", type=int, required=True)
    a = p.parse_args()
    if min(a.cores, a.mem_gib, a.components) < 1 or not np.isfinite(a.tol) or a.tol <= 0:
        p.error("positive resources, component count and tolerance required")
    from cerebras.sdk.client import SdkLauncher
    root = Path(__file__).resolve().parents[2] / "trsv"
    sys.path.insert(0, str(root))
    from launch_trsv import stage_big
    from product_output import file_digest
    sim = json.loads((a.sim_build / "artifact_path.json").read_text())
    if not sim.get("sim"):
        p.error("the service artifact must be a simulator build")
    artifact = (a.sim_build / sim["artifact_path"]).resolve(strict=True)
    cfg = json.loads((a.build / "artifact_path.json").read_text())
    if not cfg.get("matrix", {}).get("fused_scale"):
        p.error("the PCA build must include its standardized weights")
    files = [Path(__file__).resolve(), root / "product_output.py", root / "dld/dld_pca.py",
             root / "dld/dld_matrix.py", *(root / f for f in ("trsv_gen.py", "compile_trsv.py",
                                                             "trsv_partition.py", "sdk_compile.py"))]
    native = root / "dld/io_native.so"
    if native.is_file():
        files.append(native)
    for key in ("file", "cutoffs", "outputs", "fused_scale"):
        if cfg["matrix"].get(key):
            source = (a.build / cfg["matrix"][key]).absolute()
            if not source.is_file():
                raise FileNotFoundError(source)
            files.append(source)
            cfg["matrix"][key] = source.name
    reference = a.reference.resolve(strict=True)
    a.out.mkdir(mode=0o700)
    os.chdir(a.out)
    meta = Path("artifact_path.json").absolute()
    meta.write_text(json.dumps(cfg))
    files.append(meta)
    if len({f.name for f in files}) != len(files):
        raise ValueError("staged filenames collide")
    t0 = perf_counter()
    with SdkLauncher(str(artifact), simulator=True, disable_version_check=True,
                     resource_cpu=a.cores * 1000, resource_mem=a.mem_gib << 30) as launcher:
        t1 = perf_counter()
        joins = []
        for f in files:
            cmd = stage_big(launcher, str(f))
            if cmd:
                joins.append(cmd)
        t2 = perf_counter()
        env = [f"{name}={a.cores}" for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")]
        cmd = ["env", *env, "cs_python", Path(__file__).name, "worker", str(a.components), str(a.tol), str(a.seed),
               a.solver, str(a.check_steps), a.fp64_operator]
        response = launcher.run(" && ".join([*joins, shlex.join(cmd)]))
        t3 = perf_counter()
        Path("worker.log").write_text(response)
        print(response, flush=True)
        row, = [json.loads(s[9:]) for s in response.splitlines() if s.startswith("CPU_FILE ")]
        part = Path("cpu-pcs.partial.npz")
        download_start = perf_counter()
        launcher.download_artifact("cpu-pcs.npz", str(part.absolute()))
        t4 = perf_counter()
    if part.stat().st_size != row["bytes"] or file_digest(part) != row["sha256"]:
        raise ValueError("returned archive size or digest differs")
    quality = check_components(part, reference, a.components, a.tol)
    part.rename("cpu-pcs.npz")
    report = dict(**row, **quality, seed=a.seed, tol=a.tol, solver=a.solver, requested_cores=a.cores,
                  fp64_operator=a.fp64_operator, requested_mem_gib=a.mem_gib, session_open_s=t1-t0, stage_s=t2-t1,
                  run_call_s=t3-t2, download_s=t4-t3, launcher_to_file_s=t4-t0,
                  transfer_s=t4-download_start, session_ready_to_download_s=t4-t1,
                  session_start_to_download_s=t4-t0, session_start_to_checked_file_s=perf_counter()-t0)
    Path("delivery.json").write_text(json.dumps(report, indent=2) + "\n")
    print("CPU_DELIVERY", json.dumps(report), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker(int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]),
               sys.argv[5] if len(sys.argv) > 5 else "arpack", int(sys.argv[6]) if len(sys.argv) > 6 else 32,
               sys.argv[7] if len(sys.argv) > 7 else "scipy")
    else:
        main()
