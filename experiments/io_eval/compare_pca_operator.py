"""Compare FP64 mirrored PCA through the saved component file, or verify a saved result.

Run on Neocortex with OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. Each repetition
uses a fresh process. The app timer starts at invocation of dld_pca.py and stops on
its successful return after saving the file. Archive quality checks follow it.
"""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import shlex
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
DLD = HERE if (HERE / "dld_pca.py").is_file() else HERE.parent.parent / "trsv/dld"
sys.path.insert(0, str(DLD))
from benchmark_pca_cpu import check_components


def peak_mib(who):
    return resource.getrusage(who).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def one(build, reference, operator, operation):
    import dld_pca as dp
    from dld_matrix import build_system, fused_scale_values
    with np.load(reference, allow_pickle=False) as archive:
        k = len(archive["lam"])
    if operation == "solve":
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp, "pcs.npz")
            cmd = [sys.executable, str(DLD / "dld_pca.py"), "ref", "--build", str(build),
                   "--mirror", "--k", str(k), "--tol", "1e-6", "--seed", "2024", "--solver", "arpack",
                   "--fp64-operator", operator, "--out", str(out)]
            start = perf_counter()
            proc = subprocess.run(cmd, cwd=build, capture_output=True, text=True)
            seconds = perf_counter() - start
            if proc.returncode:
                raise RuntimeError(proc.stderr[-4096:])
            lines = proc.stdout.splitlines()
            actual, = [s.split()[-1] for s in lines if s.startswith("PCA_FP64_OPERATOR ")]
            stages, = [dict(field.split("=", 1) for field in s.split(",")[1:])
                       for s in lines if s.startswith("PCA_CPU_REFERENCE,")]
            quality = check_components(out, reference, k, 1e-6)
            with np.load(out, allow_pickle=False) as a, np.load(reference, allow_pickle=False) as ref:
                diff = float(np.max(np.abs(a["resid"] - ref["resid"])))
        peak = peak_mib(resource.RUSAGE_CHILDREN)
        return dict(actual=actual, file_to_exit_s=seconds, peak_mib=peak, stages=stages,
                    max_residual_difference=diff, **quality)
    cfg = json.loads((build / "artifact_path.json").read_text())["matrix"]
    mcfg = dict(cfg, fused=False)
    for key in ("file", "cutoffs", "outputs"):
        mcfg[key] = str(build / cfg[key])
    with np.load(reference, allow_pickle=False) as ref:
        vectors, lam, ids, old_resid = np.ascontiguousarray(ref["vec"].T), ref["lam"], ref["x_rows"], ref["resid"]
    if (vectors.shape != (k, len(ids)) or ids.ndim != 1 or old_resid.shape != (k,)
            or not np.all(np.isfinite(lam) & (lam > 0))):
        raise ValueError("invalid saved component dimensions or eigenvalues")
    start = perf_counter()
    system = build_system(mcfg)
    x_rows = np.flatnonzero(np.diff(system["N"].indptr) == 0)
    if not np.array_equal(x_rows, ids):
        raise ValueError("component file uses a different sample order")
    op = dp.make_mirror_op(system["N"], system["height"], x_rows, np.flatnonzero(system["y_rows"]),
                           fused_scale_values(system["K"], str(build / cfg["fused_scale"])), operator)
    del system
    ready = perf_counter()
    residuals = np.array([np.linalg.norm(av - lam[j] * vectors[j]) / lam[j]
                          for j, av in enumerate(dp.centered_products(op, vectors))])
    end = perf_counter()
    if len(residuals) != k or not np.allclose(residuals, old_resid, atol=1e-13, rtol=1e-6):
        raise ValueError("FP64 residuals differ from the original full-graph result")
    return dict(actual=type(op).__name__, file_to_operator_s=ready-start, verify_s=end-ready,
                file_to_residuals_s=end-start, rows=op.K, samples=len(x_rows), components=k,
                max_resid=float(max(residuals)), max_residual_difference=float(np.max(np.abs(residuals-old_resid))),
                peak_mib=peak_mib(resource.RUSAGE_SELF))


def service(args):
    """Stage the same files once, then run all fresh processes on one CPU worker."""
    from cerebras.sdk.client import SdkLauncher
    sys.path.insert(0, str(DLD.parent))
    from launch_trsv import stage_big

    manifest = json.loads((args.sim_build / "artifact_path.json").read_text())
    if not manifest.get("sim") or min(args.memory_gib, args.cores) < 1:
        raise ValueError("a simulator allocation and positive CPU and memory requests are required")
    artifact = (args.sim_build / manifest["artifact_path"]).resolve(strict=True)
    cfg = json.loads((args.build / "artifact_path.json").read_text())
    reference = args.reference.resolve(strict=True)
    files = [Path(__file__).resolve(), HERE / "benchmark_pca_cpu.py", DLD / "dld_pca.py",
             DLD / "dld_matrix.py", DLD / "io_native.so", DLD.parent / "trsv_gen.py", reference]
    for key in ("file", "cutoffs", "outputs", "fused_scale"):
        path = (args.build / cfg["matrix"][key]).absolute()
        if not path.is_file():
            raise FileNotFoundError(path)
        cfg["matrix"][key] = path.name
        files.append(path)
    with tempfile.TemporaryDirectory() as tmp:
        meta = Path(tmp, "artifact_path.json")
        meta.write_text(json.dumps(cfg))
        files.append(meta)
        if len({f.name for f in files}) != len(files):
            raise ValueError("staged filenames collide")
        with SdkLauncher(str(artifact), simulator=True, disable_version_check=True,
                         resource_cpu=args.cores * 1000, resource_mem=args.memory_gib << 30) as launcher:
            joins = [cmd for f in files if (cmd := stage_big(launcher, str(f)))]
            threads = [f"{name}={args.cores}" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")]
            cmd = ["env", *threads,
                   "cs_python", Path(__file__).name, ".", reference.name,
                   "--chromosome", str(args.chromosome), "--operation", args.operation, "--modes", *args.modes]
            response = launcher.run(" && ".join([*joins, shlex.join(cmd)]))
    print(response, flush=True)
    rows = [json.loads(s) for s in response.splitlines() if s.startswith('{"chromosome":')]
    if [r["mode"] for r in rows] != list(args.modes):
        raise ValueError("CPU worker returned an incomplete trial series")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path)
    p.add_argument("reference", type=Path, help="saved FP64 ARPACK application result including residuals")
    p.add_argument("--chromosome", type=int, required=True)
    p.add_argument("--operation", choices=("solve", "verify"), default="solve")
    p.add_argument("--modes", nargs="+", choices=("scipy", "auto"), default=("scipy", "auto", "auto", "scipy"))
    p.add_argument("--sim-build", type=Path, help="run on one scheduled Neocortex CPU worker")
    p.add_argument("--memory-gib", type=int, default=40)
    p.add_argument("--cores", type=int, default=1, help="CPU cores and BLAS threads in the scheduled allocation")
    a = p.parse_args()
    if a.sim_build:
        service(a)
        return
    source = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
              (DLD / "dld_pca.py", DLD / "dld_matrix.py", DLD / "io_native.so")}
    for trial, mode in enumerate(a.modes, 1):
        cmd = [sys.executable, __file__, "one", str(a.build.resolve()), str(a.reference.resolve()), mode, a.operation]
        row = json.loads(subprocess.check_output(cmd, text=True))
        if row["actual"] != {"auto": "UnitMirrorOp", "scipy": "MirrorOp"}[mode]:
            raise ValueError("this comparison requires the native unit-weight implementation and its SciPy control")
        print(json.dumps(dict(chromosome=a.chromosome, operation=a.operation, mode=mode, trial=trial, sources=source, **row)), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["one"]:
        print(json.dumps(one(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5])))
    else:
        main()
