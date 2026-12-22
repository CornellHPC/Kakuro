"""Time the production GRG or PCA host planner in fresh processes on one scheduled CPU worker."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import resource
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]


def trial_order(stage):
    modes = {"column": ("original", "bucket"), "csr": ("bucket", "csr"), "all": ("original", "bucket", "csr")}[stage]
    return modes + modes[::-1]


def one(config, mode):
    from compare_plan_order import fingerprint
    from compile_dld import make_plan
    from dld_plan import device_params

    cfg = json.loads(config.read_text())
    if mode not in ("original", "bucket", "csr"):
        raise ValueError(f"unknown planning method {mode}")
    os.environ["DLD_PLAN_BUCKETS"] = "0" if mode == "original" else "1"
    os.environ["DLD_PLAN_SLOTS"] = os.environ["DLD_PLAN_BOUNDS"] = "1" if mode == "csr" else "0"
    output = StringIO()
    with redirect_stdout(output):
        start = perf_counter()
        system, plan, _ = make_plan(cfg["matrix"], cfg["plan"])
        seconds = perf_counter() - start
    logs = output.getvalue()
    used = "stable bucket order:" in logs
    slots, bounds = "CSR row slots:" in logs, "CSR chunk bounds:" in logs
    if (slots, bounds) != (mode == "csr", mode == "csr"):
        raise ValueError("requested CSR planning loops did not run, or a control used them")
    if used and mode == "original":
        raise ValueError("baseline unexpectedly used the native counting sort")
    params = cfg["params"]
    computed = device_params(plan, int(params["MAX_TS"]))
    for key, value in computed.items():
        if int(value) != int(params[key]):
            raise ValueError(f"planned capacity {key} differs from the compiled artifact")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    digest = sha256()
    fingerprint(vars(plan), digest)
    print(json.dumps(dict(mode=mode, bucket_used=used, row_slots_used=slots, chunk_bounds_used=bounds, seconds=seconds, rows=system["K"],
                          edges=system["nnz"], grid=plan.S, sha256=digest.hexdigest(),
                          peak_mib=rss / (2**20 if sys.platform == "darwin" else 1024))))


def worker(config, stage="column"):
    expected = None
    for mode in trial_order(stage):
        row = json.loads(subprocess.check_output(
            [sys.executable, __file__, "one", str(config), mode], text=True))
        if expected is not None and row["sha256"] != expected:
            raise ValueError("production plan arrays or metadata changed")
        expected = row["sha256"]
        print("FULL_PLAN " + json.dumps(row), flush=True)


def run_on_plan_worker(build, service, mem_gib, worker_files, worker_args):
    """Stage the build's input files and invoke a host-only comparison on a scheduled CPU."""
    from cerebras.sdk.client import SdkLauncher
    sys.path.insert(0, str(ROOT / "trsv"))
    from launch_trsv import stage_big

    cfg = json.loads((build / "artifact_path.json").read_text())
    sim = json.loads((service / "artifact_path.json").read_text())
    if cfg.get("kernel") != "dld" or not sim.get("sim") or mem_gib < 1:
        raise ValueError("use a DLD build, a simulator service and a positive memory request")
    artifact = (service / sim["artifact_path"]).resolve(strict=True)
    files = list(worker_files)
    files.extend(ROOT / "trsv/dld" / name for name in
                 ("dld_plan.py", "compile_dld.py", "dld_matrix.py", "io_native.so"))
    files.extend(ROOT / "trsv" / name for name in
                 ("sdk_compile.py", "trsv_gen.py", "compile_trsv.py", "trsv_partition.py", "predict_trsv.py"))
    for part, key in (("matrix", "file"), ("matrix", "cutoffs"), ("matrix", "outputs"),
                      ("matrix", "fused_scale"), ("plan", "schedule")):
        value = cfg[part].get(key)
        if value and str(value).endswith((".npy", ".npz")):
            path = build / value
            files.append(path)
            cfg[part][key] = path.name
    if len({p.name for p in files}) != len(files) or not all(p.is_file() for p in files):
        raise ValueError("staged files must exist and have distinct names")
    with TemporaryDirectory() as tmp:
        meta = Path(tmp) / "plan-config.json"
        meta.write_text(json.dumps(cfg))
        cmd = ["env", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=1", "cs_python",
               worker_files[0].name, "worker", meta.name, *worker_args]
        with SdkLauncher(str(artifact), simulator=True, disable_version_check=True,
                         resource_cpu=1000, resource_mem=mem_gib << 30) as launcher:
            joins = [stage_big(launcher, str(path.absolute())) for path in (*files, meta)]
            response = launcher.run(" && ".join([*(s for s in joins if s), shlex.join(cmd)]))
    return response


def launch():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", type=Path, help="production square DLD GRG query or PCA build")
    p.add_argument("service", type=Path, help="compatible simulator service artifact")
    p.add_argument("--mem-gib", type=int, required=True)
    p.add_argument("--stage", choices=("column", "csr", "all"), default="column",
                   help="compare column ordering, compare the two CSR loops with fixed column order, or compare all three planners")
    args = p.parse_args()
    response = run_on_plan_worker(args.build, args.service, args.mem_gib,
                                  [Path(__file__), Path(__file__).with_name("compare_plan_order.py")],
                                  [args.stage])
    print(response, flush=True)
    rows = [json.loads(s[len("FULL_PLAN "):]) for s in response.splitlines() if s.startswith("FULL_PLAN ")]
    if tuple(r["mode"] for r in rows) != trial_order(args.stage) or len({r["sha256"] for r in rows}) != 1:
        raise ValueError("missing or mismatched production plan trial")


if __name__ == "__main__":
    if sys.argv[1:2] == ["one"]:
        one(Path(sys.argv[2]), sys.argv[3])
    elif sys.argv[1:2] == ["worker"]:
        worker(Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "column")
    else:
        launch()
