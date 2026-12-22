#!/usr/bin/env python3
"""
launch_dld.py — run the compiled DLD solve on the CS-3 (or the appliance simulator) via SdkLauncher.
Reads artifact_path.json (compile_dld.py, or an off-queue build), stages the driver and every module
it imports plus the matrix file (split if > 1.9 GB) and optional real right-hand sides, and runs
run_dld_test.py on the worker.

  python3 launch_dld.py --solves 10 --barrier [--rhs ../../chr1.merged.igd.final_rhs.npz]
"""
import argparse
import json
import os
import sys
import tempfile
import shlex
import time
import uuid
import zipfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
from launch_trsv import stage_big        # noqa: E402


def main():
    from cerebras.sdk.client import SdkLauncher
    ap = argparse.ArgumentParser()
    ap.add_argument("--x-seed", type=int, default=None)
    ap.add_argument("--rtol", type=float, default=1e-3)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--solves", type=int, default=0)
    ap.add_argument("--barrier", action="store_true")
    ap.add_argument("--rhs", default=None, help="<prefix>_rhs.npz from grg_rhs.py (binary GRG only); staged")
    ap.add_argument("--prof-rects", default=None, help="event log rectangles of a --prof build: 'x,y,w,h;...'")
    ap.add_argument("--prof-cp", action="store_true", help="run_dld_test.py --prof-cp: the measured critical path")
    ap.add_argument("--prof-solves", type=int, default=0, help="run_dld_test.py --prof-solves: the event logs of the "
                    "first N timed solves too (downloaded as prof_events_s<k>.npz)")
    ap.add_argument("--prof-save", action="store_true", help="... and download the raw logs (prof_events.npz)")
    ap.add_argument("--launch-gap-ms", type=float, default=0.0, help="run_dld_test.py --launch-gap-ms")
    ap.add_argument("--save-times", action="store_true", help="run_dld_test.py --save-times, and download dld_times.npz")
    ap.add_argument("--io", default=None, choices=["nb", "block", "legacy"], help="per-solve calls (run_dld_test.py)")
    ap.add_argument("--batch", type=int, default=0, help="--io nb: solves queued before the wait")
    ap.add_argument("--modes", default=None, help="several per-solve sequences in one run: 'nb:1,nb:8,block,bar,legacy'")
    ap.add_argument("--emulate", action="store_true", help="also run the host emulator on the worker (small grids)")
    ap.add_argument("--mem-gb", type=int, default=int(os.environ.get("DLD_LAUNCH_MEM_GB", "0") or 0),
                    help="memory the job asks for on the worker, GiB (SdkLauncher resource_mem; the SDK's default is "
                         "67 GiB, and the driver is ended when it passes its request: the chr1 fused plan, 1.1 B "
                         "nonzeros, needed 68 GB before its memory cuts and needs more with values). The worker "
                         "nodes have 162 Gi allocatable. Also DLD_LAUNCH_MEM_GB")
    ap.add_argument("--pca", default=None, help="run the PCA driver (run_pca.py) of a --pca build instead, with these "
                    "arguments, e.g. '--npc 10 --m 8 --check --ref ref.npz --time-iters 64' (a --ref file is staged)")
    ap.add_argument("--pca-output", help="download the verified PCA components to this local NPZ file")
    ap.add_argument("--mirror-run", default=None, help="run run_mirror.py of a --mirror build instead, with these "
                    "arguments, e.g. '--solves 5' (solves against float64 G D G^T, cycles per solve)")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--down-queries", help="mutation-to-haplotype query archive from down_query.py")
    group.add_argument("--up-queries", help="haplotype-to-mutation query archive from down_query.py")
    ap.add_argument("--query-atol", type=float, default=0.0)
    ap.add_argument("--query-apply", action="store_true", help="compute each input once without a reference and return it")
    ap.add_argument("--query-output", help="download mutation or haplotype product rows to this NPY file")
    ap.add_argument("--query-transfer", choices=["blocking", "queued", "paired"], default="blocking",
                    help="issue one biological query with blocking or queued SDK calls, or compare both")
    ap.add_argument("--query-rtol", type=float, default=0.0)
    ap.add_argument("--query-pack", choices=["bincount", "grouped", "compact", "paired", "paired-compact"], default="bincount",
                    help="DOWN input packing. paired compares bincount/grouped; paired-compact compares grouped/compact. Native packers need io_native.so")
    a = ap.parse_args()
    request_start = time.perf_counter()
    if a.pca_output and (a.pca is None or a.mirror_run is not None):
        ap.error("--pca-output requires the --pca driver")
    query = a.down_queries or a.up_queries
    if a.query_transfer != "blocking" and (not query or (a.query_apply and a.query_transfer == "paired")):
        ap.error("--query-transfer requires a genotype query and a single transfer mode for --query-apply")
    if a.query_apply and (not query or not a.query_output or a.solves or a.query_pack in ("paired", "paired-compact")):
        ap.error("--query-apply requires query inputs, --query-output, one packer and no repeated solves")
    if a.query_output:
        destination = os.path.abspath(a.query_output)
        if (not query or not os.path.isdir(os.path.dirname(destination)) or os.path.isdir(destination)
                or os.path.realpath(destination) in {os.path.realpath(path) for path in (query, "artifact_path.json")}):
            ap.error("--query-output requires a query and a distinct output file in an existing directory")
        remote_output = f"products-{uuid.uuid4().hex}.npy"
    if query and (a.pca is not None or a.mirror_run is not None or a.rhs or a.emulate or (not a.query_apply and a.solves < 1)):
        ap.error("standalone queries require --solves and are a separate driver mode")
    with open("artifact_path.json", encoding="utf-8") as f:
        data = json.load(f)
    sim = data.get("sim", False)
    cmaddr = "" if sim else "--cmaddr %CMADDR% "
    run_cmd = f"cs_python run_dld_test.py --name {data['name']} {cmaddr}--rtol {a.rtol}"
    if query:
        flag = "--down-queries" if a.down_queries else "--up-queries"
        run_cmd += (f" {flag} {shlex.quote(os.path.basename(query))} --query-atol {a.query_atol}"
                    f" --query-rtol {a.query_rtol} --query-pack {a.query_pack} --query-transfer {a.query_transfer}")
    if a.query_apply:
        run_cmd += " --query-apply"
    if a.query_output:
        run_cmd += f" --query-output {remote_output}"
    if a.x_seed is not None:
        run_cmd += f" --x-seed {a.x_seed}"
    if a.no_verify:
        run_cmd += " --no-verify"
    if a.solves:
        run_cmd += f" --solves {a.solves}"
    if a.barrier:
        run_cmd += " --barrier"
    if a.rhs:
        run_cmd += f" --rhs {shlex.quote(os.path.basename(a.rhs))}"
    if a.prof_rects:
        run_cmd += f" --prof-rects '{a.prof_rects}'"
    if a.prof_cp:
        run_cmd += " --prof-cp"
    if a.prof_save:
        run_cmd += " --prof-save"
    if a.prof_solves:
        run_cmd += f" --prof-solves {a.prof_solves}"
    if a.save_times:
        run_cmd += " --save-times"
    if a.launch_gap_ms > 0:
        run_cmd += f" --launch-gap-ms {a.launch_gap_ms}"
    if a.io:
        run_cmd += f" --io {a.io}"
    if a.batch:
        run_cmd += f" --batch {a.batch}"
    if a.modes:
        run_cmd += f" --modes {a.modes}"
    if a.emulate:
        run_cmd += " --emulate"
    pca_ref = None
    if a.pca is not None:
        pa = shlex.split(a.pca)
        if "--ref" in pa:                                    # staged into the cwd: the driver opens the basename
            i = pa.index("--ref")
            pca_ref = os.path.abspath(pa[i + 1])
            pa[i + 1] = os.path.basename(pa[i + 1])
        if a.pca_output:
            destination = os.path.abspath(a.pca_output)
            if not os.path.isdir(os.path.dirname(destination)) or os.path.isdir(destination):
                ap.error("--pca-output requires a file in an existing directory")
            remote_output = f"pca-components-{uuid.uuid4().hex}.npz"
            pa.extend(["--output", remote_output])
        run_cmd = f"cs_python run_pca.py --name {data['name']} {cmaddr}" + shlex.join(pa)
    if a.query_output or a.pca_output:
        inputs = [data["artifact_path"], data.get("plan", {}).get("schedule"), "artifact_path.json", query, pca_ref]
        inputs += [data["matrix"].get(key) for key in ("file", "cutoffs", "outputs", "fused_scale")]
        if os.path.realpath(destination) in {os.path.realpath(x) for x in inputs if isinstance(x, str)}:
            ap.error("the output would overwrite an input or compiled artifact")
    if a.mirror_run is not None:
        run_cmd = f"cs_python run_mirror.py --name {data['name']} {cmaddr}" + a.mirror_run
    print(f"artifact_path: {data['artifact_path']}\nrun command:   {run_cmd}")
    print(f"Launching on {'SIMULATOR' if sim else 'CS-3 hardware'}...", flush=True)
    up = os.path.dirname(_HERE)
    lkw = dict(resource_mem=a.mem_gb << 30) if a.mem_gb > 0 else {}
    if lkw:
        print(f"worker memory request: {a.mem_gb} GiB")
    open_start = time.perf_counter()
    with SdkLauncher(data["artifact_path"], simulator=sim, disable_version_check=True, **lkw) as launcher:
        stage_start = time.perf_counter()
        for fn in ("run_dld_test.py", "dld_plan.py", "dld_matrix.py", "compile_dld.py", "dld_io.py", "run_pca.py",
                   "dld_pca.py", "dld_mirror.py", "run_mirror.py", "prof_cp.py"):
            launcher.stage(os.path.join(_HERE, fn))
        # dld_matrix imports compile_trsv.build_matrix (-> trsv_gen, trsv_partition, sdk_compile, predict_trsv)
        for fn in ("trsv_gen.py", "trsv_partition.py", "compile_trsv.py", "sdk_compile.py", "predict_trsv.py"):
            launcher.stage(os.path.join(up, fn))
        if os.path.exists(os.path.join(_HERE, "io_native.so")):   # threaded host pack / unpack (build_io_native.sh)
            launcher.stage(os.path.join(_HERE, "io_native.so"))
        launcher.stage(os.path.abspath("artifact_path.json"))
        if data.get("plan", {}).get("schedule"):                # compile_dld.py --schedule: copy in the build dir
            launcher.stage(os.path.abspath(data["plan"]["schedule"]))
        reassemble = None
        m = data["matrix"]
        if m.get("file"):
            reassemble = stage_big(launcher, m["file"])
            if m.get("cutoffs"):
                launcher.stage(m["cutoffs"])
        if m.get("outputs"):
            launcher.stage(m["outputs"])
        if str(m.get("fused_scale") or "").endswith(".npy"):    # --fused-scale <file>: the per-row weights
            launcher.stage(m["fused_scale"])
        if pca_ref:
            launcher.stage(pca_ref)
        if query:
            launcher.stage(os.path.join(_HERE, "down_query.py"))
        if a.query_output or a.pca_output:
            import product_output
            launcher.stage(product_output.__file__)
        if a.rhs or query:
            r = stage_big(launcher, os.path.abspath(a.rhs or query))
            reassemble = f"{reassemble} && {r}" if (reassemble and r) else (reassemble or r)
        full = f"{reassemble} && {run_cmd}" if reassemble else run_cmd
        run_start = time.perf_counter()
        print("DLD_STAGE_TIMING", json.dumps(dict(prepare_s=open_start-request_start,
              session_open_s=stage_start-open_start, stage_s=run_start-stage_start)), flush=True)
        response = launcher.run(full)
        print("DLD_RUN_TIMING", json.dumps(dict(run_call_s=time.perf_counter()-run_start)), flush=True)
        print(response)
        if a.query_output:
            direction = "down" if a.down_queries else "up"
            product_output.download_products(launcher, response, remote_output, destination, direction, request_start,
                                             session_start=open_start, session_ready=stage_start)
        if a.pca_output:
            published = [line for line in response.splitlines() if line.startswith("PCA_OUTPUT,")]
            if len(published) != 1:
                # the driver publishes only when every check passed and the last run converged; the response is
                # printed above and the step logs below are still wanted, so this is a report, not an error
                print(f"PCA_DOWNLOAD_SKIPPED,published={len(published)} (no verified components from this job)")
                a.pca_output = None
        if a.pca_output:
            record = dict(field.split("=", 1) for field in published[0].split(",")[1:])
            with tempfile.TemporaryDirectory(dir=os.path.dirname(destination)) as tmp:
                partial = os.path.join(tmp, remote_output)
                t_download = time.perf_counter()
                launcher.download_artifact(remote_output, partial)
                downloaded_at = time.perf_counter()
                elapsed = downloaded_at - t_download
                if os.path.getsize(partial) != int(record["bytes"]) or product_output.file_digest(partial) != record["sha256"]:
                    raise ValueError("downloaded PCA components differ from the worker output")
                with zipfile.ZipFile(partial) as archive:
                    expected = {"lam.npy", "vec.npy", "x_rows.npy", "run.npy"}
                    backend = record.get("residual_backend", "fp64")
                    if backend not in ("fp64", "device", "both"):
                        raise ValueError("unknown PCA residual backend")
                    if backend != "fp64":
                        expected.add("residual_backend.npy")
                    if len(archive.namelist()) != len(expected) or set(archive.namelist()) != expected:
                        raise ValueError("incomplete PCA result archive")
                    if backend != "fp64":
                        import numpy as np
                        with archive.open("residual_backend.npy") as entry:
                            if np.load(entry, allow_pickle=False).item() != backend:
                                raise ValueError("PCA residual backend differs from the worker report")
                os.replace(partial, destination)
            print(f"PCA_DOWNLOAD,bytes={os.path.getsize(destination)},download_s={elapsed:.6f},"
                  f"session_ready_to_download_s={downloaded_at - stage_start:.6f},"
                  f"session_start_to_download_s={downloaded_at - open_start:.6f},"
                  f"launcher_to_file_s={time.perf_counter() - request_start:.6f},sha256={record['sha256']},path={destination}")
        if a.save_times:
            try:
                got = launcher.download_artifact("dld_times.npz", os.path.abspath("dld_times.npz"))
                print(f"downloaded {got}")
            except Exception as e_:
                print(f"dld_times.npz not downloaded: {type(e_).__name__}: {e_}")
        # event logs the driver saved on the worker: the single solve's (--prof-save), the mirror driver's
        # (--mirror-run '... --prof-save') and the PCA driver's single steps (--pca '... --prof-steps pca:30,lz:64')
        logs = ["prof_events.npz"] if a.prof_save else []
        if a.mirror_run is not None and "--prof-save" in a.mirror_run.split():
            logs.append("prof_mirror.npz")
        if a.pca is not None and "--prof-steps" in a.pca.split() and int(data.get("params", {}).get("PROF", 0)) > 0:
            pa_ = a.pca.split()
            for t_ in pa_[pa_.index("--prof-steps") + 1].split(","):
                if t_:
                    k_, _, v_ = t_.partition(":")
                    logs.append(f"prof_{k_}_{int(v_ or 0)}.npz")
        for fn in logs:
            try:
                got = launcher.download_artifact(fn, os.path.abspath(fn))
                print(f"downloaded {got}")
            except Exception as e_:                      # the analysis above is printed either way
                print(f"{fn} not downloaded: {type(e_).__name__}: {e_}")
        for k_ in range(1, a.prof_solves + 1):
            try:
                got = launcher.download_artifact(f"prof_events_s{k_}.npz", os.path.abspath(f"prof_events_s{k_}.npz"))
                print(f"downloaded {got}")
            except Exception as e_:
                print(f"prof_events_s{k_}.npz not downloaded: {type(e_).__name__}: {e_}")


if __name__ == "__main__":
    main()
