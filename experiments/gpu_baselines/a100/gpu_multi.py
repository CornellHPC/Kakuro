#!/usr/bin/env python3
"""gpu_multi.py -- four independent 1-GPU runs of the timed Lanczos PCA (gpu_lanczos.py: the wafer's Lanczos, 30 PCs,
Mikado's operator) at the same time on one Perlmutter GPU node, because Mikado puts each chromosome whole on one GPU
(RESULTS.md, "what Mikado supports"): the node's throughput, each job's slowdown from sharing the node, and the node's
energy per 30-PC PCA.

  orchestrator:  python gpu_multi.py orch --set NAME --graphs g0,g1,g2,g3 --reps r0,r1,r2,r3 --solo-ranks 0,1,..
                 starts one worker per GPU (CUDA_VISIBLE_DEVICES = rank, pinned with taskset to that GPU's CPU
                 affinity from `nvidia-smi topo -m`, 8 BLAS / OpenMP threads), waits until every worker has loaded and
                 warmed up, then runs the phases and reads the node's counters (pm_counters node / accel0..3 / cpu /
                 memory, NVML per GPU) at each phase's start and end -- ONE energy window per phase for the node:
                   solo64 / solo32  for each rank in --solo-ranks in turn: that rank alone (the others loaded, idle)
                   con64 / con32    all ranks at once, each its own reps of 30-PC PCAs back to back
  worker:        python gpu_multi.py work --rank r --graph path --reps R --sync DIR ...
                 loads the FP64 and FP32 operators (standardized weights from one FP64 UP of ones), runs one
                 untimed PCA per precision, writes ready_r, and for each phase waits for go_<phase>_r or go_<phase>,
                 runs R PCAs (each: start vector -> Ritz vectors in host memory, the timed PCA's boundary), writes done_<phase>_r
                 with every PCA's time and wall-clock start / end. Afterwards (untimed) the float64 check of the last
                 con64 and con32 PCA: relative residuals with the float64 operator, count <= 1e-6.
Throughput energy per PCA (homogeneous sets, 4 x the same graph) = node energy of the con window / PCAs completed.
"""
import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gpu_lanczos import Nvml, energy_snapshot, energy_delta  # noqa: E402

PHASES = ("solo64", "solo32", "con64", "con32")


def wait_for(paths, timeout, poll=0.01):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if all(os.path.exists(p) for p in paths):
            return True
        time.sleep(poll)
    return False


# ------------------------------------------------------------------------------------------------ worker
def worker(a):
    import cupy as cp
    from contextlib import ExitStack
    from gpu_lanczos import MikadoOp, std_weights, lanczos, ritz, verify

    def sync():
        cp.cuda.Device(0).synchronize()

    rec = dict(rank=a.rank, graph=a.graph, reps=a.reps, host=socket.gethostname(),
               cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"), cuda_home=os.environ.get("CUDA_HOME"),
               affinity=sorted(os.sched_getaffinity(0)), phases={})
    with ExitStack() as stack:
        op64 = MikadoOp(a.graph, np.float64, stack, kcap=a.kcap)
        D, winfo = std_weights(op64)
        op64.set_weights(D)
        op32 = MikadoOp(a.graph, np.float32, stack, kcap=a.kcap)
        op32.set_weights(D.astype(cp.float32))
        n = op64.n
        rec.update(n=n, m=op64.m, load64_s=op64.load_s, load32_s=op32.load_s)
        start = np.random.default_rng(a.seed).standard_normal(n).astype(np.float32)
        ops = {np.float64: op64, np.float32: op32}

        def one(dt):
            t0 = time.perf_counter()
            res = lanczos(cp, ops[dt], n, a.k, a.mmax, a.tol, a.check, dt, start, sync=sync)
            th, V, est = ritz(cp, res, a.k, dt)
            Vh = cp.asnumpy(V)
            sync()
            return time.perf_counter() - t0, res["steps"], float(est.max()), th, Vh

        for dt in (np.float64, np.float32):      # warm-up (untimed): cupy kernels, cuBLAS handles
            one(dt)
        open(os.path.join(a.sync, f"ready_{a.rank}"), "w").close()
        last = {}
        for ph in a.phases.split(","):
            dt = np.float64 if ph.endswith("64") else np.float32
            go = [os.path.join(a.sync, f"go_{ph}_{a.rank}"), os.path.join(a.sync, f"go_{ph}")]
            while not any(os.path.exists(p) for p in go):
                time.sleep(0.005)
            if os.path.exists(os.path.join(a.sync, f"skip_{ph}_{a.rank}")):
                continue
            w0 = time.time()
            rows = []
            for _ in range(a.reps):
                s, steps, est, th, Vh = one(dt)
                rows.append(dict(s=s, steps=steps, est_max=est))
                last[ph] = (th, Vh)
            w1 = time.time()
            rec["phases"][ph] = dict(wall_start=w0, wall_end=w1, runs=rows, mean_s=float(np.mean([r["s"] for r in rows])))
            with open(os.path.join(a.sync, f"done_{ph}_{a.rank}"), "w") as f:
                json.dump(rec["phases"][ph], f)
            print(f"WORKER rank={a.rank} {ph} reps={a.reps} mean_s={rec['phases'][ph]['mean_s']:.4f} "
                  f"steps={[r['steps'] for r in rows][:3]}", flush=True)
        for ph in ("con64", "con32"):                # float64 check of the last concurrent PCA (untimed)
            if ph in last:
                th, Vh = last[ph]
                rv = verify(op64, th, Vh)
                rec["phases"][ph]["check"] = dict(max_resid=max(rv), n_pass_1e6=int(sum(x <= 1e-6 for x in rv)))
                print(f"WORKER rank={a.rank} {ph} check max_resid={max(rv):.2e} pass={rec['phases'][ph]['check']['n_pass_1e6']}/30",
                      flush=True)
    with open(os.path.join(a.sync, f"worker_{a.rank}.json"), "w") as f:
        json.dump(rec, f, indent=1, default=float)


# ------------------------------------------------------------------------------------------------ orchestrator
def gpu_affinity():
    """CPU affinity per GPU from `nvidia-smi topo -m` (e.g. '48-63,112-127')."""
    out = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True).stdout
    aff = {}
    for line in out.splitlines():
        m = re.match(r"^\s*GPU(\d+)\s", line)
        if not m:
            continue
        toks = line.split()
        cand = [t for t in toks if re.fullmatch(r"\d+(-\d+)?(,\d+(-\d+)?)*", t) and ("-" in t or "," in t)]
        if cand:
            aff[int(m.group(1))] = cand[0]
    return aff, out


def orch(a):
    graphs = a.graphs.split(",")
    reps = [int(x) for x in a.reps.split(",")]
    ranks = list(range(len(graphs)))
    solo = [int(x) for x in a.solo_ranks.split(",")] if a.solo_ranks else []
    sync = os.path.join(a.out, f"sync_{a.set}")
    os.makedirs(sync, exist_ok=True)
    for f in os.listdir(sync):
        os.remove(os.path.join(sync, f))
    aff, topo = gpu_affinity()
    nv = Nvml()
    rec = dict(set=a.set, graphs=graphs, reps=reps, solo_ranks=solo, host=socket.gethostname(),
               job=os.environ.get("SLURM_JOB_ID"), affinity=aff, topo=topo, windows=[])
    print(f"ORCH set={a.set} graphs={graphs} reps={reps} affinity={aff}", flush=True)
    procs = []
    for r in ranks:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(r), OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8",
                   MKL_NUM_THREADS="8")
        cmd = ["taskset", "-c", aff.get(r, "0-255"), sys.executable, os.path.join(HERE, "gpu_multi.py"), "work",
               "--rank", str(r), "--graph", graphs[r], "--reps", str(reps[r]), "--sync", sync,
               "--phases", ",".join(PHASES), "--kcap", str(a.kcap)]
        log = open(os.path.join(a.out, f"{a.set}_worker{r}.log"), "w")
        procs.append((subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log))
    if not wait_for([os.path.join(sync, f"ready_{r}") for r in ranks], a.timeout):
        print("ORCH workers not ready (timeout)", flush=True)
    rec["ready_wall"] = time.time()
    time.sleep(2.0)
    i0 = energy_snapshot(nv); time.sleep(3.0); i1 = energy_snapshot(nv)
    rec["windows"].append(dict(phase="idle_loaded", ranks=[], **energy_delta(i0, i1, 0, "idle, all loaded, 3 s")))

    def window(ph, active):
        e0 = energy_snapshot(nv)
        w0 = time.time()
        if ph.startswith("con"):
            open(os.path.join(sync, f"go_{ph}"), "w").close()
        else:
            open(os.path.join(sync, f"go_{ph}_{active[0]}"), "w").close()
        wait_for([os.path.join(sync, f"done_{ph}_{r}") for r in active], a.timeout)
        e1 = energy_snapshot(nv)
        w1 = time.time()
        done = {r: json.load(open(os.path.join(sync, f"done_{ph}_{r}"))) for r in active}
        pcas = sum(len(d["runs"]) for d in done.values())
        d = energy_delta(e0, e1, pcas, f"{ph} ranks {active}")
        d.update(phase=ph, ranks=active, makespan_s=max(v["wall_end"] for v in done.values()) - w0,
                 per_rank_mean_s={r: v["mean_s"] for r, v in done.items()},
                 per_rank_last_end_s={r: v["wall_end"] - w0 for r, v in done.items()}, wall=(w0, w1))
        if "pm_energy_J" in d:
            d["node_J_per_pca"] = d["pm_energy_J"] / pcas
        rec["windows"].append(d)
        print("WINDOW", json.dumps({k: v for k, v in d.items() if k not in ("wall",)}, default=float), flush=True)

    for ph in ("solo64", "solo32"):
        for r in solo:
            window(ph, [r])
        for r in ranks:                                  # release ranks that have no solo run in this phase
            if r not in solo:
                open(os.path.join(sync, f"skip_{ph}_{r}"), "w").close()
                open(os.path.join(sync, f"go_{ph}_{r}"), "w").close()
    for ph in ("con64", "con32"):
        window(ph, ranks)
    for p, log in procs:
        p.wait(timeout=a.timeout)
        log.close()
    rec["workers"] = []
    for r in ranks:
        fn = os.path.join(sync, f"worker_{r}.json")
        rec["workers"].append(json.load(open(fn)) if os.path.exists(fn) else None)
    with open(os.path.join(a.out, f"multi_{a.set}.json"), "w") as f:
        json.dump(rec, f, indent=1, default=float)
    print("WROTE", os.path.join(a.out, f"multi_{a.set}.json"), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("orch")
    o.add_argument("--set", required=True)
    o.add_argument("--graphs", required=True)
    o.add_argument("--reps", required=True)
    o.add_argument("--solo-ranks", default="")
    o.add_argument("--kcap", type=int, default=1)
    o.add_argument("--timeout", type=float, default=900)
    o.add_argument("--out", required=True)
    w = sub.add_parser("work")
    w.add_argument("--rank", type=int, required=True)
    w.add_argument("--graph", required=True)
    w.add_argument("--reps", type=int, required=True)
    w.add_argument("--sync", required=True)
    w.add_argument("--phases", default=",".join(PHASES))
    w.add_argument("--kcap", type=int, default=1)
    w.add_argument("--k", type=int, default=30)
    w.add_argument("--mmax", type=int, default=135)
    w.add_argument("--tol", type=float, default=1e-6)
    w.add_argument("--check", type=int, default=32)
    w.add_argument("--seed", type=int, default=2024)
    a = ap.parse_args()
    orch(a) if a.cmd == "orch" else worker(a)


if __name__ == "__main__":
    main()
