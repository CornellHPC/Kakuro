#!/usr/bin/env python3
"""gpu_power.py -- the wafer's power-iteration PCA (trsv/dld run_pca.py pca_run + the kernel's pca_project /
dld_pca / pca_store, emulated step by step in dld_pca.emulate_step) on one GPU, with Mikado v0.2's operator
(MikadoOp from gpu_lanczos.py: captured cuSPARSE graphs, GPU-native cupy vectors) for the standardized haplotype
operator  K = G D G^T,  D_kk = 1 / [2 p_k (1 - p_k)]  (centered by the step itself, as on the wafer).

Per component j = 0 .. npc-1 (the wafer's settings: npc 30, iters_max 3000, tol 1e-6, m = 8 steps per launch,
seed 2024, as the RESULT_PCA lines of the standardized stored-once CS-3 runs):
  x <- standard_normal(n) as float32 from one numpy Generator(seed) (drawn per component, in order)
  pca_project:  y = x;  then the step below (demean, deflate against v_0 .. v_{j-1}, normalize)
  launches of mm = min(m, iters - steps) steps; each step:
      y = K x
      s = sum y,  mean = s / n,  g_i = y . v_i (i < j),  nrm2 = y.y - s mean - sum g_i^2   (norm by subtraction)
      x <- (y - mean - sum_i g_i v_i) / sqrt(nrm2)        (0 if nrm2 <= 0)
      rq = (x_old . y) / (x_old . x_old)                  (Rayleigh quotient of the vector before the update)
  after each launch the host reads the launch's rq history (one transfer) and marks the component converged at the
  first k with |rq_k - rq_{k-1}| <= tol |rq_k| (sticky); the loop ends at the launch boundary, so every component's
  step count is a multiple of m (unless the cap 3000 cuts it); lambda_j = the last rq
  pca_store: v_j <- x; the vector is copied to the host (float64)
Timed: from the first start vector's generation to the last vector in host memory (start-vector draws, uploads, every
launch, the per-launch history reads and the vector downloads included), as the wafer's pca_s. Not timed: loading
the operator, the weights, the float64 reference and the checks.

Checks (float64, outside the timer, last timed repetition): per component the relative residual
||P K P v - lambda v|| / (|lambda| ||v||) with the float64 operator, lambda error and |cosine| against a float64
reference (the wafer's Lanczos in float64 to 1e-10, as gpu_lanczos.py --ref-tol), max |v_i . v_j|.
Differences from the wafer, by construction: cupy reductions (tree order, not the wafer's row / column chains); the
deflation subtracts sum_i g_i v_i as one matrix-vector product (the wafer subtracts one component at a time).
"""
import argparse
import json
import os
import socket
import sys
import time
from contextlib import ExitStack

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_lanczos import MikadoOp, std_weights, lanczos, ritz, verify, Nvml, energy_snapshot, energy_delta  # noqa: E402


def power_pca(cp, opf, n, npc, iters, tol, m, seed, dt):
    """Returns (V_host float64 (npc, n), rows [(j, steps, lam, seconds, converged)], seconds total)."""
    PCS = cp.zeros((npc, n), dtype=dt)
    ndt = dt(n)
    zero = dt(0)

    def step(x, y, nf):
        s = y.sum(dtype=dt)
        mean = s / ndt
        yy = y @ y
        xy = x @ y
        xx = x @ x
        v = y - mean
        nrm2 = yy - s * mean
        if nf:
            g = PCS[:nf] @ y
            nrm2 = nrm2 - g @ g
            v = v - g @ PCS[:nf]
        nrm = cp.sqrt(cp.maximum(nrm2, zero))
        inv = cp.where(nrm > 0, dt(1) / cp.where(nrm > 0, nrm, dt(1)), zero)
        rq = cp.where(xx > 0, xy / cp.where(xx > 0, xx, dt(1)), zero)
        return v * inv, rq

    rng = np.random.default_rng(seed)
    rows, found = [], []
    cp.cuda.Device(0).synchronize()
    t_all = time.perf_counter()
    for j in range(npc):
        tj = time.perf_counter()
        x = cp.asarray(rng.standard_normal(n).astype(np.float32), dtype=dt)
        x, _ = step(x, x, j)                                   # pca_project
        rq, steps, conv = [], 0, False
        while steps < iters and not conv:
            mm = min(m, iters - steps)
            hist = cp.empty(mm, dtype=dt)
            for k_ in range(mm):
                y = opf(x)
                x, r = step(x, y, j)
                hist[k_] = r
            h = cp.asnumpy(hist)                               # the launch's history read
            for k_ in range(mm):
                rq.append(float(h[k_]))
                if len(rq) > 1 and abs(rq[-1] - rq[-2]) <= tol * abs(rq[-1]):
                    conv = True
            steps += mm
        PCS[j] = x                                             # pca_store
        v = cp.asnumpy(x).astype(np.float64)
        tj = time.perf_counter() - tj
        found.append(v)
        rows.append((j, steps, rq[-1], tj, conv))
    t_all = time.perf_counter() - t_all
    return np.stack(found), rows, t_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grg_spmv")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    ap.add_argument("--npc", type=int, default=30)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--kcap", type=int, default=1)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--warmup-products", type=int, default=5)
    ap.add_argument("--ref-tol", type=float, default=1e-10)
    ap.add_argument("--energy", action="store_true", help="pm_counters + NVML around each timed PCA")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import cupy as cp
    os.makedirs(a.out, exist_ok=True)
    nv = Nvml()
    dt = np.float32 if a.dtype == "float32" else np.float64
    rec = dict(tag=a.tag, host=socket.gethostname(), job=os.environ.get("SLURM_JOB_ID"), args=vars(a),
               cupy=cp.__version__, cuda_home=os.environ.get("CUDA_HOME"),
               gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode())
    with ExitStack() as stack:
        op64 = MikadoOp(a.grg_spmv, np.float64, stack, kcap=a.kcap)
        D, winfo = std_weights(op64)
        op64.set_weights(D)
        rec.update(n=op64.n, m=op64.m, load64_s=op64.load_s, weights=winfo)
        if dt is np.float32:
            opr = MikadoOp(a.grg_spmv, np.float32, stack, kcap=a.kcap)
            opr.set_weights(D.astype(cp.float32))
            rec["load32_s"] = opr.load_s
        else:
            opr = op64
        n = op64.n

        # float64 reference: the wafer's Lanczos (reorth 6) in float64 to 1e-10, cap 190 (as gpu_lanczos --ref-tol)
        t0 = time.perf_counter()
        start = np.random.default_rng(a.seed).standard_normal(n).astype(np.float32)
        rr = lanczos(cp, op64, n, a.npc, 190, a.ref_tol, 8, np.float64, start,
                     sync=lambda: cp.cuda.Device(0).synchronize())
        th_ref, V_ref, est_ref = ritz(cp, rr, a.npc, np.float64)
        rec["reference"] = dict(steps=rr["steps"], est_max=float(est_ref.max()), theta=th_ref.tolist(),
                                seconds=time.perf_counter() - t0)
        del rr
        print(f"REF steps={rec['reference']['steps']} est_max={est_ref.max():.2e}", flush=True)

        x0 = cp.asarray(start, dtype=dt)
        for _ in range(a.warmup_products):
            opr(x0)
        cp.cuda.Device(0).synchronize()

        runs = []
        for r in range(a.reps):
            e0 = energy_snapshot(nv) if a.energy else None
            V, rows, secs = power_pca(cp, opr, n, a.npc, a.iters, a.tol, a.m, a.seed, dt)
            e1 = energy_snapshot(nv) if a.energy else None
            steps = sum(x[1] for x in rows)
            row = dict(rep=r, pca_s=secs, steps=steps, ms_per_step=secs * 1e3 / steps,
                       comp_steps=[x[1] for x in rows], comp_converged=[bool(x[4]) for x in rows],
                       comp_s=[x[3] for x in rows], lam=[x[2] for x in rows])
            if a.energy:
                row["energy"] = energy_delta(e0, e1, 1, "one power-iteration PCA")
            print("RUN", json.dumps({k: v for k, v in row.items() if k in ("rep", "pca_s", "steps", "ms_per_step")}),
                  "not_converged", sum(1 for c in row["comp_converged"] if not c), flush=True)
            runs.append(row)
        # checks of the last repetition
        lam = np.array(rows and [x[2] for x in rows])
        res = verify(op64, lam, V)
        Vr = cp.asnumpy(V_ref)
        nv_ = np.linalg.norm(V, axis=1)
        nr_ = np.linalg.norm(Vr, axis=1)
        cos = np.abs(np.einsum("ij,ij->i", V, Vr)) / (nv_ * nr_)
        lrel = np.abs(lam - th_ref) / np.abs(th_ref)
        G = V @ V.T
        orth = float(np.abs(G - np.diag(np.diag(G))).max())
        chk = dict(resid=res, max_resid=max(res), lam_rel=lrel.tolist(), max_lam_rel=float(lrel.max()),
                   cos=cos.tolist(), min_cos=float(cos.min()), n_cos_0999=int((cos > 0.999).sum()),
                   n_resid_1e2=int(sum(x < 1e-2 for x in res)), orth_max=orth,
                   norms=[float(nv_.min()), float(nv_.max())])
        runs[-1]["check"] = chk
        print("CHECK", json.dumps({k: v for k, v in chk.items() if not isinstance(v, list) or k == "norms"}),
              flush=True)
        rec["runs"] = runs
    with open(os.path.join(a.out, f"{a.tag}.json"), "w") as f:
        json.dump(rec, f, indent=1, default=float)
    print("WROTE", os.path.join(a.out, f"{a.tag}.json"))


if __name__ == "__main__":
    main()
