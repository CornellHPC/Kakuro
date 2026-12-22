#!/usr/bin/env python3
"""gpu_lanczos.py — the wafer's Lanczos (trsv/dld/dld_pca.py lanczos_host, reorth=6 = the kernel's pca_lo) for the top
k components of the standardized haplotype operator  P G D G^T P  (P = I - 11^T/n, D_kk = 1/[2 p_k (1 - p_k)] for
0 < p_k < 1, else 0), with the operator applied by Mikado v0.2's cuSPARSE backend (grg-spmv 98e9cc2: CUDA graph
capture + GPU-native cupy I/O, the evaluate.py defaults).

Measurements (results in experiments/gpu_baselines/RESULTS.md):
  PCA     GPU time for 30 PCs on the same graph with the wafer's stopping rule: Ritz residual estimates
      |beta_j s_{j,i}| / theta_i <= tol for the top k, checked every `check` steps (the wafer: launches of 32 steps),
      then every returned pair verified in float64 at relative residual ||PKPv - theta v|| / (|theta| ||v||) <= 1e-6.
  energy  /sys/cray/pm_counters (node, accel0..3) + NVML total energy, around repeated timed runs.
  orthogonality  --fixed-steps N runs N steps without stopping or restart; per step max |Q_j^T Q_j - I|
      (float64 Gram of the stored float32/64 basis), Ritz values of T_j against a float64 reference, and true
      residuals at the check steps.

One implementation for both array modules (xp = cupy: the GPU run; xp = numpy: the host float32 emulation, the
same semantics as dld_pca.lanczos_host f32ops — operator in float64 rounded to float32, vectors and dots in float32).
"""
import argparse
import json
import os
import socket
import sys
import time
from contextlib import ExitStack

import numpy as np


# ------------------------------------------------------------------------------------------------ energy counters
PM = "/sys/cray/pm_counters"


def pm_read():
    """Cray PM counters (J) and their freshness counter; {} when absent."""
    out = {}
    if not os.path.isdir(PM):
        return out
    for name in ("energy", "accel0_energy", "accel1_energy", "accel2_energy", "accel3_energy", "cpu_energy",
                 "memory_energy", "freshness"):
        try:
            with open(os.path.join(PM, name)) as f:
                out[name] = int(f.read().split()[0])
        except OSError:
            pass
    return out


def pm_wait_fresh(timeout=1.0):
    """Wait until the PM counters update once (they refresh at ~10 Hz) and return that reading."""
    r0 = pm_read()
    if "freshness" not in r0:
        return r0
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = pm_read()
        if r.get("freshness") != r0.get("freshness"):
            return r
        time.sleep(0.002)
    return pm_read()


class Nvml:
    def __init__(self):
        self.ok = False
        try:
            import pynvml
            pynvml.nvmlInit()
            self.p = pynvml
            self.h = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
            self.ok = True
        except Exception as e:  # noqa: BLE001
            print(f"NVML unavailable: {e}")

    def energy_mj(self):
        if not self.ok:
            return []
        out = []
        for h in self.h:
            try:
                out.append(int(self.p.nvmlDeviceGetTotalEnergyConsumption(h)))
            except Exception:  # noqa: BLE001
                out.append(-1)
        return out


def energy_snapshot(nv):
    return dict(t=time.perf_counter(), pm=pm_wait_fresh(), nvml_mj=nv.energy_mj())


def energy_delta(a, b, n_units, label):
    dt = b["t"] - a["t"]
    d = dict(label=label, seconds=dt, units=n_units)
    for k, v in b["pm"].items():
        if k in a["pm"] and k != "freshness":
            d[f"pm_{k}_J"] = v - a["pm"][k]
    if a["nvml_mj"] and b["nvml_mj"]:
        d["nvml_J"] = [(y - x) / 1000.0 for x, y in zip(a["nvml_mj"], b["nvml_mj"])]
    return d


# ------------------------------------------------------------------------------------------------ operator
class MikadoOp:
    """K x = G (D (G^T x)) on haplotypes with Mikado's captured cuSPARSE graphs (native cupy I/O)."""

    def __init__(self, path, dtype, stack, device=0, kcap=1, capture=True):
        import cupy as cp
        from pygrgl_spmv import make_backend_cusparse, load_grg_spmv_multi
        from pygrgl_spmv.adaptor import RunConfigs, CaptureSpec
        from pygrgl_spmv.grg import RuntimeRequirements
        self.cp = cp
        self.dtype = np.dtype(dtype)
        # capture=False: Mikado's eager cuSPARSE path (no CUDA graph; it takes and returns numpy arrays, so _mm copies
        # through the host) -- to tell a cuSPARSE fault from a graph-capture / stream-ordering fault
        self.capture = bool(capture)
        backend = make_backend_cusparse(device=device, capture=self.capture, native=self.capture)
        # kcap = 2: Mikado's --force-spmm (k = 1 products run as k = 2 with a zero second column)
        self.kcap = int(kcap)
        req = RunConfigs(
            req=RuntimeRequirements(max_k_up=self.kcap, max_k_down=self.kcap, need_down_miss_input=False,
                                    need_up_miss_output=False, need_init_vector=False, need_init_matrix=False,
                                    need_init_xtx=False),
            capture_ops=(CaptureSpec("up", self.kcap, by_individual=False),
                         CaptureSpec("down", self.kcap, by_individual=False)))
        t0 = time.perf_counter()
        self.op = load_grg_spmv_multi([str(path)], backend, req, stack, dtype=self.dtype)[0]
        self.load_s = time.perf_counter() - t0
        self.n = int(self.op.num_samples)
        self.m = int(self.op.num_mutations)
        self.D = None

    def _mm(self, v, direction):
        if not self.capture:
            x = self.cp.asnumpy(v).astype(self.dtype, copy=False).reshape(1, -1)
            if self.kcap > 1:
                x = np.vstack([x, np.zeros((self.kcap - 1, x.shape[1]), dtype=self.dtype)])
            return self.cp.asarray(self.op.matmul(x, direction)[0])
        if self.kcap == 1:
            return self.op.matmul(v.reshape(1, -1), direction)[0]
        x2 = self.cp.zeros((self.kcap, v.size), dtype=self.dtype)
        x2[0] = v
        return self.op.matmul(x2, direction)[0]

    def up(self, x):        # (n,) -> (m,)  = G^T x
        return self._mm(x, "up")

    def down(self, w):      # (m,) -> (n,)  = G w
        return self._mm(w, "down")

    def set_weights(self, D):
        self.D = self.cp.asarray(D, dtype=self.dtype)

    def __call__(self, x):
        return self.down(self.D * self.up(x))


def std_weights(op64):
    """p_k = carriers / n from one float64 UP of ones (integers, exact); D = 1/(2p(1-p)) where 0 < p < 1."""
    cp = op64.cp
    car = op64.up(cp.ones(op64.n, dtype=cp.float64))
    p = car / op64.n
    D = cp.zeros_like(p)
    m = (p > 0) & (p < 1)
    D[m] = 1.0 / (2.0 * p[m] * (1.0 - p[m]))
    info = dict(mutations=int(op64.m), polymorphic=int(m.sum().get()), carriers_max=float(car.max().get()),
                carriers_min=float(car.min().get()))
    return D, info


# ------------------------------------------------------------------------------------------------ Lanczos
def lanczos(xp, opf, n, k, mmax, tol, check, dt, start, fixed_steps=None, sync=None, keep_hist=False):
    """dld_pca.lanczos_host reorth=6 (the kernel's pca_lo): first projection on q_{j-1}, q_j only, second (CGS2) on
    every q_i, mean removed in both passes, beta by Pythagoras of the second pass. Stops when est <= tol at a check
    (every `check` steps once j >= k) unless fixed_steps is given (then exactly that many steps, no restart).
    Returns dict with Q (xp, steps+1 rows), alpha, beta (host float64), steps, checks [(j, est_max)]."""
    nmax = fixed_steps if fixed_steps else mmax
    x = xp.asarray(start, dtype=dt)
    x = x - x.mean(dtype=dt)
    x = x / xp.sqrt(x @ x)
    Q = xp.zeros((nmax + 1, n), dtype=dt)
    Q[0] = x
    al = xp.zeros(nmax, dtype=dt)
    be = xp.zeros(nmax, dtype=dt)
    ndt = dt(n) if dt is not None else n
    checks = []
    j = 0
    est = None
    while j < nmax:
        y = opf(Q[j])
        lo = max(0, j - 1)
        h = xp.zeros(j + 1, dtype=dt)
        h[lo:] = Q[lo:j + 1] @ y
        mean = y.sum(dtype=dt) / ndt
        w = y - mean - h[lo:] @ Q[lo:j + 1]
        h2 = Q[:j + 1] @ w
        sw = w.sum(dtype=dt)
        mw = sw / ndt
        nrm2 = (w @ w) - sw * mw - (h2 @ h2)
        w = w - mw - h2 @ Q[:j + 1]
        h = h + h2
        b = xp.sqrt(xp.maximum(nrm2, 0))
        al[j] = h[j]
        be[j] = b
        Q[j + 1] = w / b
        j += 1
        if j >= k and (j % check == 0 or j == nmax):
            a_h = np.asarray(al[:j].get() if hasattr(al, "get") else al[:j], dtype=np.float64)
            b_h = np.asarray(be[:j].get() if hasattr(be, "get") else be[:j], dtype=np.float64)
            T = np.diag(a_h) + np.diag(b_h[:-1], 1) + np.diag(b_h[:-1], -1)
            th, S = np.linalg.eigh(T)
            o = np.argsort(th)[::-1][:k]
            est = np.abs(b_h[-1] * S[-1, o]) / np.abs(th[o])
            checks.append((j, float(est.max())))
            if fixed_steps is None and est.max() <= tol:
                break
    if sync:
        sync()
    a_h = np.asarray(al[:j].get() if hasattr(al, "get") else al[:j], dtype=np.float64)
    b_h = np.asarray(be[:j].get() if hasattr(be, "get") else be[:j], dtype=np.float64)
    return dict(Q=Q[:j + 1], alpha=a_h, beta=b_h, steps=j, checks=checks)


def ritz(xp, res, k, dt):
    """Top-k Ritz pairs of T_j (host float64 eigh, as the wafer's host does) and Ritz vectors S^T Q (xp, dt)."""
    j = res["steps"]
    a, b = res["alpha"], res["beta"]
    T = np.diag(a) + np.diag(b[:-1], 1) + np.diag(b[:-1], -1)
    th, S = np.linalg.eigh(T)
    o = np.argsort(th)[::-1][:k]
    est = np.abs(b[-1] * S[-1, o]) / np.abs(th[o])
    Sk = xp.asarray(S[:, o].T, dtype=dt)
    V = Sk @ res["Q"][:j]
    return th[o], V, est


def verify(op64, theta, V_host):
    """Relative residual ||P K P v - theta v|| / (|theta| ||v||) in float64 per component (the wafer's check)."""
    cp = op64.cp
    out = []
    for i in range(V_host.shape[0]):
        v = cp.asarray(V_host[i], dtype=cp.float64)
        v = v - v.mean()
        nv = float(cp.linalg.norm(v))
        av = op64(v)
        av = av - av.mean()
        out.append(float(cp.linalg.norm(av - theta[i] * v)) / (abs(theta[i]) * nv))
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("grg_spmv")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--mmax", type=int, default=135)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--check", type=int, default=32)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--kcap", type=int, default=1, help="2 = Mikado --force-spmm (k=1 products as k=2)")
    ap.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    ap.add_argument("--reps", type=int, default=3, help="timed repetitions (same start)")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--fixed-steps", type=int, default=0, help="orthogonality study: run exactly this many steps, no stop, no restart")
    ap.add_argument("--host-emulation", action="store_true",
                    help="orthogonality study: also run the numpy float32 emulation (operator float64 on the GPU, rounded to float32)")
    ap.add_argument("--ref-tol", type=float, default=0.0,
                    help="if > 0: float64 reference Lanczos to this tol (mmax 190) for Ritz-value errors")
    ap.add_argument("--solve-energy", type=int, default=0, help="energy: N back-to-back UP solves (k=1) under the counters")
    ap.add_argument("--pca-energy", type=int, default=0, help="energy: N back-to-back 30-PC runs (Lanczos + Ritz + readout)")
    ap.add_argument("--out", required=True, help="output directory")
    a = ap.parse_args()

    import cupy as cp
    os.makedirs(a.out, exist_ok=True)
    nv = Nvml()
    rec = dict(tag=a.tag, host=socket.gethostname(), job=os.environ.get("SLURM_JOB_ID"), args=vars(a),
               cupy=cp.__version__, cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
               gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode())
    dt = np.float32 if a.dtype == "float32" else np.float64

    def sync():
        cp.cuda.Device(0).synchronize()

    with ExitStack() as stack:
        op64 = MikadoOp(a.grg_spmv, np.float64, stack, kcap=a.kcap)
        rec.update(n=op64.n, m=op64.m, load64_s=op64.load_s)
        D, winfo = std_weights(op64)
        op64.set_weights(D)
        rec["weights"] = winfo
        if dt is np.float32:
            opr = MikadoOp(a.grg_spmv, np.float32, stack, kcap=a.kcap)
            opr.set_weights(D.astype(cp.float32))
            rec["load32_s"] = opr.load_s
        else:
            opr = op64
        n, k = op64.n, a.k
        start_host = np.random.default_rng(a.seed).standard_normal(n).astype(np.float32)
        rec["start_sha_seed"] = a.seed

        # ---- energy: UP solve, N back-to-back k = 1 UP products
        if a.solve_energy:
            x = cp.asarray(start_host, dtype=dt)
            for _ in range(5):
                opr.up(x)
            sync()
            idle0 = energy_snapshot(nv); time.sleep(3.0); idle1 = energy_snapshot(nv)
            rec["energy_idle_3s"] = energy_delta(idle0, idle1, 1, "idle 3 s")
            e0 = energy_snapshot(nv)
            t0 = time.perf_counter()
            for _ in range(a.solve_energy):
                opr.up(x)
            sync()
            t1 = time.perf_counter()
            e1 = energy_snapshot(nv)
            rec["energy_up_solves"] = energy_delta(e0, e1, a.solve_energy, f"{a.solve_energy} UP solves")
            rec["up_solve_ms_mean_in_energy_loop"] = (t1 - t0) * 1e3 / a.solve_energy
            print("ENERGY_UP", json.dumps(rec["energy_up_solves"]), "ms/solve", rec["up_solve_ms_mean_in_energy_loop"])

        # ---- float64 reference (Ritz values) for the orthogonality study
        ref_theta = None
        if a.ref_tol > 0:
            t0 = time.perf_counter()
            rr = lanczos(cp, op64, n, k, 190, a.ref_tol, 8, np.float64, start_host, sync=sync)
            th_ref, Vref, est_ref = ritz(cp, rr, k, np.float64)
            res_ref = verify(op64, th_ref, Vref.get())
            ref_theta = th_ref
            rec["reference"] = dict(steps=rr["steps"], tol=a.ref_tol, est_max=float(est_ref.max()),
                                    max_resid=max(res_ref), theta=th_ref.tolist(), seconds=time.perf_counter() - t0)
            print(f"REF steps={rr['steps']} est_max={est_ref.max():.2e} max_resid={max(res_ref):.2e}")
            del rr, Vref

        # ---- PCA: timed runs, the wafer's stopping rule; boundary = host start vector -> Ritz vectors in host memory
        runs = []
        for r in range(a.warmup + a.reps):
            timed = r >= a.warmup
            sync()
            t0 = time.perf_counter()
            res = lanczos(cp, opr, n, k, a.mmax, a.tol, a.check, dt, start_host,
                          fixed_steps=a.fixed_steps or None, sync=sync)
            t1 = time.perf_counter()
            theta, V, est = ritz(cp, res, k, dt)
            V_host = cp.asnumpy(V)
            sync()
            t2 = time.perf_counter()
            row = dict(rep=r, timed=timed, steps=res["steps"], checks=res["checks"], est_max=float(est.max()),
                       lanczos_s=t1 - t0, ritz_readout_s=t2 - t1, total_s=t2 - t0,
                       ms_per_step=(t1 - t0) * 1e3 / res["steps"])
            if timed:
                if r == a.warmup + a.reps - 1:
                    res_v = verify(op64, theta, V_host)
                    row["resid"] = res_v
                    row["max_resid"] = max(res_v)
                    row["n_pass_1e6"] = int(sum(x <= 1e-6 for x in res_v))
                    row["theta"] = theta.tolist()
                    if ref_theta is not None:
                        row["max_lam_rel_vs_ref"] = float(np.max(np.abs(theta - ref_theta) / np.abs(ref_theta)))
                    np.savez(os.path.join(a.out, f"{a.tag}_ritz.npz"), theta=theta, V=V_host.astype(np.float32),
                             resid=np.array(res_v))
            print("RUN", json.dumps({kk: vv for kk, vv in row.items() if kk not in ("resid", "theta")}))
            runs.append(row)
            last = res
        rec["runs"] = runs

        # ---- energy: N back-to-back 30-PC runs (the PM counters refresh at ~10 Hz: use loops of seconds)
        if a.pca_energy:
            sync()
            e0 = energy_snapshot(nv)
            t0 = time.perf_counter()
            for _ in range(a.pca_energy):
                res = lanczos(cp, opr, n, k, a.mmax, a.tol, a.check, dt, start_host,
                              fixed_steps=a.fixed_steps or None, sync=sync)
                theta, V, est = ritz(cp, res, k, dt)
                V_host = cp.asnumpy(V)
                sync()
            t1 = time.perf_counter()
            e1 = energy_snapshot(nv)
            rec["energy_pca_runs"] = energy_delta(e0, e1, a.pca_energy, f"{a.pca_energy} 30-PC runs")
            rec["pca_s_mean_in_energy_loop"] = (t1 - t0) / a.pca_energy
            print("ENERGY_PCA", json.dumps(rec["energy_pca_runs"]), "s/run", rec["pca_s_mean_in_energy_loop"])

        # ---- orthogonality: per-step max |Q^T Q - I|, Ritz-value errors, true residuals at the checks (of the last run's basis)
        if a.fixed_steps:
            Q64 = last["Q"].astype(cp.float64)
            G = cp.asnumpy(Q64 @ Q64.T)
            J = last["steps"] + 1
            orth = [float(np.abs(G[:j, :j] - np.eye(j)).max()) for j in range(1, J + 1)]
            per = dict(orth_max_by_basis_size=orth)
            if ref_theta is not None:
                lam_err = []
                for j in range(k, last["steps"] + 1):
                    sub = dict(alpha=last["alpha"][:j], beta=last["beta"][:j], steps=j, Q=last["Q"])
                    a_, b_ = sub["alpha"], sub["beta"]
                    T = np.diag(a_) + np.diag(b_[:-1], 1) + np.diag(b_[:-1], -1)
                    th = np.sort(np.linalg.eigvalsh(T))[::-1][:k]
                    lam_err.append((j, float(np.max(np.abs(th - ref_theta) / np.abs(ref_theta)))))
                per["ritz_value_rel_err_by_step"] = lam_err
            resid_at = {}
            for j in sorted(set([c[0] for c in last["checks"]])):
                sub = dict(alpha=last["alpha"][:j], beta=last["beta"][:j], steps=j, Q=last["Q"])
                th, V, est = ritz(cp, sub, k, dt)
                rv = verify(op64, th, cp.asnumpy(V))
                resid_at[j] = dict(max_resid=max(rv), n_pass_1e6=int(sum(x <= 1e-6 for x in rv)),
                                   est_max=float(est.max()))
            per["true_resid_at_checks"] = resid_at
            rec["q6_gpu"] = per
            print("Q6_GPU", json.dumps({kk: (vv if kk != "orth_max_by_basis_size" else
                                              [vv[i] for i in (0, 31, 63, 95, len(vv) - 1) if i < len(vv)])
                                         for kk, vv in per.items()}))
            del Q64

        # ---- orthogonality: host float32 emulation (dld_pca.lanczos_host f32ops semantics): numpy float32 vectors and dots
        if a.host_emulation and a.fixed_steps:
            def op_host(x32):
                return cp.asnumpy(op64(cp.asarray(x32, dtype=cp.float64))).astype(np.float32)
            t0 = time.perf_counter()
            hres = lanczos(np, op_host, n, k, a.fixed_steps, a.tol, a.check, np.float32, start_host,
                           fixed_steps=a.fixed_steps)
            Qh = hres["Q"].astype(np.float64)
            Gh = Qh @ Qh.T
            Jh = hres["steps"] + 1
            orth_h = [float(np.abs(Gh[:j, :j] - np.eye(j)).max()) for j in range(1, Jh + 1)]
            per_h = dict(orth_max_by_basis_size=orth_h, seconds=time.perf_counter() - t0)
            if ref_theta is not None:
                per_h["ritz_value_rel_err_by_step"] = []
                for j in range(k, hres["steps"] + 1):
                    a_, b_ = hres["alpha"][:j], hres["beta"][:j]
                    T = np.diag(a_) + np.diag(b_[:-1], 1) + np.diag(b_[:-1], -1)
                    th = np.sort(np.linalg.eigvalsh(T))[::-1][:k]
                    per_h["ritz_value_rel_err_by_step"].append(
                        (j, float(np.max(np.abs(th - ref_theta) / np.abs(ref_theta)))))
            resid_h = {}
            for j in sorted(set([c[0] for c in hres["checks"]])):
                sub = dict(alpha=hres["alpha"][:j], beta=hres["beta"][:j], steps=j, Q=hres["Q"])
                th, V, est = ritz(np, sub, k, np.float32)
                rv = verify(op64, th, V)
                resid_h[j] = dict(max_resid=max(rv), n_pass_1e6=int(sum(x <= 1e-6 for x in rv)),
                                  est_max=float(est.max()))
            per_h["true_resid_at_checks"] = resid_h
            rec["q6_host_f32"] = per_h
            print("Q6_HOST", json.dumps({kk: (vv if kk != "orth_max_by_basis_size" else
                                               [vv[i] for i in (0, 31, 63, 95, len(vv) - 1) if i < len(vv)])
                                          for kk, vv in per_h.items()}))

    with open(os.path.join(a.out, f"{a.tag}.json"), "w") as f:
        json.dump(rec, f, indent=1, default=float)
    print(f"WROTE {os.path.join(a.out, a.tag + '.json')}")


if __name__ == "__main__":
    main()
