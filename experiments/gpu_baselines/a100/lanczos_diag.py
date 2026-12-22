#!/usr/bin/env python3
"""lanczos_diag.py — why do Ritz pairs whose estimate |beta s| / theta is 1e-10 verify only at 1e-6..1e-5?

Runs the wafer's Lanczos (gpu_lanczos.lanczos, reorth 6) in float64 on Mikado's GPU operator for a fixed number of
steps, then measures, from the stored basis and fresh float64 operator applications:
  * the recurrence error per step: K q_j - [Q T]_j - beta_j q_{j+1} with the mean removed (should be ~eps ||K||),
    and its part along the basis, Q^T K q_j - T e_j (what the dropped second-pass coefficients carry);
  * the symmetry defect of the computed operator: a^T K b - b^T K a for random mean-zero a, b;
  * true residuals of the Ritz pairs at the checks, with the GPU float64 operator and (for 6 components) with
    pygrgl's float64 CPU traversal of the .grg (an independent operator).
"""
import argparse
import json
import os
import time
from contextlib import ExitStack

import numpy as np

import gpu_lanczos as gl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grg_spmv")
    ap.add_argument("grg")
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import cupy as cp
    import pygrgl
    rec = {}
    with ExitStack() as stack:
        op = gl.MikadoOp(a.grg_spmv, np.float64, stack)
        D, _ = gl.std_weights(op)
        op.set_weights(D)
        n, k = op.n, a.k
        start = np.random.default_rng(a.seed).standard_normal(n).astype(np.float32)
        res = gl.lanczos(cp, op, n, k, a.steps, 0.0, 32, np.float64, start, fixed_steps=a.steps)
        Q = res["Q"]                       # steps + 1 rows
        al, be = res["alpha"], res["beta"]
        J = res["steps"]
        # recurrence error and its projection on the basis
        rec_err, proj_err, h_off = [], [], []
        for j in range(J):
            y = op(Q[j])
            y = y - y.mean()
            r = y - al[j] * Q[j] - be[j] * Q[j + 1]
            if j > 0:
                r = r - be[j - 1] * Q[j - 1]
            rec_err.append(float(cp.linalg.norm(r)))
            c = cp.asnumpy(Q[:J + 1] @ r)
            proj_err.append(float(np.abs(c).max()))
            h_off.append(float(np.abs(c[:max(j - 1, 0)]).max()) if j > 1 else 0.0)
        rec["recurrence_err_abs"] = rec_err
        # where the along-basis error sits, basis norms and orthogonality, alpha/beta
        G = cp.asnumpy(Q[:J + 1] @ Q[:J + 1].T)
        rec["q_norm_minus_1"] = (np.sqrt(np.diag(G)) - 1).tolist()
        rec["orth_max_by_size"] = [float(np.abs(G[:s, :s] - np.eye(s)).max()) for s in range(1, J + 2)]
        rec["alpha"], rec["beta"] = al.tolist(), be.tolist()
        arg = []
        for j in range(J):
            y = op(Q[j]); y = y - y.mean()
            r = y - al[j] * Q[j] - be[j] * Q[j + 1] - (be[j - 1] * Q[j - 1] if j > 0 else 0)
            c = cp.asnumpy(Q[:J + 1] @ r)
            arg.append(int(np.argmax(np.abs(c))) - j)
        rec["along_basis_argmax_minus_j"] = arg
        print("STEP j alpha beta |q|-1 orth(j+1) rec_err argmax-j")
        for j in range(J):
            if j < 4 or 36 <= j <= 52 or j % 16 == 0:
                print(f"STEP {j} {al[j]:.6e} {be[j]:.6e} {rec['q_norm_minus_1'][j]:.2e} "
                      f"{rec['orth_max_by_size'][j + 1]:.2e} {rec_err[j]:.2e} {arg[j]}")
        rec["recurrence_err_along_basis_max"] = proj_err
        rec["theta1_est"] = None
        # symmetry defect
        rng = np.random.default_rng(11)
        sym = []
        for _ in range(4):
            x1 = cp.asarray(rng.standard_normal(n)); x1 -= x1.mean(); x1 /= cp.linalg.norm(x1)
            x2 = cp.asarray(rng.standard_normal(n)); x2 -= x2.mean(); x2 /= cp.linalg.norm(x2)
            s12 = float(x1 @ op(x2)); s21 = float(x2 @ op(x1))
            sym.append((s12, s21, abs(s12 - s21)))
        rec["symmetry"] = sym
        # Ritz pairs at the checks: GPU float64 residuals; at the last check, also pygrgl CPU for 6 components
        grg = pygrgl.load_immutable_grg(a.grg)
        Dh = cp.asnumpy(D)

        def cpu_op(v):
            u = pygrgl.matmul(grg, v.reshape(1, -1), pygrgl.TraversalDirection.UP)[0]
            return pygrgl.matmul(grg, (Dh * u).reshape(1, -1), pygrgl.TraversalDirection.DOWN)[0]

        opcmp = {}
        for j in [0, 40, 43, 44, 45, 46, 48, 60]:
            if j >= J:
                continue
            qh = cp.asnumpy(Q[j])
            g = cp.asnumpy(op(Q[j])); g = g - g.mean()
            c_ = cpu_op(qh); c_ = c_ - c_.mean()
            opcmp[j] = float(np.linalg.norm(g - c_) / np.linalg.norm(c_))
            print(f"OPCMP j={j} gpu_vs_cpu_rel={opcmp[j]:.3e} |Kq|={np.linalg.norm(c_):.4e}", flush=True)
        rec["op_gpu_vs_cpu_on_q"] = opcmp
        out = {}
        for j in [32, 64, 96, 128]:
            if j > J:
                continue
            sub = dict(alpha=al[:j], beta=be[:j], steps=j, Q=Q)
            th, V, est = gl.ritz(cp, sub, k, np.float64)
            Vh = cp.asnumpy(V)
            gpu_r = gl.verify(op, th, Vh)
            row = dict(est=est.tolist(), gpu_resid=gpu_r, theta=th.tolist())
            if j == 96 or j == J:
                pick = [0, 5, 10, 16, 23, 29]
                cr = []
                t0 = time.perf_counter()
                for i in pick:
                    v = Vh[i] - Vh[i].mean()
                    av = cpu_op(v); av = av - av.mean()
                    cr.append(float(np.linalg.norm(av - th[i] * v) / (abs(th[i]) * np.linalg.norm(v))))
                row["cpu_resid_pick"] = dict(zip(pick, cr))
                row["cpu_s"] = time.perf_counter() - t0
            out[j] = row
            print(f"DIAG j={j} est_max={est.max():.2e} gpu_resid_max={max(gpu_r):.2e} "
                  f"cpu_pick={row.get('cpu_resid_pick')}")
        rec["checks"] = out
        print("RECURRENCE abs err (j=0,10,30,60,95):", [rec_err[i] for i in (0, 10, 30, 60, 95) if i < J])
        print("ALONG-BASIS max (j=0,10,30,60,95):", [proj_err[i] for i in (0, 10, 30, 60, 95) if i < J])
        print("SYMMETRY", sym)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "lanczos_diag_" + os.path.basename(a.grg_spmv) + ".json"), "w") as f:
        json.dump(rec, f, indent=1, default=float)


if __name__ == "__main__":
    main()
