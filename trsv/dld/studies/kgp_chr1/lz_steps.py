#!/usr/bin/env python3
"""lz_steps.py <M prefix> <outputs.npy> <weights.npy> <ref.npz> <mmax>: float64 Lanczos (full re-orthogonalization,
twice) on the stored-once operator P K P of dld_pca.MirrorOp; prints, at several basis sizes m, the Ritz residual
estimates |beta_m s_mi| / theta_i of the top 30 and the Ritz values against the eigsh reference. Says how large a
basis the wafer's Lanczos needs on this matrix."""
import sys, time
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "..")
from dld_matrix import build_system, fused_scale_values
from dld_pca import MirrorOp

M, outs, wts, refp, mmax = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
mcfg = dict(preset=None, K=None, levels=None, leaves=None, b1=28.0, file=M + "_A.npz", cutoffs=M + "_cutoffs.npy",
            seed=0, val_seed=None, general=None, contract=False, outputs=outs, val_lo=0.5, val_hi=1.5, diag_lo=1.0,
            diag_hi=2.0, down=False, fused=False, fused_scale=wts)
t0 = time.perf_counter()
s = build_system(mcfg)
xr = np.flatnonzero(np.diff(s["N"].indptr) == 0)
yr = s.get("y_rows")
mut = np.arange(s["K"]) if yr is None else np.flatnonzero(np.asarray(yr, dtype=bool))
op = MirrorOp(s["N"], s["height"], xr, mut, fused_scale_values(s["K"], wts))
ref = np.load(refp)
lam_ref = ref["lam"][:30]
n = op.n
print(f"setup {time.perf_counter() - t0:.1f} s; n = {n} samples", flush=True)
rng = np.random.default_rng(2024)
q = rng.standard_normal(n); q -= q.mean(); q /= np.linalg.norm(q)
Q = np.zeros((mmax + 1, n)); Q[0] = q
al, be = [], []
checks = sorted({m for m in (60, 96, 128, 135, 160, 200, 250, 300, 400, 500, 600, 700, 800, 900, 1000) if m <= mmax})
t1 = time.perf_counter()
for j in range(mmax):
    y = op.centered(Q[j])
    a = float(Q[j] @ y)
    for _ in range(2):                                   # CGS2 against the whole basis
        y -= Q[: j + 1].T @ (Q[: j + 1] @ y)
    b = float(np.linalg.norm(y))
    al.append(a); be.append(b)
    Q[j + 1] = y / b
    m = j + 1
    if m in checks:
        T = np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1)
        th, S = np.linalg.eigh(T)
        th, S = th[::-1], S[:, ::-1]
        k = min(30, m)
        est = np.abs(be[-1] * S[-1, :k]) / np.abs(th[:k])
        lrel = np.abs(th[:k] - lam_ref[:k]) / lam_ref[:k]
        nconv = int((est < 1e-6).sum())
        print(f"m={m:5d}: est max {est.max():.2e} (PC {int(est.argmax()) + 1}), {nconv}/30 below 1e-6, "
              f"{int((est < 1e-5).sum())}/30 below 1e-5; lambda rel max {lrel.max():.2e}  "
              f"[{time.perf_counter() - t1:.0f} s, {op.calls} applications]", flush=True)
