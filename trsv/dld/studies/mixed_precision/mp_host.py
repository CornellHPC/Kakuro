#!/usr/bin/env python3
"""mp_host.py <M prefix> <outputs.npy> <weights.npy | none> <ref.npz> <steps> [modes] [seed]

Host side of the mixed-precision study (paper, eval-numerics): the wafer's Lanczos on the stored-once operator
P K P (dld_pca.MirrorOp, float64 operator), emulated with the vectors and the dot products in float32 or float64
and with one or two projections per step, WITHOUT a stop, for <steps> steps (cut to the centered basis limit):

  f64:2    float64, two full projections per step (the double-precision Lanczos the wafer is compared with)
  f32:2k   float32, the kernel's step: first projection on q_{j-1}, q_j, second on every q_i, the norm by Pythagoras
           on the twice-projected vector (dld_pca.lanczos_host reorth = 6)
  f32:1    float32, one projection on every q_i, the norm by Pythagoras (the kernel's power step used as a Lanczos
           step; the wafer runs it as --orth 1p)
  f32:1n   float32, one projection on every q_i, the norm computed from the projected vector (classical Gram-Schmidt
           once; separates the single projection from the cancellation in the Pythagoras norm)
  f64:1    float64, one projection, Pythagoras norm (separates the scheme from the precision)
A reference of "-" skips the comparisons with the float64 eigenpairs (steps to converge by the estimates only).

Per mode (lines MPH_*, the wafer probe run_pca.py --orth prints the same quantities as ORTH_*):
  loss of orthogonality per step: max |q_{k+1} . q_i - delta| of the new vector, max |Q_k^T Q_k - I| and
  ||Q_k^T Q_k - I||_2 of the first k + 1 vectors (float64 Gram matrix of the stored basis);
  every 8 steps: how many of the top 30 Ritz pairs have estimate |beta_k s_ki| / theta_i <= 1e-6 / 1e-5 and
  eigenvalue within 1e-6 / 1e-5 of the reference; the first step with all 30 estimates <= 1e-6 (steps to converge);
  at the end: eigenvalues, cosines against the reference vectors and float64 residuals of the 30 Ritz vectors.
The start vector is default_rng(seed).standard_normal(n) as float32 in this operator's sample order (the wafer's
--orth-seed gives the same numbers in the build's sample order: the same distribution, not the same vector).
Run from trsv/dld."""
import sys
import time

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "..")
from dld_matrix import build_system, fused_scale_values     # noqa: E402
from dld_pca import MirrorOp, centered_basis_limit          # noqa: E402

M, outs, wts, refp, m_req = sys.argv[1:6]
modes = (sys.argv[6] if len(sys.argv) > 6 else "f64:2,f32:2k,f32:1").split(",")
seed = int(sys.argv[7]) if len(sys.argv) > 7 else 77
wts = None if wts.lower() == "none" else wts
K_PC = 30
mcfg = dict(preset=None, K=None, levels=None, leaves=None, b1=28.0, file=M + "_A.npz", cutoffs=M + "_cutoffs.npy",
            seed=0, val_seed=None, general=None, contract=False, outputs=outs, val_lo=0.5, val_hi=1.5, diag_lo=1.0,
            diag_hi=2.0, down=False, fused=False, fused_scale=wts)
t0 = time.perf_counter()
s = build_system(mcfg)
xr = np.flatnonzero(np.diff(s["N"].indptr) == 0)
yr = s.get("y_rows")
mut = np.arange(s["K"]) if yr is None else np.flatnonzero(np.asarray(yr, dtype=bool))
op = MirrorOp(s["N"], s["height"], xr, mut, fused_scale_values(s["K"], wts))
n = op.n
HAVE_REF = refp != "-"
if HAVE_REF:
    ref = np.load(refp)
    lam_ref = np.asarray(ref["lam"][:K_PC], dtype=np.float64)
    rr = np.asarray(ref["x_rows"], dtype=np.int64)
    Vref = np.asarray(ref["vec"])[:, :K_PC]
    if not np.array_equal(rr, xr):
        assert len(rr) == len(xr) and np.array_equal(np.sort(rr), np.sort(xr)), "reference: other samples"
        at = np.full(int(max(rr.max(), xr.max())) + 1, -1, dtype=np.int64)
        at[rr] = np.arange(len(rr))
        Vref = Vref[at[xr]]
else:
    lam_ref = np.full(K_PC, np.nan)
    Vref = np.full((n, K_PC), np.nan, dtype=np.float32)
m = centered_basis_limit(n, K_PC, int(m_req))
print(f"MPH_SETUP,matrix={M},weights={wts},reference={refp},n={n},K={s['K']},steps={m},seed={seed},"
      f"setup_s={time.perf_counter() - t0:.1f},lam_ref={lam_ref[0]:.6e}..{lam_ref[-1]:.6e}", flush=True)


def fmt(a):
    return ";".join(f"{float(v):.3e}" for v in a)


def tri(al, be):
    T = np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1)
    th, S = np.linalg.eigh(T)
    o = np.argsort(th)[::-1]
    return th[o], S[:, o]


def run(mode):
    prec, scheme = mode.split(":")
    dt = np.float32 if prec == "f32" else np.float64
    assert scheme in ("1", "1n", "2", "2k"), mode
    t1 = time.perf_counter()
    x = np.random.default_rng(seed).standard_normal(n).astype(np.float32).astype(dt)
    x = x - dt(x.mean())
    x = (x / dt(np.linalg.norm(x))).astype(dt)
    Q = np.zeros((m + 1, n), dtype=dt)
    Q[0] = x
    al, be = [], []
    conv_step, conv_step5 = None, None
    for j in range(m):
        y = op(Q[j].astype(np.float64)).astype(dt)
        lo = max(0, j - 1) if scheme == "2k" else 0
        h = np.zeros(j + 1, dt)
        h[lo:] = (Q[lo:j + 1] @ y).astype(dt)
        sy = dt(y.sum(dtype=dt))
        mean = dt(sy / dt(n))
        w = (y - mean - h[lo:] @ Q[lo:j + 1]).astype(dt)
        nrm2 = dt(y @ y) - sy * mean - dt(h @ h)                    # one projection: the norm by Pythagoras
        if scheme == "1n":
            nrm2 = dt(w @ w)                                        # ... or from the projected vector itself
        if scheme in ("2", "2k"):
            h2 = (Q[:j + 1] @ w).astype(dt)
            sw = dt(w.sum(dtype=dt))
            mw = dt(sw / dt(n))
            nrm2 = dt(w @ w) - sw * mw - dt(h2 @ h2)
            w = (w - mw - h2 @ Q[:j + 1]).astype(dt)
            h = h + h2
        b = float(np.sqrt(max(float(nrm2), 0.0)))
        al.append(float(h[j]))
        be.append(b)
        Q[j + 1] = (w / dt(b)).astype(dt) if b > 0 and np.isfinite(b) else 0
        k_ = j + 1
        if k_ >= K_PC:
            th, S = tri(al, be)
            est = np.abs(be[-1] * S[-1, :K_PC]) / np.abs(th[:K_PC])
            if conv_step is None and est.max() <= 1e-6:
                conv_step = k_
            if conv_step5 is None and est.max() <= 1e-5:
                conv_step5 = k_
            if k_ % 8 == 0 or k_ == m or k_ == K_PC:
                rel = np.abs(th[:K_PC] - lam_ref) / np.abs(lam_ref)
                print(f"MPH_STEPS,mode={mode},steps={k_},est_le_1e-6={int((est <= 1e-6).sum())},"
                      f"est_le_1e-5={int((est <= 1e-5).sum())},est_max={est.max():.2e},"
                      f"lam_rel_le_1e-6={int((rel <= 1e-6).sum())},lam_rel_le_1e-5={int((rel <= 1e-5).sum())},"
                      f"lam_rel_max={rel.max():.2e}", flush=True)
    t_run = time.perf_counter() - t1
    G = np.zeros((m + 1, m + 1))
    for a_ in range(0, n, 65536):
        qb = Q[:, a_:a_ + 65536].astype(np.float64)
        G += qb @ qb.T
    E = G - np.eye(m + 1)
    new = np.array([float(np.abs(E[k_, :k_ + 1]).max()) for k_ in range(m + 1)])
    cum = np.maximum.accumulate(new)
    spec = np.array([float(np.abs(np.linalg.eigvalsh(E[:k_ + 1, :k_ + 1])).max()) for k_ in range(m + 1)])
    conv32 = None if conv_step is None else min(m, -(-conv_step // 32) * 32)
    print(f"MPH_RUN,mode={mode},steps={m},vectors={m + 1},steps_to_1e-6={conv_step},steps_to_1e-5={conv_step5},"
          f"steps_to_1e-6_in_launches_of_32={conv32},max_abs_final={cum[-1]:.3e},spectral_final={spec[-1]:.3e},"
          f"beta_min={min(be):.3e},beta_last={be[-1]:.3e},run_s={t_run:.1f}")
    print(f"MPH_NEW,mode={mode},max_abs_new_vector={fmt(new)}")
    print(f"MPH_CUM,mode={mode},max_abs={fmt(cum)}")
    print(f"MPH_SPEC,mode={mode},spectral={fmt(spec)}")
    print(f"MPH_ALPHA,mode={mode},alpha={';'.join(f'{v:.9e}' for v in al)}")
    print(f"MPH_BETA,mode={mode},beta={';'.join(f'{v:.9e}' for v in be)}")
    th, S = tri(al, be)
    V = (S[:, :K_PC].T @ Q[:m].astype(np.float64)).T             # Ritz vectors, float64 combination
    wl, wr, cmin, ngood = 0.0, 0.0, 1.0, 0
    for i in range(K_PC):
        v = V[:, i]
        nv = float(np.linalg.norm(v))
        lam = float(th[i])
        res = float(np.linalg.norm(op.centered(v) - lam * v) / (abs(lam) * nv)) if nv > 0 else float("inf")
        cos = abs(float(v @ Vref[:, i])) / (nv * float(np.linalg.norm(Vref[:, i]))) if nv > 0 else 0.0
        rel = abs(lam - lam_ref[i]) / abs(lam_ref[i])
        wl, wr, cmin, ngood = max(wl, rel), max(wr, res), min(cmin, cos), ngood + int(cos > 0.999)
        print(f"MPH_PC,mode={mode},j={i + 1},lam={lam:.9e},lam_ref={lam_ref[i]:.9e},lam_rel_err={rel:.3e},"
              f"vec_cos={cos:.6f},resid={res:.2e}")
    print(f"MPH_RESULT,mode={mode},steps={m},max_lam_rel={wl:.2e},max_resid={wr:.2e},min_cos={cmin:.6f},"
          f"cos_gt_0.999={ngood}/{K_PC},total_s={time.perf_counter() - t1:.1f}", flush=True)


for mode_ in modes:
    run(mode_)
print("MPH_DONE")
