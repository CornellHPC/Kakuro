#!/usr/bin/env python3
"""glitch_test.py — where does the float64 Lanczos residual floor come from?

Two runs of the same float64 Lanczos (same seed) gave different floors (top component's true residual 1e-15 in one,
6.6e-7 in the other), the basis stayed orthonormal to 3e-15, and the recomputed recurrence showed a fixed coefficient
of 10-40 along an early basis vector at every later step: one step's K q looks wrong. The operator is exact and
deterministic in isolation (repeat_test.py, 900 FP64 calls). Here the Lanczos itself runs with an instrumented
operator, per mode:
  double : every step calls K twice on the same input and compares (in-situ glitch detector); uses the first result
  sync   : full device synchronize before and after every call, input passed as a fresh contiguous copy
  host   : the Lanczos arithmetic in numpy float64 on the host, K on the GPU through host copies
  plain  : gpu_lanczos.lanczos as used for the timed PCA runs (control)
Per mode: steps with a double-call mismatch > 1e-13 (relative), the recurrence check of every step against a fresh
K q (max along-basis coefficient), and the true residuals of the top 30 at 96 and 128 steps.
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
    ap.add_argument("--modes", default="plain,double,sync,host,plain")
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--kcap", type=int, default=1)
    ap.add_argument("--label", default="")
    ap.add_argument("--preload-f32", type=int, default=0,
                    help="first load an FP32 operator and run this many FP32 UP products (as gpu_lanczos's FP32 runs do)")
    ap.add_argument("--no-capture", action="store_true",
                    help="Mikado's eager cuSPARSE path (no CUDA graph; host numpy I/O) instead of capture + native")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import cupy as cp
    out = {}
    with ExitStack() as stack:
        op = gl.MikadoOp(a.grg_spmv, np.float64, stack, kcap=a.kcap, capture=not a.no_capture)
        libs = sorted({ln.split()[-1] for ln in open("/proc/self/maps") if "cusparse" in ln})
        print(f"CUSPARSE_LOADED,label={a.label},{libs}", flush=True)
        D, _ = gl.std_weights(op)
        op.set_weights(D)
        n, k = op.n, a.k
        start = np.random.default_rng(a.seed).standard_normal(n).astype(np.float32)
        if a.preload_f32:
            opr = gl.MikadoOp(a.grg_spmv, np.float32, stack, kcap=a.kcap, capture=not a.no_capture)
            opr.set_weights(D.astype(cp.float32))
            x32 = cp.asarray(start)
            for _ in range(a.preload_f32):
                opr.up(x32)
            cp.cuda.Device().synchronize()
            print(f"PRELOAD_F32 {a.preload_f32} FP32 UP products done", flush=True)
        for mi, mode in enumerate(a.modes.split(",")):
            mism = []
            if mode == "double":
                def opf(x, _m=mism):
                    y1 = op(x)
                    y2 = op(x)
                    d = float(cp.linalg.norm(y1 - y2) / cp.linalg.norm(y1))
                    _m.append(d)
                    return y1
                xp = cp
            elif mode == "sync":
                def opf(x):
                    cp.cuda.Device().synchronize()
                    y = op(cp.ascontiguousarray(x).copy())
                    cp.cuda.Device().synchronize()
                    return y.copy()
                xp = cp
            elif mode == "host":
                def opf(x):
                    return cp.asnumpy(op(cp.asarray(x)))
                xp = np
            else:
                opf, xp = op, cp
            t0 = time.perf_counter()
            res = gl.lanczos(xp, opf, n, k, a.steps, 0.0, 32, np.float64, start, fixed_steps=a.steps)
            secs = time.perf_counter() - t0
            Q = cp.asarray(res["Q"])
            al, be, J = res["alpha"], res["beta"], res["steps"]
            along, argi = [], []
            for j in range(J):
                y = op(Q[j]); y = y - y.mean()
                r = y - al[j] * Q[j] - be[j] * Q[j + 1] - (be[j - 1] * Q[j - 1] if j > 0 else 0)
                c = cp.asnumpy(Q @ r)
                along.append(float(np.abs(c).max()))
                argi.append(int(np.argmax(np.abs(c))))
            first_bad = next((j for j in range(J) if along[j] > 1e-3), None)
            rec = dict(mode=mode, seconds=secs, along_basis_max=along, along_basis_argmax=argi,
                       first_step_along_gt_1em3=first_bad, double_mismatch=mism)
            for jj in (96, 128):
                if jj > J:
                    continue
                th, V, est = gl.ritz(cp, dict(alpha=al[:jj], beta=be[:jj], steps=jj, Q=Q), k, np.float64)
                r_ = gl.verify(op, th, cp.asnumpy(V))
                rec[f"resid_{jj}"] = r_
                rec[f"est_{jj}"] = est.tolist()
            m = np.array(mism) if mism else np.zeros(0)
            print(f"GLITCH,label={a.label},kcap={a.kcap},run={mi},mode={mode},seconds={secs:.2f},first_step_along_gt_1e-3={first_bad},"
                  f"along_max={max(along):.2e},along_at_first_bad_argmax={argi[first_bad] if first_bad is not None else None},"
                  f"double_calls={len(m)},double_mismatch_gt_1e-13={int((m > 1e-13).sum()) if m.size else None},"
                  f"double_mismatch_max={m.max() if m.size else None},"
                  f"resid96_max={max(rec.get('resid_96', [np.nan])):.2e},resid96_top={rec.get('resid_96', [np.nan])[0]:.2e},"
                  f"resid128_max={max(rec.get('resid_128', [np.nan])):.2e}", flush=True)
            if mism:
                bad = [(j, d) for j, d in enumerate(mism) if d > 1e-13]
                print(f"GLITCH_STEPS,run={mi},{bad[:20]}", flush=True)
            print(f"ALONG,run={mi}," + " ".join(f"{j}:{along[j]:.1e}@{argi[j]}" for j in range(0, J, 4)), flush=True)
            out[f"{mi}_{mode}"] = rec
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"glitch_{a.label}_k{a.kcap}_" + os.path.basename(a.grg_spmv) + ".json"), "w") as f:
        json.dump(out, f, indent=1, default=float)


if __name__ == "__main__":
    main()
