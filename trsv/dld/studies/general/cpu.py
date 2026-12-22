#!/usr/bin/env python3
"""cpu.py <name> [--reps 5] — CPU baseline of one triangular solve on THIS machine (a Mac, one thread; not a tuned
parallel SpTRSV library). Median of --reps wall times after one warm-up call:
  scipy_f64 / scipy_f32   scipy.sparse.linalg.spsolve_triangular(L, b, lower=True) on the factor in its original
                          order (CSR, sorted), b and L in that precision; the dtype of the result is reported.
                          (scipy converts the format and calls SuperLU's gstrs on every call: that work is in the time)
  c_f64 / c_f32           serial forward substitution in C on the same CSR factor (trsv_csr.c, cc -O3, one thread):
                          what a plain CPU code does without scipy's per-call format work
  level_f64 / level_f32   a level-scheduled solve in numpy on the prescaled, level-ordered system the wafer solves
                          (x = b~ + N x, one gather + multiply + segmented sum per level), checked against scipy
Prints CPU,<json>.
"""
import argparse
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import time

import numpy as np
import scipy
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import gen_lib as g

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--mem-gb", type=float, default=12.0)
ap.add_argument("--rhs", choices=("wafer", "seed3"), default="wafer",
                help="wafer (default): the wafer run's own vector (gen_lib.wafer_rhs); seed3: the "
                     "A100 / EPYC 7763 baselines' vector")
args = ap.parse_args()
g.watchdog(args.mem_gb)
p = g.prefix(args.name)
L = sp.load_npz(p + "_L.npz").tocsr()
L.sort_indices()
K = L.shape[0]
b, _bt = g.wafer_rhs(p, K, args.rhs)


def med(fn, reps):
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        r = fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), [round(t * 1e3, 3) for t in ts], r


def level_solver(N, cut, dtype):
    data = N.data.astype(dtype)
    idx = N.indices
    ptr = N.indptr.astype(np.int64)
    bounds = [(int(cut[l]), int(cut[l + 1])) for l in range(1, len(cut) - 1)]
    segs = [(int(ptr[r0]), int(ptr[r1]), (ptr[r0:r1] - ptr[r0])) for r0, r1 in bounds]

    def solve(bt):
        x = bt.copy()
        for (r0, r1), (e0, e1, st) in zip(bounds, segs):
            x[r0:r1] += np.add.reduceat(data[e0:e1] * x[idx[e0:e1]], st)     # every row above level 0 has an input
        return x
    return solve


def c_solver():
    so = os.path.join(g.WORK, "trsv_csr.so")
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trsv_csr.c")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        r = subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", so, src], capture_output=True, text=True)
        if r.returncode != 0:
            return None
    try:
        return ctypes.CDLL(so)
    except OSError:
        return None


CLIB = c_solver()
out = dict(name=args.name, K=int(K), nnz_L=int(L.nnz), reps=args.reps, rhs=args.rhs,
           rhs_f64_sha256=hashlib.sha256(b.tobytes()).hexdigest(),
           rhs_wafer_f32_sha256=hashlib.sha256(_bt.tobytes()).hexdigest(),
           machine=platform.machine(), python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
try:
    out["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
except OSError:
    pass
# one precision at a time and the factor before the level-ordered system: the peak stays near two copies of L
x64 = None
for nm, dt in (("f64", np.float64), ("f32", np.float32)):
    if L.dtype != dt:
        L = L.astype(dt)
    bd = b.astype(dt)
    t, ts, x = med(lambda: spla.spsolve_triangular(L, bd, lower=True), args.reps)
    out[f"scipy_{nm}_ms"], out[f"scipy_{nm}_all_ms"], out[f"scipy_{nm}_result_dtype"] = t * 1e3, ts, str(x.dtype)
    if x64 is None:
        x64 = x.astype(np.float64)
        out["scipy_f64_residual"] = float(np.abs(L @ x64 - b).max() / max(1.0, np.abs(b).max()))
    else:
        out["scipy_f32_vs_f64_rel"] = float(np.abs(x.astype(np.float64) - x64).max() / np.abs(x64).max())
    del x
    if CLIB is not None:
        fn = getattr(CLIB, "trsv_csr_" + nm)
        fn.restype = None
        fn.argtypes = [ctypes.c_int64] + [ctypes.c_void_p] * 5
        assert L.indptr.dtype == np.int32 and L.indices.dtype == np.int32 and L.has_sorted_indices
        assert (L.indices[L.indptr[1:] - 1] == np.arange(K)).all()         # the diagonal ends every row
        xc = np.empty(K, dtype=dt)
        ptr_, idx_, val_ = L.indptr, L.indices, np.ascontiguousarray(L.data)
        t, ts, _ = med(lambda: fn(K, ptr_.ctypes.data, idx_.ctypes.data, val_.ctypes.data, bd.ctypes.data,
                                  xc.ctypes.data), args.reps)
        out[f"c_{nm}_ms"], out[f"c_{nm}_all_ms"] = t * 1e3, ts
        out[f"c_{nm}_vs_scipy_f64_rel"] = float(np.abs(xc.astype(np.float64) - x64).max() / np.abs(x64).max())
        del xc, ptr_, idx_, val_
    g.log(f"{args.name} {nm}: scipy {out[f'scipy_{nm}_ms']:.2f} ms (result {out[f'scipy_{nm}_result_dtype']}), "
          f"serial C {out.get(f'c_{nm}_ms', float('nan')):.2f} ms")
del L
N, height, cut, d = g.load_system(args.name)
perm = np.load(p + "_perm.npy")
out["levels"] = int(len(cut) - 1)
for nm, dt in (("f64", np.float64), ("f32", np.float32)):
    solve = level_solver(N, cut, dt)
    bt = (b[perm] / d).astype(dt)
    t, ts, xl = med(lambda: solve(bt), args.reps)
    out[f"level_{nm}_ms"], out[f"level_{nm}_all_ms"] = t * 1e3, ts
    xo = np.empty(K)
    xo[perm] = xl
    out[f"level_{nm}_vs_scipy_f64_rel"] = float(np.abs(xo - x64).max() / np.abs(x64).max())
    g.log(f"{args.name} {nm}: level-scheduled numpy {out[f'level_{nm}_ms']:.2f} ms over {out['levels']} levels "
          f"(vs scipy f64 {out[f'level_{nm}_vs_scipy_f64_rel']:.1e})")
    del solve
out["peak_rss_gb"] = round(g.rss_gb(), 2)
with open(p + "_cpu.json", "w") as f:
    json.dump(out, f, indent=1)
print("CPU," + json.dumps(out))
