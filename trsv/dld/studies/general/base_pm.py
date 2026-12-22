#!/usr/bin/env python3
"""base_pm.py <dir with <name>_L.npz> <work dir> <name ...> [--reps 20] [--threads 1,8,32,64] [--no-gpu]

GPU and CPU baselines of ONE triangular solve L x = b for the general factors (paper, eval-general), on one node
(Perlmutter GPU node: one A100, AMD EPYC 7763, node exclusive). The same factor files, right-hand side (seed 3) and
checks as cpu.py. Per factor and precision (f64, f32), median wall time of --reps solves after one warm-up:
  gpu_solve     cuSPARSE generic API, cusparseSpSM with one right-hand side, CSR, default algorithm: the SOLVE phase
                alone, timed between stream synchronizations (the analysis is done once and reported separately as
                gpu_analysis: an application that solves many right-hand sides pays it once)
  gpu_oneshot   cupyx.scipy.sparse.linalg.spsolve_triangular: analysis + solve + descriptors on every call
  c_serial      forward substitution in C, one thread (trsv_csr.c, gcc -O3 -march=native)
  c_level<t>    level-scheduled forward substitution with OpenMP, t threads (trsv_lvl.c): a plain level schedule,
                not a tuned library
  scipy         scipy.sparse.linalg.spsolve_triangular (f64 only, 3 calls)
Every result is checked against the serial f64 solve (max abs difference / max abs value). Vectors stay on the
device for the GPU numbers: no host transfer is in them (the wafer's kernel cycles have none either).
Prints BASE,<json> per factor.
"""
import argparse
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import scipy
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("work")
ap.add_argument("names", nargs="+")
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--threads", default="1,8,32,64")
ap.add_argument("--no-gpu", action="store_true")
ap.add_argument("--rhs", choices=("wafer", "seed3"), default="wafer",
                help="wafer (default): the wafer run's own vector, needs <name>_perm.npy and <name>_d.npy "
                     "next to <name>_L.npz; seed3: the vector of the A100 / EPYC 7763 baselines (not the wafer's)")
a = ap.parse_args()
THREADS = [int(t) for t in a.threads.split(",")]
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(a.work, exist_ok=True)


def wafer_rhs(pfx, K, rhs):
    """= gen_lib.wafer_rhs (inline: this script runs alone on Perlmutter). b in L's original order (float64) and the
    float32 vector the wafer receives, bt = (b[perm] / d).astype(float32). wafer: run_dld_test.py's draw on the
    wafer's file (default_rng(1), U(0,1) times a sign per row, float32, level order, d = 1 on the wafer), mapped to
    L x = b by b[perm] = d * bt (L = D (I - N), perm[new] = old). seed3: the A100 / EPYC 7763 baselines' vector."""
    perm = np.load(pfx + "_perm.npy")
    d = np.load(pfx + "_d.npy")
    if rhs == "wafer":
        rng = np.random.default_rng(1)
        bw = rng.random(K)
        bw = bw * np.where(rng.random(K) < 0.5, -1.0, 1.0)
        bt = bw.astype(np.float32)
        b = np.empty(K)
        b[perm] = d * bt.astype(np.float64)
    else:
        rng = np.random.default_rng(3)
        b = rng.random(K) * np.where(rng.random(K) < 0.5, -1.0, 1.0)
        bt = (b[perm] / d).astype(np.float32)
    return b, bt


def build(src, flags):
    so = os.path.join(a.work, os.path.basename(src).replace(".c", ".so"))
    r = subprocess.run(["gcc", "-O3", "-march=native", *flags, "-shared", "-fPIC", "-o", so, os.path.join(here, src)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return ctypes.CDLL(so)


CS, CL = build("trsv_csr.c", []), build("trsv_lvl.c", ["-fopenmp"])
P = ctypes.c_void_p


def ptr(x):
    return x.ctypes.data_as(P)


def med(fn, reps):
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)) * 1e3, float(np.min(ts)) * 1e3


def err(x, ref):
    return float(np.abs(np.asarray(x, dtype=np.float64) - ref).max() / np.abs(ref).max())


gpu = None
if not a.no_gpu:
    import cupy as cp
    import cupyx.scipy.sparse as csp
    import cupyx.scipy.sparse.linalg as cspla
    from cupy._core import _dtype
    from cupy.cuda import device as _device
    from cupy_backends.cuda.libs import cusparse as _cs
    from cupyx.cusparse import DnMatDescriptor, SpMatDescriptor
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip().split("\n")[0]

    def sync():
        cp.cuda.get_current_stream().synchronize()

    def gpu_case(L, b, dtype, reps):
        """cusparseSpSM split into its phases, with the calls of cupyx.cusparse.spsm (CuPy 14.2)"""
        A = csp.csr_matrix(L.astype(dtype))
        A.sum_duplicates()
        bg = cp.asarray(b.astype(dtype)).reshape(-1, 1, order="F")
        c = cp.zeros((A.shape[0], 1), dtype=dtype, order="F")      # SpSM needs the output zero-initialized
        h = _device.get_cusparse_handle()
        ma, mb, mc = SpMatDescriptor.create(A), DnMatDescriptor.create(bg), DnMatDescriptor.create(c)
        d = _cs.spSM_createDescr()
        alpha = np.array(1.0, dtype=dtype).ctypes
        ct, algo = _dtype.to_cuda_dtype(np.dtype(dtype)), _cs.CUSPARSE_SPSM_ALG_DEFAULT
        op = _cs.CUSPARSE_OPERATION_NON_TRANSPOSE
        try:
            ma.set_attribute(_cs.CUSPARSE_SPMAT_FILL_MODE, _cs.CUSPARSE_FILL_MODE_LOWER)
            ma.set_attribute(_cs.CUSPARSE_SPMAT_DIAG_TYPE, _cs.CUSPARSE_DIAG_TYPE_NON_UNIT)
            sync()
            t0 = time.perf_counter()
            n = _cs.spSM_bufferSize(h, op, op, alpha.data, ma.desc, mb.desc, mc.desc, ct, algo, d)
            buf = cp.empty(n, dtype=cp.int8)
            _cs.spSM_analysis(h, op, op, alpha.data, ma.desc, mb.desc, mc.desc, ct, algo, d, buf.data.ptr)
            sync()
            t_an = (time.perf_counter() - t0) * 1e3

            def solve():
                _cs.spSM_solve(h, op, op, alpha.data, ma.desc, mb.desc, mc.desc, ct, algo, d, buf.data.ptr)
                sync()
            solve()
            ts = []
            for _ in range(reps):
                c.fill(0)
                sync()
                t0 = time.perf_counter()
                solve()
                ts.append(time.perf_counter() - t0)
            x = cp.asnumpy(c).reshape(-1)
        finally:
            _cs.spSM_destroyDescr(d)

        def oneshot():
            cspla.spsolve_triangular(A, bg[:, 0], lower=True)
            sync()
        t_one = med(oneshot, 5)
        del A, bg, c, buf
        cp.get_default_memory_pool().free_all_blocks()
        return dict(analysis_ms=round(t_an, 4), solve_ms=round(float(np.median(ts)) * 1e3, 4),
                    solve_min_ms=round(float(np.min(ts)) * 1e3, 4), oneshot_ms=round(t_one[0], 4)), x

for name in a.names:
    L = sp.load_npz(os.path.join(a.src, name + "_L.npz")).tocsr()
    L.sort_indices()
    K = L.shape[0]
    assert L.nnz < 2 ** 31 and np.all(L.indices[L.indptr[1:] - 1] == np.arange(K)), "diagonal must end each row"
    b, bt = wafer_rhs(os.path.join(a.src, name), K, a.rhs)
    ip, ix = L.indptr.astype(np.int32), L.indices.astype(np.int32)
    lvl = np.zeros(K, dtype=np.int32)
    CL.trsv_levels.restype = ctypes.c_int32
    nlev = int(CL.trsv_levels(ctypes.c_int64(K), ptr(ip), ptr(ix), ptr(lvl)))
    rows = np.argsort(lvl, kind="stable").astype(np.int32)
    lptr = np.concatenate([[0], np.cumsum(np.bincount(lvl, minlength=nlev))]).astype(np.int64)
    model = platform.machine()
    if os.path.exists("/proc/cpuinfo"):
        model = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), model)
    out = dict(name=name, rows=K, nnz=int(L.nnz), levels=nlev, reps=a.reps, cpu=model, gpu=gpu, scipy=scipy.__version__,
               numpy=np.__version__, rhs=a.rhs, rhs_f64_sha256=hashlib.sha256(b.tobytes()).hexdigest(),
               rhs_wafer_f32_sha256=hashlib.sha256(bt.tobytes()).hexdigest())
    ref = None
    for dt, tag in ((np.float64, "f64"), (np.float32, "f32")):
        v, bb, x = L.data.astype(dt), b.astype(dt), np.zeros(K, dtype=dt)
        f = getattr(CS, "trsv_csr_" + tag)
        t = med(lambda: f(ctypes.c_int64(K), ptr(ip), ptr(ix), ptr(v), ptr(bb), ptr(x)), a.reps)
        if ref is None:
            ref = x.astype(np.float64).copy()
        out[f"c_serial_{tag}_ms"], out[f"c_serial_{tag}_err"] = round(t[0], 4), err(x, ref)
        g = getattr(CL, "trsv_lvl_" + tag)
        for th in THREADS:
            x[:] = 0
            t = med(lambda: g(ptr(ip), ptr(ix), ptr(v), ptr(bb), ptr(x), ctypes.c_int32(nlev), ptr(lptr), ptr(rows),
                              ctypes.c_int32(th)), a.reps)
            out[f"c_level{th}_{tag}_ms"], out[f"c_level{th}_{tag}_err"] = round(t[0], 4), err(x, ref)
        if gpu is not None:
            r, xg = gpu_case(L, b, dt, a.reps)
            for k_, v_ in r.items():
                out[f"gpu_{k_.replace('_ms', '')}_{tag}_ms"] = v_
            out[f"gpu_{tag}_err"] = err(xg, ref)
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        xs = spla.spsolve_triangular(L, b, lower=True)
        ts.append(time.perf_counter() - t0)
    out["scipy_f64_ms"], out["scipy_f64_err"] = round(float(np.median(ts)) * 1e3, 4), err(xs, ref)
    print("BASE," + json.dumps(out), flush=True)
