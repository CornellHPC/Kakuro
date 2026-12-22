#!/usr/bin/env python3
"""repeat_test.py — does Mikado's captured GPU operator return a wrong result on SOME calls?

check_ops.py found each direction correct on two calls. A Lanczos run makes hundreds of calls, and its Ritz pairs
verify at 1e-6..1e-4 although the estimates say 1e-10..1e-13 (float64), with a different worst value in every
process: the signature of an operator that is occasionally wrong. Here, per capture width (k = 1, and k = 2 with the
vector in row 0 and zeros in row 1 = Mikado's --force-spmm remedy):
  A. one fixed input, K x = G D G^T x applied N times; every result against pygrgl's float64 CPU traversal;
  B. M fresh inputs, each applied twice back to back; the two results against each other;
  C. G^T x (UP only) N times against the CPU reference.
Prints per test: calls, calls with relative error > 1e-12, max and median relative error, and the GPU time per call.
"""
import argparse
import time
from contextlib import ExitStack

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grg_spmv")
    ap.add_argument("grg")
    ap.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    ap.add_argument("--n-rep", type=int, default=300)
    ap.add_argument("--m-pairs", type=int, default=150)
    ap.add_argument("--ks", default="1,2")
    a = ap.parse_args()
    import cupy as cp
    import pygrgl
    from pygrgl_spmv import make_backend_cusparse, load_grg_spmv_multi
    from pygrgl_spmv.adaptor import RunConfigs, CaptureSpec
    from pygrgl_spmv.grg import RuntimeRequirements
    dt = np.dtype(a.dtype)
    bad = 1e-12 if dt == np.float64 else 1e-5
    rq = RuntimeRequirements(max_k_up=2, max_k_down=2, need_down_miss_input=False, need_up_miss_output=False,
                             need_init_vector=False, need_init_matrix=False, need_init_xtx=False)
    grg = pygrgl.load_immutable_grg(a.grg)
    U, Dn = pygrgl.TraversalDirection.UP, pygrgl.TraversalDirection.DOWN
    with ExitStack() as stack:
        for k in [int(s) for s in a.ks.split(",")]:
            rc = RunConfigs(req=rq, capture_ops=(CaptureSpec("up", k, by_individual=False),
                                                 CaptureSpec("down", k, by_individual=False)))
            op = load_grg_spmv_multi([a.grg_spmv], make_backend_cusparse(device=0, capture=True, native=True), rc,
                                     stack, dtype=dt)[0]
            n = int(op.num_samples)

            def mm(v, d):
                if k == 1:
                    return op.matmul(v.reshape(1, -1), d)[0]
                x2 = cp.zeros((2, v.size), dtype=dt)
                x2[0] = v
                return op.matmul(x2, d)[0]

            car = mm(cp.ones(n, dtype=dt), "up").astype(cp.float64)
            p = car / n
            D = cp.zeros_like(p)
            ok = (p > 0) & (p < 1)
            D[ok] = 1.0 / (2.0 * p[ok] * (1.0 - p[ok]))
            Dd = D.astype(dt)
            Dh = cp.asnumpy(Dd).astype(np.float64)

            def K(v):
                return mm(Dd * mm(v, "up"), "down")

            def Kcpu(v):
                u = pygrgl.matmul(grg, v.reshape(1, -1), U)[0]
                return pygrgl.matmul(grg, (Dh * u).reshape(1, -1), Dn)[0]

            rng = np.random.default_rng(100 + k)
            xh = rng.standard_normal(n).astype(dt).astype(np.float64)
            xh -= xh.mean()
            xh = xh.astype(dt).astype(np.float64)
            ref = Kcpu(xh)
            refu = pygrgl.matmul(grg, xh.reshape(1, -1), U)[0]
            x = cp.asarray(xh, dtype=dt)
            for name, f, r in (("A_K_fixed", K, ref), ("C_UP_fixed", lambda v: mm(v, "up"), refu)):
                errs = []
                cp.cuda.Device().synchronize()
                t0 = time.perf_counter()
                for _ in range(a.n_rep):
                    y = f(x)
                    errs.append(float(cp.linalg.norm(y.astype(cp.float64) - cp.asarray(r))) / float(np.linalg.norm(r)))
                cp.cuda.Device().synchronize()
                ms = (time.perf_counter() - t0) / a.n_rep * 1e3
                e = np.array(errs)
                worst = np.argsort(e)[::-1][:5]
                print(f"REPEAT,k={k},dtype={a.dtype},test={name},calls={len(e)},n_bad={int((e > bad).sum())},"
                      f"max={e.max():.3e},median={np.median(e):.3e},ms_per_call_incl_check={ms:.3f},"
                      f"worst_calls={worst.tolist()},worst_errs={[float(f'{v:.2e}') for v in e[worst]]}", flush=True)
            d = []
            for i in range(a.m_pairs):
                v = cp.asarray(rng.standard_normal(n), dtype=dt)
                v -= v.mean()
                y1 = K(v).astype(cp.float64)
                y2 = K(v).astype(cp.float64)
                d.append(float(cp.linalg.norm(y1 - y2) / cp.linalg.norm(y1)))
            d = np.array(d)
            print(f"REPEAT,k={k},dtype={a.dtype},test=B_K_pairs,pairs={len(d)},n_bad={int((d > bad).sum())},"
                  f"max={d.max():.3e},median={np.median(d):.3e},worst_pairs={np.argsort(d)[::-1][:5].tolist()}", flush=True)


if __name__ == "__main__":
    main()
