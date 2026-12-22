#!/usr/bin/env python3
"""check_ops.py — is Mikado v0.2's GPU operator correct and deterministic on this software stack?

For one .grg_spmv (and its .grg for the CPU reference) and one dtype, per direction (up = G^T x, down = G w):
  * the k = 1 captured graph (what evaluate.py's kernel benchmark and gpu_lanczos.py use), called twice on the
    same input (determinism),
  * the k = 2 captured graph with the vector in row 0 and zeros in row 1 (what Mikado's --force-spmm does to
    remedy the cuSPARSE k = 1 precision error the README describes for CUDA < 13.3.1),
  * pygrgl's float64 CPU traversal of the .grg (independent reference).
Prints relative 2-norm errors and max relative entry errors, and the cuSPARSE library Mikado loaded.
Integer-valued inputs (0/1 and small integers) make the exact answer an integer: an exact operator reproduces it.
"""
import argparse
import logging
import time
from contextlib import ExitStack

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grg_spmv")
    ap.add_argument("grg")
    ap.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    import cupy as cp
    import pygrgl
    from pygrgl_spmv import make_backend_cusparse, load_grg_spmv_multi
    from pygrgl_spmv.adaptor import RunConfigs, CaptureSpec
    from pygrgl_spmv.grg import RuntimeRequirements
    dt = np.dtype(a.dtype)
    rq = RuntimeRequirements(max_k_up=2, max_k_down=2, need_down_miss_input=False, need_up_miss_output=False,
                             need_init_vector=False, need_init_matrix=False, need_init_xtx=False)

    def load(k):
        rc = RunConfigs(req=rq, capture_ops=(CaptureSpec("up", k, by_individual=False),
                                             CaptureSpec("down", k, by_individual=False)))
        return load_grg_spmv_multi([a.grg_spmv], make_backend_cusparse(device=0, capture=True, native=True), rc,
                                   stack, dtype=dt)[0]

    with ExitStack() as stack:
        op1 = load(1)
        op2 = load(2)
        n, m = int(op1.num_samples), int(op1.num_mutations)
        t0 = time.perf_counter()
        grg = pygrgl.load_immutable_grg(a.grg)
        print(f"CPU grg load {time.perf_counter() - t0:.1f} s; n={n} m={m} grg.num_samples={grg.num_samples} "
              f"grg.num_mutations={grg.num_mutations}")
        rng = np.random.default_rng(a.seed)
        inputs = {
            "up": {"normal": rng.standard_normal(n), "ones": np.ones(n), "int01": rng.integers(0, 2, n).astype(float)},
            "down": {"normal": rng.standard_normal(m), "ones": np.ones(m), "int03": rng.integers(0, 4, m).astype(float)},
        }
        for direction in ("up", "down"):
            pdir = pygrgl.TraversalDirection.UP if direction == "up" else pygrgl.TraversalDirection.DOWN
            for name, v in inputs[direction].items():
                v = v.astype(dt).astype(np.float64)              # the exact value the GPU sees
                t0 = time.perf_counter()
                ref = pygrgl.matmul(grg, v.reshape(1, -1), pdir)[0]
                tc = time.perf_counter() - t0
                x = cp.asarray(v.reshape(1, -1), dtype=dt)
                g1a = cp.asnumpy(op1.matmul(x, direction)[0]).astype(np.float64)
                g1b = cp.asnumpy(op1.matmul(x, direction)[0]).astype(np.float64)
                x2 = cp.zeros((2, v.size), dtype=dt); x2[0] = x[0]
                g2 = cp.asnumpy(op2.matmul(x2, direction)[0]).astype(np.float64)
                nr = np.linalg.norm(ref)
                den = np.maximum(np.abs(ref), 1.0)

                def err(g):
                    return np.linalg.norm(g - ref) / nr, float(np.max(np.abs(g - ref) / den)), int(np.sum(g != ref))
                e1a, e1b, e2 = err(g1a), err(g1b), err(g2)
                det = float(np.max(np.abs(g1a - g1b)))
                print(f"CHECK,dtype={a.dtype},dir={direction},input={name},k1_rel={e1a[0]:.3e},k1_maxrel={e1a[1]:.3e},"
                      f"k1_ndiff={e1a[2]},k1_rerun_rel={e1b[0]:.3e},k1_rerun_maxabsdiff={det:.3e},k2_rel={e2[0]:.3e},"
                      f"k2_maxrel={e2[1]:.3e},k2_ndiff={e2[2]},cpu_s={tc:.2f},len={ref.size}")


if __name__ == "__main__":
    main()
