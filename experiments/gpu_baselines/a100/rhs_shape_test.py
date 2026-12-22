#!/usr/bin/env python3
"""rhs_shape_test.py -- the input shape of a k = 1 product: does a single-column 2-D right-hand side (1, n_in) send
Mikado's cuSPARSE products down a slower SpMM path than a 1-D (n_in,) one?

Three parts, one artifact, k = 1, FP64 (or --dtype):
  api    Mikado's public matmul (load_grg_spmv_multi, captured + GPU-native = evaluate.py defaults; and eager) with a
         1-D (n_in,) cupy/numpy input and with a (1, n_in) input: does each shape run, and its time
  plans  grg-spmv's runtime bench path (plan_cusparse_layout + CusparseRuntime + prepare_matmul_cuda, as
         scripts/bench/cusparse.py) for each cuSPARSE plan preset (dense-operand order ROW / COL, op_b N / T):
         3 runs x (3 warmup + 10 timed sweeps), as the evaluate.py sweeps; output kept for the check
  check  float64: every plan's output against the shared-csr plan (= Mikado's adaptor default) on the same random
         input (max relative error), and UP / DOWN of ones against integers (carriers per mutation / mutations per
         sample must be exact)
Kernel names come from running this script under nsys (sbatch), not from here.
"""
import argparse
import json
import os
import sys
import time
from contextlib import ExitStack

import numpy as np

W = os.environ.get("W") or sys.exit("set W: the work dir that holds src/grg-spmv (the Mikado grg-spmv checkout)")
sys.path.insert(0, os.path.join(W, "src", "grg-spmv"))


def sync():
    import torch
    torch.cuda.synchronize()


def api_part(path, dtype, direction, warmup, trials, runs, modes=("captured_native", "eager")):
    import cupy as cp
    from pygrgl_spmv import make_backend_cusparse, load_grg_spmv_multi
    from pygrgl_spmv.adaptor import RunConfigs, CaptureSpec
    from pygrgl_spmv.grg import RuntimeRequirements
    out = {}
    for mode in modes:
        cap = mode == "captured_native"
        req = RunConfigs(
            req=RuntimeRequirements(max_k_up=1, max_k_down=1, need_down_miss_input=False, need_up_miss_output=False,
                                    need_init_vector=False, need_init_matrix=False, need_init_xtx=False),
            capture_ops=(CaptureSpec("up", 1, by_individual=False), CaptureSpec("down", 1, by_individual=False)))
        with ExitStack() as stack:
            op = load_grg_spmv_multi([path], make_backend_cusparse(device=0, capture=cap, native=cap), req, stack,
                                     dtype=dtype)[0]
            cols = op.num_samples if direction == "up" else op.num_mutations
            x = np.random.default_rng(2026).standard_normal(cols).astype(dtype)
            for shape_name, arr in (("1d", x), ("2d_1xn", x.reshape(1, -1))):
                a = cp.asarray(arr) if cap else arr
                key = f"{mode}/{shape_name}"
                try:
                    for _ in range(warmup):
                        op.matmul(a, direction)
                    cp.cuda.Device(0).synchronize()
                    means = []
                    for _ in range(runs):
                        ts = []
                        for _ in range(trials):
                            t0 = time.perf_counter()
                            r = op.matmul(a, direction)
                            cp.cuda.Device(0).synchronize()
                            ts.append((time.perf_counter() - t0) * 1e3)
                        means.append(float(np.mean(ts)))
                    out[key] = dict(ok=True, run_means_ms=means, out_shape=list(r.shape))
                except Exception as e:  # noqa: BLE001  -- the shape contract is what is being tested
                    out[key] = dict(ok=False, error=f"{type(e).__name__}: {e}"[:300])
                print("API", key, json.dumps(out[key]), flush=True)
    return out


def plan_part(path, dtype, direction, plans, warmup, trials, runs, ones):
    import torch
    from scripts.bench.cusparse import parse_cusparse_plan, plan_cusparse_layout, CusparseRuntime
    from scripts.bench.run import baseline_requirements, _copy_on_runtime_stream
    res, outs = {}, {}
    for name in plans:
        pair = parse_cusparse_plan(name)
        layout = plan_cusparse_layout(artifacts=[path], pair=pair, dtype=np.dtype(dtype),
                                      requirements=baseline_requirements(direction=direction, k=1),
                                      vram_budget_bytes=0, ring_buffer_size=0, allow_residency=True, device=0,
                                      stream=0)
        with CusparseRuntime(layout) as rt:
            (grg,) = rt.grgs
            cols = grg.num_samples if direction == "up" else grg.num_mutations
            m = np.random.default_rng(2026).standard_normal((1, cols)).astype(dtype)
            with grg.prepare_matmul_cuda(direction=direction, k=1) as op:
                src = torch.from_numpy(m).to(device=op.input.device)
                src1 = torch.ones_like(src)
                sync()
                for _ in range(warmup):
                    _copy_on_runtime_stream(rt, op.input, src); op(); sync()
                means = []
                for _ in range(runs):
                    ts = []
                    for _ in range(trials):
                        t0 = time.perf_counter()
                        _copy_on_runtime_stream(rt, op.input, src); op(); sync()
                        ts.append((time.perf_counter() - t0) * 1e3)
                    means.append(float(np.mean(ts)))
                y = op.output.detach().double().cpu().numpy().copy()
                _copy_on_runtime_stream(rt, op.input, src1); op(); sync()
                y1 = op.output.detach().double().cpu().numpy().copy()
        int_err = float(np.abs(y1 - np.round(y1)).max())
        res[name] = dict(input_shape=[1, cols], run_means_ms=means, mean_ms=float(np.mean(means)),
                         ones_max_dev_from_integer=int_err, ones_sum=float(y1.sum()))
        outs[name] = (y, y1)
        print("PLAN", name, direction, json.dumps(res[name]), flush=True)
    base = "shared-csr" if "shared-csr" in outs else plans[0]
    yb, y1b = outs[base]
    for name, (y, y1) in outs.items():
        res[name]["max_rel_err_vs_" + base] = float(np.abs(y - yb).max() / np.abs(yb).max())
        res[name]["ones_equal_" + base] = bool(np.array_equal(y1, y1b))
        print("CHECK", name, direction, res[name]["max_rel_err_vs_" + base], res[name]["ones_equal_" + base], flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grg_spmv")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dtype", default="float64", choices=("float64", "float32"))
    ap.add_argument("--parts", default="api,plans")
    ap.add_argument("--dirs", default="up,down")
    ap.add_argument("--api-modes", default="captured_native,eager")
    ap.add_argument("--plans", default="shared-csr,exhaustive-best,shared-csr-reinterpret")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dt = np.float32 if a.dtype == "float32" else np.float64
    rec = dict(tag=a.tag, args=vars(a), job=os.environ.get("SLURM_JOB_ID"), host=os.uname().nodename,
               cuda_home=os.environ.get("CUDA_HOME"))
    for d in a.dirs.split(","):
        if "api" in a.parts:
            rec[f"api_{d}"] = api_part(a.grg_spmv, dt, d, a.warmup, a.trials, a.runs, a.api_modes.split(","))
        if "plans" in a.parts:
            rec[f"plans_{d}"] = plan_part(a.grg_spmv, dt, d, a.plans.split(","), a.warmup, a.trials, a.runs, True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"{a.tag}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print("WROTE", os.path.join(a.out, f"{a.tag}.json"))


if __name__ == "__main__":
    main()
