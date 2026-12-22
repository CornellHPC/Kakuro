"""Single-GPU Mikado operators and the matched haplotype Lanczos recurrence."""

import json
from hashlib import file_digest

import numpy as np


def sha256(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def emit(kind, **values):
    print(json.dumps(dict(record=kind, **values), allow_nan=False), flush=True)


def pinned(cp, shape, dtype):
    """Page-locked staging keeps allocation outside the host-to-host timer."""
    size = int(np.prod(shape)) * np.dtype(dtype).itemsize
    return np.ndarray(shape, dtype, buffer=cp.cuda.alloc_pinned_memory(size))


def captures():
    from pygrgl_spmv import make_runconfig_kernel
    from pygrgl_spmv.adaptor import RunConfigs

    up, down = (make_runconfig_kernel(d, 1) for d in ("up", "down"))
    return RunConfigs(req=up.req, capture_ops=up.capture_ops + down.capture_ops)


def load_ops(paths, devices, stack, cpu=False, dtype=np.float64):
    # Match the GPU capture requirements even in the independent CPU reference.
    cfg = captures()
    if cpu:
        from pygrgl_spmv import (
            ReferencePlan,
            ReferencePlanPair,
            ReferenceRuntime,
            plan_reference_layout,
        )

        pair = ReferencePlanPair(
            ReferencePlan(store="N", fmt="CSR"), ReferencePlan(store="T", fmt="CSC")
        )
        layout = plan_reference_layout(
            artifacts=paths, pair=pair, dtype=dtype, requirements=cfg.req
        )
        return stack.enter_context(ReferenceRuntime(layout)).grgs
    from pygrgl_spmv import load_grg_spmv_multi, make_backend_cusparse

    devmap = {p.stem: {"cuda_device": d} for p, d in zip(paths, devices, strict=True)}
    backend = make_backend_cusparse(device=devmap, allow_residency=True, capture=True, native=True)
    return load_grg_spmv_multi([str(p) for p in paths], backend, cfg, stack, dtype=dtype)


def ashost(xp, arr):
    return np.asarray(arr) if xp is np else xp.asnumpy(arr)


def sync(xp):
    if xp is not np:
        xp.cuda.get_current_stream().synchronize()


def product(op, x, d):
    y = op.matmul(x.reshape(1, -1), d, by_individual=False)[0]
    if y.dtype != x.dtype:
        raise ValueError(f"upstream {d} returned {y.dtype} for {x.dtype} input")
    return y


class MikadoQuery:
    resident = True

    def __init__(self, cp, op, direction, x, out, dtype=np.float64):
        self.dtype = dtype
        self.cp, self.op, self.direction, self.x, self.out = cp, op, direction, x, out

    def run(self):
        result = product(self.op, self.x.astype(self.dtype, copy=False), self.direction)
        self.cp.copyto(self.out, result, casting="unsafe")


def raw_operator(op, scale, x):
    return product(op, scale * product(op, x, "up"), "down")


def centered(op, scale, x):
    y = raw_operator(op, scale, x - x.mean())
    return y - y.mean()


def matched_lanczos(
    xp,
    apply,
    x0,
    cap=135,
    interval=32,
    k=30,
    tol=1e-6,
    dtype=np.float64,
    *,
    fixed_steps=None,
    mark=None,
    assembly=None,
    return_basis=False,
):
    """reorth=6: recent two on the first pass; full basis and mean on the second."""
    n = x0.size
    cap = min(n - 1, cap)
    if cap < k:
        raise ValueError("insufficient centered sample dimension")
    if fixed_steps is not None and not k <= fixed_steps <= cap:
        raise ValueError("fixed step count outside the Lanczos basis")
    Q = xp.empty((cap + 1, n), dtype=dtype)
    q = x0.astype(dtype, copy=True)
    q -= q.mean()
    Q[0] = q / xp.linalg.norm(q)
    alpha = xp.empty(cap, dtype)
    beta = xp.empty_like(alpha)
    checks = []
    if mark:
        mark("initialize_basis")
    for j in range(fixed_steps or cap):
        y = apply(Q[j])
        recent, basis = Q[max(0, j - 1) : j + 1], Q[: j + 1]
        # Project first on the two most recent vectors, then on the entire basis.
        h1 = recent @ y
        w = y - y.mean() - h1 @ recent
        h2 = basis @ w
        mean = w.mean()
        norm2 = w @ w - w.sum() * mean - h2 @ h2
        b = xp.sqrt(xp.maximum(norm2, 0))
        alpha[j], beta[j] = h1[-1] + h2[-1], b
        Q[j + 1] = xp.where(b > 0, w - mean - h2 @ basis, 0) / xp.where(b > 0, b, 1)
        step = j + 1
        if mark:
            mark("orthogonalization")
        if step >= k and (step % interval == 0 or step == cap or step == fixed_steps):
            # Even the FP32 baseline diagonalizes the small tridiagonal on the host in FP64.
            ah = ashost(xp, alpha[:step]).astype(np.float64, copy=False)
            bh = ashost(xp, beta[:step]).astype(np.float64, copy=False)
            T = np.diag(ah) + np.diag(bh[:-1], 1) + np.diag(bh[:-1], -1)
            lam, z = np.linalg.eigh(T)
            lam, z = lam[-k:][::-1], z[:, -k:][:, ::-1]
            if np.any(lam <= 0):
                raise ValueError("rank-deficient PCA problem")
            # This estimate controls termination. Verify the delivered vectors separately.
            est = np.abs(bh[-1] * z[-1]) / lam
            checks.append([step, float(est.max())])
            if mark:
                mark("host_ritz_check")
            if step == fixed_steps or (fixed_steps is None and est.max() <= tol):
                # Precision experiments can reassemble the very same basis outside the timer.
                ad = assembly or dtype
                vec = (xp.asarray(z.T, dtype=ad) @ Q[:step].astype(ad, copy=False)).T
                if mark:
                    mark("ritz_assembly")
                if return_basis:
                    return lam, vec, checks, z, Q[:step]
                return lam, vec, checks
    raise ValueError(f"30-PC recurrence reached cap without convergence: {checks}")
