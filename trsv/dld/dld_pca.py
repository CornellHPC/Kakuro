#!/usr/bin/env python3
"""
dld_pca.py — host side of the PCA on the wafer (kernel NPC > 0, compile_dld.py --pca).

The wafer runs power iteration with deflation for the centered operator  P K P,  K = G^T D G,  P = I - 11^T / N, as
the earlier on-wafer PCA prototype does, on the DLD solver: a --fused --same-homes build applies K as ONE solve
of the 2K system (UP, the weights D, DOWN), and one PCA step is

    y = K x ;  g = all-reduce [Sum y, Sum y v_0 .. Sum y v_{nf-1}, Sum y^2, Sum x y, Sum x x] ;
    x <- (y - mean - Sum_i (y . v_i) v_i) / ||that||            (pe_program.csl: dld_pca)

with the demeaning, the deflation and the normalization on the PEs. This module has what the host needs around it:

  std_weights   the weights of the standardized operator per node, D_i = (mutations on node i) / (2 p_i (1 - p_i)),
                p_i = carriers / N from one float64 UP solve (all mutations of a node have the node's carriers; the
                prototype's maps keep one mutation per node, its reference too: last write wins)
  FusedOp       K w in float64 on the samples (x_rows order), level-blocked solve of the same 2K system
  reference     top-k eigenpairs of P K P in float64 (scipy eigsh on FusedOp), saved for the driver
  emulate_*     the kernel's float32 order of the all-reduce (chain_order) and of one step, for the host test

The PCA records (experiments/io_eval/results/pca-fp64-operator.jsonl, pca-fp64-scheduled.jsonl) give the sha256 of
the copy that ran, 1397dad58b140a613640414fc3d7e87da43fd02186ef9fc9883f8789f34b2fb3; this copy differs from it only
in comments.

  python3 dld_pca.py weights --file <A.npz> --cutoffs <cutoffs.npy> --outputs <outputs.npy> --counts <mut_counts.npy> \
      --out <std_weights.npy>
  python3 dld_pca.py ref --build <build dir> --k 30 --out <ref.npz>          # the matrix of artifact_path.json
"""
import argparse
import ctypes
import hashlib
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE)); sys.path.insert(0, _HERE)

f32 = np.float32


# ------------------------------------------------------------------------------------------------
# weights of the standardized operator
# ------------------------------------------------------------------------------------------------
def std_weights(sys_up, counts):
    """D per UP row: counts_i / (2 p_i (1 - p_i)) on rows with mutations, p_i = samples below row i / samples; rows
    with p in {0, 1} (no variance) get 0. sys_up: the UP system (dld_matrix.build_system, not fused)."""
    from dld_matrix import reference_solve_N
    N = sp.csr_matrix(sys_up["N"])
    K = N.shape[0]
    counts = np.asarray(counts, dtype=np.float64)
    assert counts.shape == (K,), (counts.shape, K)
    samp = np.diff(N.indptr) == 0                     # rows without inputs: the samples
    nsamp = int(samp.sum())
    car = reference_solve_N(N, sys_up["height"], samp.astype(np.float64))
    p = car / nsamp
    w = np.zeros(K)
    m = (counts > 0) & (p > 0) & (p < 1)
    w[m] = counts[m] / (2.0 * p[m] * (1.0 - p[m]))
    return w, dict(samples=nsamp, mutation_rows=int((counts > 0).sum()), dropped=int(((counts > 0) & ~m).sum()),
                   p_min=float(p[m].min()) if m.any() else 0.0, p_max=float(p[m].max()) if m.any() else 0.0)


# ------------------------------------------------------------------------------------------------
# float64 operator on the samples
# ------------------------------------------------------------------------------------------------
class FusedOp:
    """K w = G^T D G w in float64 for w on the samples (the order of `x_rows`, the UP rows that carry b): one solve
    of the fused 2K system, x = b + N x, level by level on row blocks cut once; the output of the sample at UP row i
    is row 2K - 1 - i (dld_matrix.fused_system)."""

    def __init__(self, N, height, x_rows):
        N = sp.csr_matrix(N)
        K = N.shape[0]
        self.K = K
        self.x_rows = np.asarray(x_rows, dtype=np.int64)
        self.out_rows = K - 1 - self.x_rows
        order = np.argsort(np.asarray(height), kind="stable")
        hs = np.asarray(height)[order]
        bounds = np.searchsorted(hs, np.arange(int(hs.max()) + 2))
        self.blocks = []
        for h in range(1, len(bounds) - 1):
            rows = order[bounds[h]:bounds[h + 1]]
            if len(rows):
                B = N[rows, :]
                B.data = B.data.astype(np.float64)
                self.blocks.append((rows, B))
        self.n = len(self.x_rows)
        self.calls = 0

    def __call__(self, w):
        x = np.zeros(self.K)
        x[self.x_rows] = w
        for rows, B in self.blocks:
            x[rows] += B @ x
        self.calls += 1
        return x[self.out_rows]

    def centered(self, w):
        w = np.asarray(w, dtype=np.float64)
        u = self(w - w.mean())
        return u - u.mean()


class MirrorOp:
    """K w = G D G^T w in float64 on the UP system alone (compile_dld.py --mirror): x = b + N x by levels (b = w on
    the samples x_rows), c = D x on the mutation rows, then the transpose z = c + N^T z by levels from the top; the
    output of a sample is z at its own row. Same interface as FusedOp (n, __call__, centered)."""

    def __init__(self, N, height, x_rows, mut_rows, D):
        N = sp.csr_matrix(N)
        self.K = K = N.shape[0]
        self.x_rows = np.asarray(x_rows, dtype=np.int64)
        self.mut = np.asarray(mut_rows, dtype=np.int64)
        self.Dm = np.asarray(D, dtype=np.float64)[self.mut]
        h = np.asarray(height)
        order = np.argsort(h, kind="stable")
        hs = h[order]
        bounds = np.searchsorted(hs, np.arange(int(hs.max()) + 2))
        Nt = N.T.tocsr()
        self.up, self.dn = [], []
        for lv in range(len(bounds) - 1):
            rows = order[bounds[lv]:bounds[lv + 1]]
            if not len(rows):
                continue
            # Stable sorting preserves increasing row IDs within a height.
            # A slice updates an adjacent level directly in the solve workspace.
            index = slice(int(rows[0]), int(rows[-1]) + 1) if rows[-1] - rows[0] + 1 == len(rows) else rows
            if lv:
                B = N[index, :]
                if B.nnz:
                    B.data = B.data.astype(np.float64)
                    self.up.append((index, B))
            B = Nt[index, :]
            if B.nnz:
                B.data = B.data.astype(np.float64)
                self.dn.append((index, B))
        self.dn.reverse()
        self.n = len(self.x_rows)
        self.calls = 0

    def __call__(self, w):
        x = np.zeros(self.K)
        x[self.x_rows] = w
        for rows, B in self.up:
            x[rows] += B @ x
        weighted = self.Dm * x[self.mut]
        x.fill(0)
        x[self.mut] = weighted
        del weighted
        for rows, B in self.dn:
            x[rows] += B @ x
        self.calls += 1
        return x[self.x_rows]

    def centered(self, w):
        w = np.asarray(w, dtype=np.float64)
        u = self(w - w.mean())
        return u - u.mean()


class UnitMirrorOp(MirrorOp):
    """FP64 host operator for level-ordered GRGs whose stored edges all equal one."""

    def __init__(self, N, x_rows, mut_rows, D, solve, transpose):
        self.K, self.n = N.shape[0], len(x_rows)
        self.x_rows = np.asarray(x_rows, dtype=np.int64)
        self.mut = np.asarray(mut_rows, dtype=np.int64)
        self.Dm = np.asarray(D, dtype=np.float64)[self.mut]
        self.calls, self.solve = 0, solve
        # Snapshot the indices as the reference snapshots its per-level blocks.
        self.forward = N.indptr.copy(), N.indices.copy()
        p, c = self.forward
        self.reverse = np.empty_like(p), np.empty_like(c)
        rp, rc = self.reverse
        transpose(self.K, p.ctypes.data, c.ctypes.data, rp.ctypes.data, rc.ctypes.data)

    def _apply(self, vectors, width):
        x = np.zeros((self.K, width), dtype=np.float64)
        active = len(vectors)
        x[self.x_rows, :active] = vectors.T
        p, c = self.forward
        self.solve(self.K, p.ctypes.data, c.ctypes.data, x.ctypes.data, width, 0)
        weighted = x[self.mut]
        weighted *= self.Dm[:, None]
        x.fill(0)
        x[self.mut] = weighted
        del weighted
        p, c = self.reverse
        self.solve(self.K, p.ctypes.data, c.ctypes.data, x.ctypes.data, width, 1)
        self.calls += active
        return np.ascontiguousarray(x[self.x_rows, :active].T)

    def __call__(self, w):
        return self._apply(np.asarray(w, dtype=np.float64)[None, :], 1)[0]

    def centered_group(self, group):
        v = np.ascontiguousarray(group, dtype=np.float64)
        if v.ndim != 2 or v.shape[1] != self.n or not 1 <= len(v) <= 4:
            raise ValueError("expected one to four component vectors in sample order")
        y = self._apply(v - v.mean(axis=1, keepdims=True), 4 if len(v) > 1 else 1)
        y -= y.mean(axis=1, keepdims=True)
        return y


def make_mirror_op(N, height, x_rows, mut_rows, D, implementation="auto"):
    """Select compact unit-edge storage when the input and host library support it."""
    N = sp.csr_matrix(N)
    h = np.asarray(height)
    n = N.shape[0]
    if (implementation == "auto" and os.environ.get("DLD_NO_NATIVE") != "1"
            and 0 < n < 2**31 - 1 and N.shape == (n, n) and h.shape == (n,)
            and N.indices.dtype == N.indptr.dtype == np.int32 and len(N.indices) < 2**31 - 1
            and np.all(h[1:] >= h[:-1])):
        try:
            lib = ctypes.CDLL(os.path.join(_HERE, "io_native.so"))
            solve, transpose = lib.io_pca_unit_solve, lib.io_pca_unit_transpose
        except (AttributeError, OSError):
            solve = None
        if solve is not None:
            N.check_format(full_check=True)
            bounds = np.r_[0, np.flatnonzero(h[1:] != h[:-1]) + 1, n]
            # Together with SciPy's format check, this verifies every index and
            # excludes within-level dependencies before entering native code.
            earlier = all(N.indices[N.indptr[a]:N.indptr[b]].max(initial=-1) < a
                          for a, b in zip(bounds, bounds[1:]))
            if earlier and all(np.all(N.data[i:i + (1 << 20)] == 1) for i in range(0, N.nnz, 1 << 20)):
                solve.argtypes = [ctypes.c_int32] + [ctypes.c_void_p] * 3 + [ctypes.c_int32] * 2
                solve.restype = None
                transpose.argtypes = [ctypes.c_int32] + [ctypes.c_void_p] * 4
                transpose.restype = None
                return UnitMirrorOp(N, x_rows, mut_rows, D, solve, transpose)
    return MirrorOp(N, height, x_rows, mut_rows, D)


def centered_products(op, vectors):
    """Apply the centered operator to independent component rows, preserving their order."""
    if isinstance(op, UnitMirrorOp):
        for start in range(0, len(vectors), 4):
            yield from op.centered_group(vectors[start:start + 4])
    else:
        for vector in vectors:
            yield op.centered(vector)


def reference(op, k, tol=1e-10, seed=0):
    """Top-k eigenpairs of P K P (float64, scipy eigsh), descending; vectors in the op's sample order."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    n = op.n
    lin = LinearOperator((n, n), matvec=op.centered, dtype=np.float64)
    v0 = np.random.default_rng(seed).standard_normal(n)
    v0 -= v0.mean()
    lam, vec = eigsh(lin, k=k, which="LA", tol=tol, v0=v0)
    o = np.argsort(lam)[::-1]
    return lam[o], vec[:, o]


# ------------------------------------------------------------------------------------------------
# float32 emulation of the kernel (all-reduce on the solve's routes, one step)
# ------------------------------------------------------------------------------------------------
def _row_reduce(orders_v, vals, v):
    """Row v's two-phase reduce in the kernel's float32 order (dld_plan.emulate): vals (B, S) by px."""
    halves = []
    for segs in orders_v:
        lead = None
        for seg in segs:
            acc = None
            for px in seg[:-1]:
                mine = vals[:, px]
                acc = mine if acc is None else (mine + acc).astype(f32)
            mine = vals[:, seg[-1]]
            if acc is not None:
                mine = (mine + acc).astype(f32)
            lead = mine if lead is None else (mine + lead).astype(f32)
        halves.append(lead)
    buf = vals[:, v].astype(f32)
    for h in halves:
        if h is not None:
            buf = (buf + h).astype(f32)
    return buf


def emulate_allreduce(S, G, part):
    """part (B, S * S) float32, PE index px * S + py. Pass 1: row py reduces into PE(py, py), multicast down column
    py (PE(px, .) gets R[px]); pass 2: every PE packs R[px], row py reduces, multicast. Returns (B, S * S): the total
    as PE (px, py) holds it (= T[px], row px's sum of pass 2)."""
    from dld_plan import chain_order
    part = np.asarray(part, dtype=f32)
    B = part.shape[0]
    P = part.reshape(B, S, S)                         # [b, px, py]
    orders = [chain_order(S, G, v) for v in range(S)]
    R = np.stack([_row_reduce(orders[v], P[:, :, v], v) for v in range(S)], axis=1)      # (B, S): row sums
    T = np.stack([_row_reduce(orders[v], R, v) for v in range(S)], axis=1)               # pass 2: PE(px, v) packs R[px]
    return np.repeat(T[:, :, None], S, axis=2).reshape(B, S * S)


def emulate_step(S, G, own, xw, yw, pcs, nf, inv_n, src_x=False, nonorm=False):
    """One dld_pca step after the solve (or pca_project with src_x), float32 as the kernel orders it.
    own (n,) samples per PE; xw, yw (MAX_Y, n) words; pcs (NPC, MAX_Y, n). Returns (x words, hist (4, n), g (B, n))."""
    xw = np.asarray(xw, dtype=f32)
    yw = xw if src_x else np.asarray(yw, dtype=f32)
    MY, n = xw.shape
    B = nf + 4
    part = np.zeros((B, n), dtype=f32)
    for j in range(MY):
        on = own > j
        xv, yv = xw[j], yw[j]
        part[0] = np.where(on, (part[0] + yv).astype(f32), part[0])
        for i in range(nf):
            part[1 + i] = np.where(on, (part[1 + i] + (yv * pcs[i, j]).astype(f32)).astype(f32), part[1 + i])
        part[1 + nf] = np.where(on, (part[1 + nf] + (yv * yv).astype(f32)).astype(f32), part[1 + nf])
        part[2 + nf] = np.where(on, (part[2 + nf] + (xv * yv).astype(f32)).astype(f32), part[2 + nf])
        part[3 + nf] = np.where(on, (part[3 + nf] + (xv * xv).astype(f32)).astype(f32), part[3 + nf])
    g = emulate_allreduce(S, G, part)
    s = g[0]
    mean = (s * f32(inv_n)).astype(f32)
    nrm2 = (g[1 + nf] - (s * mean).astype(f32)).astype(f32)
    for i in range(nf):
        nrm2 = (nrm2 - (g[1 + i] * g[1 + i]).astype(f32)).astype(f32)
    nrm = np.where(nrm2 > 0, np.sqrt(np.maximum(nrm2, 0)).astype(f32), f32(0))
    with np.errstate(divide="ignore"):
        inv = np.where(nrm > 0, (f32(1) / np.where(nrm > 0, nrm, f32(1))).astype(f32), f32(0))
    if nonorm:                                       # the first projection of a Lanczos step: w, not normalized
        inv = np.ones_like(inv)
    xo = xw.copy()
    for j in range(MY):
        on = own > j
        v = (yw[j] - mean).astype(f32)
        for i in range(nf):
            v = (v - (g[1 + i] * pcs[i, j]).astype(f32)).astype(f32)
        xo[j] = np.where(on, (v * inv).astype(f32), xw[j])
    with np.errstate(divide="ignore", invalid="ignore"):
        rq = np.where(g[3 + nf] > 0, (g[2 + nf] / np.where(g[3 + nf] > 0, g[3 + nf], 1)).astype(f32), f32(0))
    hist = np.stack([rq, nrm, mean, g[1 + nf]]).astype(f32)
    return xo, hist, g


def centered_basis_limit(n, k, requested):
    """A centered n-sample basis lies in the (n - 1)-dimensional zero-mean subspace."""
    limit = min(n - 1, requested)
    if not 1 <= k <= limit:
        raise ValueError(f"Centered Lanczos can use at most {limit} steps in this run for {k} requested components")
    return limit


def lanczos_host(op, k, m_max, tol=1e-6, reorth=1, check=8, seed=2024, f32ops=True, ref=None, log=print,
                 start=None, check_basis=True):
    """Lanczos for the top k of P K P as the wafer runs it (dld_lanczos): q_1 = P x0 / ||P x0||; per step
    y = K q_j, g = [Sum y, y . q_1 .. y . q_j, Sum y^2] (one all-reduce), w = y - mean - Sum_i (y . q_i) q_i,
    beta_j = ||w|| by Pythagoras, q_{j+1} = w / beta_j, alpha_j = y . q_j (= the step's Rayleigh quotient).
    reorth = 2 repeats the projection once more on w (CGS2); 6 = the kernel's (pca_lo): the first projection on
    q_{j-1}, q_j only, the second on every q_i; 3 / 4 / 5: one-reduce variants (lagged norm; DCGS2 with / without
    the T c correction). Every `check` steps: the Ritz values of the tridiagonal
    T_j and the residual estimates |beta_j s_{j,i}| / theta_i of the top k; stop when all are <= tol.
    f32ops: vectors and dot products in float32 (the operator itself in float64, rounded to float32).
    Returns dict(steps, theta, V (Ritz vectors, n x k), est, alpha, beta)."""
    n = op.n
    m_max = centered_basis_limit(n, k, m_max)
    dt = np.float32 if f32ops else np.float64
    x = np.random.default_rng(seed).standard_normal(n).astype(dt) if start is None else np.asarray(start, dtype=dt)
    if x.shape != (n,):
        raise ValueError("starting vector must have one entry per sample")
    x = x - dt(x.mean())
    x = (x / dt(np.linalg.norm(x))).astype(dt)
    Q = np.zeros((m_max + 1, n), dtype=dt)
    Q[0] = x

    def orth_error(j):
        if check_basis:
            basis = np.asarray(Q[:j], dtype=np.float64)
            return float(np.abs(basis @ basis.T - np.eye(j)).max())
        return None

    al, be = [], []
    est = np.full(k, np.inf)
    j = 0
    if reorth in (4, 5):
        # one all-reduce per step with the re-orthogonalization delayed by one step (DCGS2 style): the solve runs on
        # u = w_j as the first projection left it; one reduce gives c = Q^T u, u.u, d = Q^T z, u.z (z = K u); then
        # q_j = (u - Q c - mean) / beta, K q_j = (z - Y c) / beta (Y: K q_i stored), Q^T K q_j = (d - T c) / beta
        # (T for Q^T Y: c is rounding-level), alpha = (u.z - 2 c.d + c.T c) / beta^2, w_{j+1} = K q_j - Q h - alpha q_j
        Y = np.zeros_like(Q)
        u = Q[0].copy()
        while j < m_max:
            z = op(u.astype(np.float64)).astype(dt)
            c = (Q[:j] @ u).astype(dt) if j > 0 else np.zeros(0, dt)
            nu, su = dt(u @ u), dt(u.sum(dtype=dt))
            d = (Q[:j] @ z).astype(dt) if j > 0 else np.zeros(0, dt)
            e = dt(u @ z)
            mu = dt(su / dt(n))
            b2 = nu - dt(c @ c) - su * mu
            bp = dt(np.sqrt(max(float(b2), 0.0)))
            qj = ((u - (c @ Q[:j] if j > 0 else 0) - mu) / bp).astype(dt)
            if j > 0:
                Tm = np.diag(al) + np.diag(be, 1) + np.diag(be, -1) if len(be) == j - 1 else None
                Tc = (Tm @ c).astype(dt) if reorth == 4 else np.zeros(j, dt)   # 5: without the T c correction
                be.append(float(bp))
                Tm2 = np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1)
            else:
                Tc = np.zeros(0, dt)
            yj = ((z - (c @ Y[:j] if j > 0 else 0)) / bp).astype(dt)
            h = ((d - Tc) / bp).astype(dt) if j > 0 else np.zeros(0, dt)
            a_ = dt((e - dt(2) * dt(c @ d) + dt(c @ Tc)) / (bp * bp)) if j > 0 else dt(e / (bp * bp))
            Q[j], Y[j] = qj, yj
            al.append(float(a_))
            my = dt(yj.sum(dtype=dt) / dt(n))
            u = (yj - my - (h @ Q[:j] if j > 0 else 0) - a_ * qj).astype(dt)
            j += 1
            if j >= k and j % check == 0:
                bl = float(np.sqrt(float(u @ u)))
                T = np.diag(al) + np.diag(be, 1) + np.diag(be, -1)
                th, S = np.linalg.eigh(T)
                o = np.argsort(th)[::-1][:k]
                est = np.abs(bl * S[-1, o]) / np.abs(th[o])
                if ref is not None and log:
                    lr = np.abs(th[o] - ref[:k]) / ref[:k]
                    log(f"  dcgs2 j={j}: est max {est.max():.2e}, lam err max {lr.max():.2e}")
                if est.max() <= tol:
                    break
        T = np.diag(al) + np.diag(be, 1) + np.diag(be, -1)
        th, S = np.linalg.eigh(T)
        o = np.argsort(th)[::-1][:k]
        V = (S[:, o].T.astype(np.float64) @ Q[:j].astype(np.float64)).T
        return dict(steps=j, theta=th[o], V=V, est=est, alpha=np.array(al), beta=np.array(be),
                    orth=orth_error(j))
    if reorth == 3:
        # one all-reduce per step (the kernel's dld_lanczos1): the step's input is w_j NOT normalized; the reduce
        # gives Sum x x = ||w_j||^2 exactly (beta_{j-1}), Sum x y (alpha = Sum x y / Sum x x) and y . q_i (i < j);
        # q_j = w_j / beta, y / beta = K q_j, w_{j+1} = y / beta - mean - Sum (y . q_i / beta) q_i - alpha q_j
        wcur = Q[0].copy()
        while j < m_max:
            y = op(wcur.astype(np.float64)).astype(dt)
            xx = dt(wcur @ wcur)
            xy = dt(wcur @ y)
            bprev = dt(np.sqrt(xx))
            if j > 0:
                be.append(float(bprev))
            Q[j] = (wcur / bprev).astype(dt)
            yq = (y / bprev).astype(dt)
            h = (Q[:j] @ yq).astype(dt) if j > 0 else np.zeros(0, dt)
            a_ = dt(xy / xx)
            mean = dt(yq.sum(dtype=dt) / dt(n))
            wcur = (yq - mean - (h @ Q[:j] if j > 0 else 0) - a_ * Q[j]).astype(dt)
            al.append(float(a_))
            j += 1
            if j >= k and j % check == 0 and len(be) == j - 1:
                bl = float(np.sqrt(float(wcur @ wcur)))           # the host's estimate uses the next reduce's norm
                T = np.diag(al) + np.diag(be, 1) + np.diag(be, -1)
                th, S = np.linalg.eigh(T)
                o = np.argsort(th)[::-1][:k]
                est = np.abs(bl * S[-1, o]) / np.abs(th[o])
                if ref is not None and log:
                    lr = np.abs(th[o] - ref[:k]) / ref[:k]
                    log(f"  lanczos1 j={j}: est max {est.max():.2e}, lam err max {lr.max():.2e}")
                if est.max() <= tol:
                    break
        be.append(float(np.sqrt(float(wcur @ wcur))))
        T = np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1)
        th, S = np.linalg.eigh(T)
        o = np.argsort(th)[::-1][:k]
        V = (S[:, o].T.astype(np.float64) @ Q[:j].astype(np.float64)).T
        return dict(steps=j, theta=th[o], V=V, est=est, alpha=np.array(al), beta=np.array(be),
                    orth=orth_error(j))
    while j < m_max:
        y = op(Q[j].astype(np.float64)).astype(dt)
        lo = max(0, j - 1) if reorth == 6 else 0     # 6: the first projection only on q_{j-1}, q_j (3-term), then full
        h = np.zeros(j + 1, dt)
        h[lo:] = (Q[lo:j + 1] @ y).astype(dt)
        mean = dt(y.sum(dtype=dt) / dt(n))
        w = (y - mean - h[lo:] @ Q[lo:j + 1]).astype(dt)
        nrm2 = dt(y @ y) - dt(y.sum(dtype=dt)) * mean - dt(h @ h)
        if reorth in (2, 6):                              # the kernel's all-reduce B: Pythagoras on w (safe: tiny removal)
            h2 = (Q[:j + 1] @ w).astype(dt)
            sw = dt(w.sum(dtype=dt))
            mw = dt(sw / dt(n))
            nrm2 = dt(w @ w) - sw * mw - dt(h2 @ h2)
            w = (w - mw - h2 @ Q[:j + 1]).astype(dt)
            h = h + h2
        b = float(np.sqrt(max(float(nrm2), 0.0)))
        al.append(float(h[j]))
        be.append(b)
        j += 1
        Q[j] = (w / dt(b)).astype(dt) if b > 0 else 0
        if j >= k and (j % check == 0 or j == m_max):
            T = np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1)
            th, S = np.linalg.eigh(T)
            o = np.argsort(th)[::-1][:k]
            est = np.abs(be[-1] * S[-1, o]) / np.abs(th[o])
            if ref is not None and log:
                lr = np.abs(th[o] - ref[:k]) / ref[:k]
                log(f"  lanczos j={j}: est max {est.max():.2e}, lam err max {lr.max():.2e}")
            if est.max() <= tol:
                break
    T = np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1)
    th, S = np.linalg.eigh(T)
    o = np.argsort(th)[::-1][:k]
    V = (S[:, o].T.astype(np.float64) @ Q[:j].astype(np.float64)).T
    return dict(steps=j, theta=th[o], V=V, est=np.abs(be[-1] * S[-1, o]) / np.abs(th[o]), alpha=np.array(al),
                beta=np.array(be), orth=orth_error(j))


def emulate_lanczos_step(S, G, own, xw, yw, pcs, nf, inv_n):
    """One dld_lanczos step after its solve (kernel order): all-reduce A on y -> alpha, w (not normalized);
    all-reduce B on w -> q_next = normalized remainder. Returns (q_next words, hist (4, n): alpha + the second pass's
    coefficient on q_j, beta, that coefficient, Sum w^2)."""
    lo = nf - 2 if nf > 2 else 0                     # all-reduce A: q_{j-1}, q_j only (the kernel's pca_lo)
    w, hA, _gA = emulate_step(S, G, own, xw, yw, pcs[lo:], nf - lo, inv_n, nonorm=True)
    q, hB, gB = emulate_step(S, G, own, w, None, pcs, nf, inv_n, src_x=True)
    c2 = gB[nf]
    hist = np.stack([(hA[0] + c2).astype(f32), hB[1], c2, gB[1 + nf]]).astype(f32)
    return q, hist


def own_words(pl):
    """Samples per plan PE (= outputs homed there, words 0 .. own - 1 of x_local and y_local with same homes)."""
    return np.bincount(np.asarray(pl.y_pe, dtype=np.int64), minlength=pl.n_pes)


def check_paired(pl, io):
    """Same homes as the kernel's PCA needs them: on every PE, input word j and output word j are one sample, and the
    PE's words are 0 .. own - 1 on both sides. Returns the sample order (x_rows) and its output rows."""
    K = pl.K
    xr = np.asarray(io.x_rows, dtype=np.int64)
    xpe, xidx = np.asarray(pl.x_pe)[xr], np.asarray(pl.x_idx)[xr]
    ysel = np.asarray(pl.y_sel, dtype=np.int64)
    ypos = np.full(K, -1, dtype=np.int64)
    ypos[ysel] = np.arange(len(ysel))
    yi = ypos[K - 1 - xr]
    assert (yi >= 0).all(), "a sample without an output row (not a fused system?)"
    ype, yidx = np.asarray(pl.y_pe)[yi], np.asarray(pl.y_local_idx)[yi]
    assert (xpe == ype).all() and (xidx == yidx).all(), "same homes: input and output of a sample differ in PE or word"
    own = own_words(pl)
    assert (xidx < own[xpe]).all(), "a sample word past the PE's count"
    assert (np.bincount(xpe, minlength=pl.n_pes) == own).all(), "inputs and outputs per PE differ"
    return xr, K - 1 - xr


# ------------------------------------------------------------------------------------------------
# command line
# ------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("weights", help="standardized weights per UP row")
    w.add_argument("--file", required=True)
    w.add_argument("--cutoffs", required=True)
    w.add_argument("--outputs", required=True)
    w.add_argument("--counts", required=True, help="mutations per UP row (the --fused-scale of the count builds)")
    w.add_argument("--out", required=True)
    r = sub.add_parser("ref", help="float64 top-k of P K P: the matrix of a build (artifact_path.json) or given here")
    r.add_argument("--build", default=None)
    r.add_argument("--file"); r.add_argument("--cutoffs"); r.add_argument("--outputs")
    r.add_argument("--weights", default=None, help="the --fused-scale of the build (npy per UP row)")
    r.add_argument("--mirror", action="store_true", help="the operator from the UP system alone (MirrorOp: UP, D, "
                   "the transpose), as compile_dld.py --mirror builds it: no 2K system in memory")
    r.add_argument("--k", type=int, default=30)
    r.add_argument("--tol", type=float, default=1e-10)
    r.add_argument("--seed", type=int, default=0, help="seed for the centered starting vector")
    r.add_argument("--fp64-operator", choices=("auto", "scipy"), default="scipy",
                   help="SciPy for sequential eigensolves, auto for compact unit-edge storage when supported")
    r.add_argument("--solver", choices=("arpack", "wafer-lanczos"), default="arpack",
                   help="FP64 ARPACK or FP64 Lanczos with the wafer recurrence and stopping checks")
    r.add_argument("--check-steps", type=int, default=32, help="steps between wafer-lanczos convergence checks")
    r.add_argument("--out", required=True)
    a = ap.parse_args()
    from dld_matrix import build_system
    t0 = time.perf_counter()
    if a.cmd == "weights":
        base = dict(preset=None, K=None, levels=None, leaves=None, b1=28.0, file=a.file, cutoffs=a.cutoffs, seed=0,
                    val_seed=None, general=None, contract=False, outputs=a.outputs, val_lo=0.5, val_hi=1.5,
                    diag_lo=1.0, diag_hi=2.0)
        s = build_system(base)
        wv, info = std_weights(s, np.load(a.counts))
        np.save(a.out, wv)
        print(f"std weights: {info}; sum {wv.sum():.6e}, max {wv.max():.4e} -> {a.out} ({time.perf_counter()-t0:.1f} s)")
        return
    if a.build:
        with open(os.path.join(a.build, "artifact_path.json"), encoding="utf-8") as f:
            metadata = json.load(f)
            mcfg = dict(metadata["matrix"])
    else:
        mcfg = dict(preset=None, K=None, levels=None, leaves=None, b1=28.0, file=a.file, cutoffs=a.cutoffs, seed=0,
                    val_seed=None, general=None, contract=False, outputs=a.outputs, val_lo=0.5, val_hi=1.5,
                    diag_lo=1.0, diag_hi=2.0, down=False, fused=True, fused_scale=a.weights)
    if a.mirror:
        from dld_matrix import fused_scale_values
        scale = mcfg.get("fused_scale")
        mcfg = dict(mcfg, fused=False)
        sysd = build_system(mcfg)
        xr = np.flatnonzero(np.diff(sysd["N"].indptr) == 0)          # the samples (rows without inputs)
        yr = sysd.get("y_rows")
        mut = np.arange(sysd["K"]) if yr is None else np.flatnonzero(np.asarray(yr, dtype=bool))
        op = make_mirror_op(sysd["N"], sysd["height"], xr, mut, fused_scale_values(sysd["K"], scale), a.fp64_operator)
        sysd.pop("N", None)
    else:
        assert mcfg.get("fused"), "ref: a --fused system"
        sysd = build_system(mcfg)
        xr = np.flatnonzero(np.asarray(sysd["b_rows"], dtype=bool))      # = the plan's src_rows = DevIO.x_rows
        op = FusedOp(sysd["N"], sysd["height"], xr)
    print(f"PCA_FP64_OPERATOR {type(op).__name__}", flush=True)
    t1 = time.perf_counter()
    if a.solver == "wafer-lanczos":
        if not a.build or not (1 <= a.check_steps <= 32):
            ap.error("wafer-lanczos requires a PCA build and 1..32 steps per check")
        mmax = int(metadata["params"]["NPC"]) - 1
        start = np.random.default_rng(a.seed).standard_normal(op.n).astype(np.float32)
        result = lanczos_host(op, a.k, mmax, tol=a.tol, reorth=6, check=a.check_steps,
                              start=start, f32ops=False, check_basis=False)
        if not np.all(result["est"] <= a.tol):
            raise ValueError("wafer-style Lanczos exhausted the basis before reaching the requested tolerance")
        lam, vec = result["theta"], result["V"]
    else:
        lam, vec = reference(op, a.k, tol=a.tol, seed=a.seed)
    t2 = time.perf_counter()
    solve_calls = op.calls
    res = [float(np.linalg.norm(av - lam[j] * vec[:, j]) / lam[j])
           for j, av in enumerate(centered_products(op, vec.T))]
    t3 = time.perf_counter()
    np.savez(a.out, lam=lam, vec=vec.astype(np.float64), x_rows=xr, resid=np.array(res), K=op.K, n=op.n)
    write_s = time.perf_counter() - t3
    if a.solver == "wafer-lanczos":
        print(f"CPU_LANCZOS,steps={result['steps']},check_steps={a.check_steps},basis_cap={mmax},"
              f"max_est={max(result['est']):.9e},start_sha256={hashlib.sha256(start).hexdigest()}")
    print(f"PCA_CPU_REFERENCE,samples={op.n},npc={a.k},tol={a.tol:g},seed={a.seed},solve_calls={solve_calls},"
          f"verify_calls={op.calls - solve_calls},setup_s={t1-t0:.6f},solve_s={t2-t1:.6f},"
          f"verify_s={t3-t2:.6f},write_s={write_s:.6f},max_resid={max(res):.3e}")
    print(f"reference: n={op.n:,} samples, k={a.k}: {solve_calls} applications in {t2-t1:.1f} s (setup {t1-t0:.1f} s); "
          f"lambda {lam[0]:.6e} .. {lam[-1]:.6e}; max residual {max(res):.1e} -> {a.out}")
    print("  lambda: " + " ".join(f"{v:.5e}" for v in lam))
    print("  ratios lambda_{j+1} / lambda_j: " + " ".join(f"{lam[j + 1] / lam[j]:.4f}" for j in range(len(lam) - 1)))


if __name__ == "__main__":
    main()
