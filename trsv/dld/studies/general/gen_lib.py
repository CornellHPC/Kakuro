"""gen_lib.py — shared pieces of the "beyond GRGs" host study (trsv/dld/studies/general/). Host only, new files only.

A general lower-triangular factor L (nonzero diagonal, rows in any topological order) becomes the system the DLD
planner, the lane model and the bound tool already read from disk (the GRG file form, values kept):

    N = -D^-1 (L - D)   strictly lower, float64,   rows permuted into level order (stable by height),
    <prefix>_A.npz + <prefix>_cutoffs.npy          (+ _d.npy = diag(L) and _perm.npy, new -> old, both in the new order)

so   L x = b   <=>   x' = (I - N') ^-1 (D^-1 b)'   with ' = the permutation; d = 1 for the device, the host prescales b.
dld_matrix._grg_structure keeps a file's values and _build_system marks the system valued when any value is not 1, so
compile_dld.py --file <prefix>_A.npz --cutoffs <prefix>_cutoffs.npy takes the file as it is (kind "grg with path
counts", VALUED = 1).
"""
import os
import sys
import threading
import time

import numpy as np
import scipy.sparse as sp

_HERE = os.path.dirname(os.path.abspath(__file__))
DLD = os.path.dirname(os.path.dirname(_HERE))                  # trsv/dld
for _p in (os.path.dirname(DLD), DLD):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from trsv_gen import heights_from_adjacency                    # noqa: E402

WORK = os.environ.get("GEN_WORK", os.path.join(os.environ.get("WORK", os.path.expanduser("~/kakuro/work")), "gen"))
SS = os.environ.get("GEN_SS", os.path.join(os.environ.get("DATA", os.path.expanduser("~/kakuro/data")), "ss"))
SS_NAMES = ("parabolic_fem", "apache2", "ecology2", "thermal2", "G3_circuit")
T0 = time.perf_counter()


def log(msg):
    print(f"[{time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


def rss_gb():
    """Memory of this process in GB. On macOS the physical footprint (resident + compressed + swapped: with other
    jobs on the machine the kernel compresses pages at once and the resident size reads far too low; seen 0.5 GB
    resident for a 3.9 GB footprint); elsewhere the resident size."""
    if sys.platform == "darwin":
        try:
            import ctypes
            buf = (ctypes.c_uint64 * 64)()                        # rusage_info_v2: uuid[16], then u64 fields;
            if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 2, ctypes.byref(buf)) == 0:
                return buf[2 + 7] / 2**30                         # ri_phys_footprint is the 8th of them
        except OSError:
            pass
    import psutil
    return psutil.Process().memory_info().rss / 2**30


def watchdog(limit_gb=12.0, period=0.25):
    """End this process (exit code 97) when its memory (rss_gb: the footprint on macOS) passes limit_gb: the Mac
    has 18 GB and is shared."""
    def loop():
        while True:
            r = rss_gb()
            if r > limit_gb:
                sys.stderr.write(f"\nMEMORY_STOP: footprint {r:.1f} GB > {limit_gb:.1f} GB, step stopped\n")
                sys.stderr.flush()
                os._exit(97)
            time.sleep(period)
    threading.Thread(target=loop, daemon=True).start()


# ------------------------------------------------------------------------------------------------
# factors
# ------------------------------------------------------------------------------------------------
def ldl0(A):
    """Root-free incomplete Cholesky with no fill, = ILU(0) of a symmetric matrix: unit lower Lu and D on the pattern
    of tril(A) (every stored entry of tril(A) kept, explicit zeros too) with (Lu D Lu^T)[i, j] = A[i, j] on that
    pattern. Row by row (up-looking); plain Python on lists: a few entries per row.
    Returns (T pattern CSR with data = Lu, diagonal slot = 1; D)."""
    T = sp.tril(sp.csr_matrix(A), format="csr")
    T.sort_indices()
    n = T.shape[0]
    ptr, idx, val = T.indptr.tolist(), T.indices.tolist(), T.data.tolist()
    lu = [0.0] * len(val)
    D = [0.0] * n
    for i in range(n):
        a, b = ptr[i], ptr[i + 1]
        if b == a or idx[b - 1] != i:
            raise ValueError(f"row {i}: no diagonal entry")
        w = {}                                        # k -> Lu[i, k] * D[k]
        for p in range(a, b - 1):
            j = idx[p]
            s = val[p]
            for q in range(ptr[j], ptr[j + 1] - 1):   # k < j in pattern(i) & pattern(j)
                t = w.get(idx[q])
                if t is not None:
                    s -= t * lu[q]
            w[j] = s
            lu[p] = s / D[j]
        dd = val[b - 1]
        for p in range(a, b - 1):
            dd -= w[idx[p]] * lu[p]
        if dd == 0.0:
            raise ZeroDivisionError(f"zero pivot at row {i}")
        D[i] = dd
        lu[b - 1] = 1.0
    Lu = sp.csr_matrix((np.array(lu), T.indices.copy(), T.indptr.copy()), shape=T.shape)
    return Lu, np.array(D)


def ic0_or_ilu0(A):
    """(L, kind, info): IC(0) (L L^T = A on the pattern, diag sqrt(D)) when every pivot of the root-free form is
    positive, else the unit lower L of ILU(0) (L (D L^T) = A on the pattern; the pattern is the same)."""
    Lu, D = ldl0(A)
    T = sp.tril(sp.csr_matrix(A), format="csr")
    T.sort_indices()
    assert Lu.nnz == T.nnz and np.array_equal(Lu.indices, T.indices) and np.array_equal(Lu.indptr, T.indptr)
    # the defining property, on the pattern of tril(A): (Lu D Lu^T - A)[i, j] = 0
    P = T.copy()
    P.data = np.ones(P.nnz)
    M = (Lu @ sp.diags(D) @ Lu.T).tocsr()
    R = (M.multiply(P) - T).tocsr()
    res = float(np.abs(R.data).max()) / float(np.abs(T.data).max()) if R.nnz else 0.0
    del M, R, P
    npos = int((D <= 0).sum())
    info = dict(ic0_nnz_L=int(Lu.nnz), ic0_nnz_tril_A=int(T.nnz), pattern_residual=res, nonpositive_pivots=npos,
                explicit_zero_values=int((Lu.data == 0).sum()))
    if npos == 0:
        s = np.sqrt(D)
        L = Lu.copy()
        L.data = L.data * s[L.indices]                # column j scaled by sqrt(D_j); the diagonal becomes sqrt(D_i)
        return L, "IC(0)", info
    return Lu, "ILU(0) (IC(0) breaks down: unit lower L of the no-fill LDL^T)", info


def greedy_colors(A):
    """Greedy colouring of the graph of a symmetric A in the given order (smallest colour no neighbour has)."""
    A = sp.csr_matrix(A)
    n = A.shape[0]
    ptr, idx = A.indptr.tolist(), A.indices.tolist()
    col = [-1] * n
    for i in range(n):
        used = {col[j] for j in idx[ptr[i]:ptr[i + 1]] if j != i}
        c = 0
        while c in used:
            c += 1
        col[i] = c
    return np.array(col, dtype=np.int64)


def multicolor(A):
    """P A P^T with the rows in (colour, index) order: a colour is an independent set, so the no-fill factor of the
    reordered matrix has as many levels as colours (the usual reordering for a parallel IC(0) / ILU(0) solve; it is
    a different preconditioner from the natural order's, usually a weaker one). Returns (A', order new -> old, nc)."""
    col = greedy_colors(A)
    order = np.lexsort((np.arange(len(col)), col))
    Ap = sp.csr_matrix(A)[order][:, order].tocsr()
    Ap.sort_indices()
    return Ap, order, int(col.max()) + 1


def lap2d(n, seed=0):
    from dld_matrix import _lap2d_factor
    return _lap2d_factor(n, seed)


# ------------------------------------------------------------------------------------------------
# the system and its file form
# ------------------------------------------------------------------------------------------------
def system_from_L(L):
    """N = -D^-1 (L - D) on L's strictly lower pattern (nothing dropped), d = diag(L), height."""
    L = sp.csr_matrix(L)
    L.sort_indices()
    d = L.diagonal().astype(np.float64)
    assert np.all(d != 0), "zero on the diagonal"
    N = sp.tril(L, k=-1, format="csr")
    N.sort_indices()
    assert N.nnz + L.shape[0] == L.nnz, "L is not lower triangular with a full diagonal"
    N.data = -N.data / np.repeat(d, np.diff(N.indptr))
    height = heights_from_adjacency(N).astype(np.int64)
    return N, d, height


def level_ordered(N, d, height):
    """Rows in (height, index) order: still strictly lower (an edge goes to a larger height). perm[new] = old."""
    perm = np.argsort(height, kind="stable")
    hs = height[perm]
    cut = np.searchsorted(hs, np.arange(int(hs.max()) + 2), side="left").astype(np.int64)
    Np = sp.csr_matrix(N)[perm][:, perm].tocsr()
    Np.sort_indices()
    coo = Np.tocoo()
    assert (coo.row > coo.col).all(), "not strictly lower after the level order"
    return Np, d[perm], cut, perm


def stats(N, height):
    K = N.shape[0]
    lv = np.bincount(height)
    ind = np.diff(N.indptr)
    outd = np.bincount(N.indices, minlength=K)
    return dict(rows=int(K), nnz_L=int(N.nnz + K), nnz_off=int(N.nnz), levels=int(len(lv)),
                rows_per_level_max=int(lv.max()), rows_per_level_mean=float(K / len(lv)),
                rows_per_level_median=float(np.median(lv)), levels_below_755_rows=int((lv < 755).sum()),
                in_degree_max=int(ind.max()), in_degree_mean=float(N.nnz / K), out_degree_max=int(outd.max()))


def prefix(name):
    return os.path.join(WORK, name.replace(":", "_"))


def wafer_rhs(pfx, K, rhs="wafer"):
    """The right-hand side of one solve L x = b of a general factor, in L's ORIGINAL order (float64), and the
    level-ordered float32 vector the wafer receives, bt = (b[perm] / d).astype(float32).
      rhs="wafer" (one vector on every side): the wafer's own vector. run_dld_test.py on
        <pfx>_A.npz draws default_rng(1) (matrix seed 0 + 1), bt = U(0,1) times a sign per row (a valued system),
        float32, on every row, in level order, and does not divide (the file is prescaled: d = 1 on the wafer). The
        wafer solves (I - N) y = bt; L = D (I - N) after perm[new] = old, so x solves L x = b with b[perm] = d * bt
        and x[perm] = y. The CPU / GPU float32 runs cast b: one rounding from the wafer's bt.
      rhs="seed3": the vector of the earlier CPU / GPU baselines, default_rng(3) in the original order (NOT the
        wafer's); kept to reproduce those numbers.
    Same code inline in base_pm.py (it runs alone on Perlmutter)."""
    perm = np.load(pfx + "_perm.npy")
    d = np.load(pfx + "_d.npy")
    if rhs == "wafer":
        rng = np.random.default_rng(1)
        bw = rng.random(K)
        bw = bw * np.where(rng.random(K) < 0.5, -1.0, 1.0)
        bt = bw.astype(np.float32)
        b = np.empty(K)
        b[perm] = d * bt.astype(np.float64)
    elif rhs == "seed3":
        rng = np.random.default_rng(3)
        b = rng.random(K) * np.where(rng.random(K) < 0.5, -1.0, 1.0)
        bt = (b[perm] / d).astype(np.float32)
    else:
        raise ValueError(rhs)
    return b, bt


def load_system(name):
    """The saved level-ordered system: (N float64 CSR, height, cut, d)."""
    p = prefix(name)
    N = sp.load_npz(p + "_A.npz").tocsr()
    cut = np.load(p + "_cutoffs.npy").astype(np.int64)
    height = np.repeat(np.arange(len(cut) - 1, dtype=np.int64), np.diff(cut))
    return N, height, cut, np.load(p + "_d.npy")
