"""
dld_matrix.py — the linear systems the DLD solver is tested on, built deterministically from a
config dict (compile side and worker build the identical system; nothing extra is staged).

Every system is  L x = b,  L lower triangular with a nonzero diagonal, rows in a topological order
(L[i, j] != 0 only for j <= i). The solver works on the prescaled form (docs/design/solver.md §2.1)
    x = (I - N)^{-1} b~,   N = -D^{-1} (L - D)  (strictly lower),   b~ = D^{-1} b,
so the device only ever sees N and b~; D^{-1} b is applied on the host before the upload.

The PCA records (experiments/io_eval/results/pca-fp64-*.jsonl) give the sha256 of the copy that ran,
d6697fb2b0bff200fe7c1b101cb240f4d079c379c67f34fd818e4099467c5f75; this copy differs from it only in comments.

Sources (cfg keys):
  GRG structure (binary adjacency A of trsv/, same generator / file and seed, so the structure is
  identical to the trsv/ v1 runs):  preset | K, levels, leaves, b1 | file, cutoffs ; seed
    val_seed = None   -> the GRG solve itself: D = I, N = A (binary, values 1)
    val_seed = s      -> a non-binary system on the same structure: L = D - W with
                         W[i, j] = ±U(val_lo, val_hi) (random sign) on A's nonzeros and
                         D[i, i] = ±U(diag_lo, diag_hi); values drawn in CSR order of the level-ordered A
  general = "lap2d:<n>[:<seed>]"  -> a general sparse factor, not a GRG: L = U^T from scipy's
                         SuperLU factorization (COLAMD) of a randomly weighted, diagonally dominant
                         5-point operator on an n x n grid (deep DAG with fill, non-unit diagonal,
                         signed values); val_seed is ignored.
  contract = True        -> binary GRG with b = 0 on every row that has inputs (b = S^T w puts values only on
                         the sample rows): a row with exactly one input is an alias of that input (x_i = x_j
                         exactly), so it is removed and its consumers read x_j. No fill, no extra work;
                         x at a removed row is recovered on the host through `alias`. chr1: 32.95 M -> 30.73 M
                         rows, 63 -> 28 heights.

build_system(cfg) -> dict(N (CSR float64, strictly lower), d (diag of L, float64), height (int64),
                          cut (level cutoffs if rows are level-contiguous, else None), valued (bool),
                          kind (str), K, nnz; with contract also alias (full row -> kept row), K_full,
                          keep (kept full-row ids))
"""
import ctypes
import os
import sys

import numpy as np
import scipy.sparse as sp

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE)):           # trsv/ (local runs); the worker stages flat
    if _p not in sys.path:
        sys.path.insert(0, _p)

from trsv_gen import heights_from_adjacency            # noqa: E402

DEFAULT_VALS = dict(val_lo=0.5, val_hi=1.5, diag_lo=1.0, diag_hi=2.0)


def matrix_cfg(args):
    """Config dict from argparse args (add_matrix_args)."""
    c = dict(preset=args.preset, K=args.K, levels=args.levels, leaves=args.leaves, b1=args.b1,
             file=args.file, cutoffs=args.cutoffs, seed=args.seed, val_seed=args.val_seed,
             general=args.general, contract=bool(getattr(args, "contract", False)),
             outputs=getattr(args, "outputs", None), down=bool(getattr(args, "down", False)),
             fused=bool(getattr(args, "fused", False)), fused_scale=getattr(args, "fused_scale", None))
    c.update(DEFAULT_VALS)
    return c


def add_matrix_args(ap):
    ap.add_argument("--preset", default=None, choices=["tiny", "small", "medium", "large", "chr21"])
    ap.add_argument("--K", type=int, default=None, help="approx node count (custom synthetic GRG)")
    ap.add_argument("--levels", type=int, default=14, help="levels for --K synthetic")
    ap.add_argument("--leaves", type=int, default=None, help="leaf count for --K synthetic")
    ap.add_argument("--b1", type=float, default=28.0)
    ap.add_argument("--file", default=None, help="GRG adjacency .npz (scipy sparse)")
    ap.add_argument("--cutoffs", default=None, help=".npy level cutoffs matching --file order")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-seed", type=int, default=None,
                    help="non-binary system on the GRG structure: L = D - W, W = ±U(0.5,1.5), D = ±U(1,2)")
    ap.add_argument("--general", default=None, help="general sparse factor instead of a GRG, e.g. lap2d:300")
    ap.add_argument("--contract", action="store_true",
                    help="binary GRG, b only on rows without inputs: remove one-input rows (exact aliases)")
    ap.add_argument("--outputs", default=None,
                    help=".npy of the rows whose x goes back to the host, in the file's numbering (default all rows)")
    ap.add_argument("--down", action="store_true",
                    help="DOWN (G v) instead of UP: N = A^T in reversed row order, b only on UP's output rows "
                         "(mutation nodes, --outputs), outputs = UP's rows without inputs (samples)")
    ap.add_argument("--fused", action="store_true",
                    help="UP -> scale -> DOWN as ONE triangular system of 2K rows (z = G D G^T w in one launch): rows "
                         "0..K-1 are the UP solve, rows K..2K-1 the DOWN solve (A^T reversed), and every output row "
                         "of UP (mutation node, --outputs) feeds its DOWN row through one entry D_i. b only on UP's "
                         "rows without inputs (samples), outputs = DOWN's sample rows: the mutation vector stays on "
                         "the wafer")
    ap.add_argument("--fused-scale", default=None,
                    help="--fused: the weight of each mutation NODE between the two solves. Default all ones (binary "
                         "tables; that is the sum over nodes, not G G^T w: a node carries one or more mutations). "
                         "A .npy = one weight per row of the file's numbering: the number of mutations on the node "
                         "for G G^T w, the sum of D_m over them for G D G^T w. An integer = seed of random weights "
                         "in U(0.5, 1.5); counts:<seed> = 1 for three rows in four, else 2..6. Weights other than 1 "
                         "need values: the valued tables, or --valp 1 (values only where they are not 1)")


def _check_sorted_lower(A):
    """A sorted CSR row is strictly lower if its largest column is below its row."""
    block_rows = 1 << 18
    for first in range(0, A.shape[0], block_rows):
        ptr = A.indptr[first:first + block_rows + 1]
        occupied = np.flatnonzero(ptr[1:] != ptr[:-1])
        low = A.indices[ptr[occupied]]
        high = A.indices[ptr[occupied + 1] - 1]
        if (low < 0).any() or (high >= A.shape[1]).any():
            raise ValueError("CSR column index outside matrix")
        if (high >= first + occupied).any():
            raise AssertionError("file matrix is not strictly lower triangular")


def _grg_structure(cfg):
    """Binary level-ordered adjacency + cutoffs, built exactly as trsv/compile_trsv.build_matrix (which forces every
    value to 1). A level-ordered file keeps its values: grg_reduce.py can leave path counts > 1 on some edges."""
    if cfg.get("file") and cfg.get("cutoffs"):
        A = sp.load_npz(cfg["file"]).tocsr()
        # Widen before summing duplicate edges. The loaded CSR owns its indices.
        A.data = A.data.astype(np.float64, copy=False)
        A.sum_duplicates()
        A.sort_indices()
        _check_sorted_lower(A)
        return A, np.load(cfg["cutoffs"]).astype(np.int64)
    from compile_trsv import build_matrix
    A, cut = build_matrix(cfg)
    A = sp.csr_matrix(A)
    A.sum_duplicates()
    A.sort_indices()
    return A, np.asarray(cut, dtype=np.int64)


def _lap2d_factor(n, seed):
    """U^T of SuperLU(COLAMD) of a randomly weighted 5-point operator: lower triangular, non-unit diagonal."""
    import scipy.sparse.linalg as spla
    rng = np.random.default_rng(seed)
    m = n * n
    idx = np.arange(m).reshape(n, n)
    rows, cols = [], []
    for a, b in ((idx[:, :-1], idx[:, 1:]), (idx[:-1, :], idx[1:, :])):
        rows.append(a.ravel()); cols.append(b.ravel())
    r = np.concatenate(rows); c = np.concatenate(cols)
    w = -rng.uniform(0.5, 1.5, len(r))
    Aoff = sp.coo_matrix((w, (r, c)), shape=(m, m))
    Aoff = Aoff + Aoff.T
    diag = np.asarray(abs(Aoff).sum(axis=1)).ravel() * rng.uniform(1.05, 1.5, m)
    A = (Aoff + sp.diags(diag)).tocsc()
    lu = spla.splu(A, permc_spec="COLAMD", diag_pivot_thresh=0.0,
                   options=dict(SymmetricMode=True))
    L = sp.csr_matrix(lu.U.T)                      # lower triangular, diag = pivots
    L.sum_duplicates(); L.sort_indices()
    L.eliminate_zeros()
    return L


def contract_aliases(A):
    """Binary A, b = 0 on rows with inputs: remove rows with exactly one input. Returns (A', alias, keep):
    A' on the kept rows (same relative order, so still topological), alias[i] = kept index whose x equals x_i."""
    A = sp.csr_matrix(A)
    K = A.shape[0]
    ind = np.diff(A.indptr)
    one = ind == 1
    root = np.arange(K, dtype=np.int64)
    root[one] = A.indices[A.indptr[:-1][one]]
    while True:                                         # chains of one-input rows
        nxt = root[root]
        if np.array_equal(nxt, root):
            break
        root = nxt
    keep = np.flatnonzero(~one)
    newid = np.full(K, -1, dtype=np.int64)
    newid[keep] = np.arange(len(keep))
    alias = newid[root]
    assert (alias >= 0).all()
    # rows of A', columns through the alias map (duplicates become path counts)
    dst = np.repeat(np.arange(K, dtype=np.int64), ind)
    m = ~one[dst]
    rows = newid[dst[m]]
    cols = alias[A.indices[m]]
    A2 = sp.coo_matrix((A.data[m].astype(np.float64), (rows, cols)), shape=(len(keep), len(keep))).tocsr()
    A2.sum_duplicates()
    A2.sort_indices()
    return A2, alias, keep


def build_system(cfg):
    s = _build_system(cfg)
    if cfg.get("outputs"):
        rows = np.load(cfg["outputs"]).astype(np.int64)
        rows = rows[rows >= 0]
        if "alias" in s:
            rows = s["alias"][rows]
        y = np.zeros(s["K"], dtype=bool)
        y[rows] = True
        s["y_rows"] = y
    assert not (cfg.get("down") and cfg.get("fused")), "--down and --fused are different systems"
    if cfg.get("down"):
        s = down_system(s)
    if cfg.get("fused"):
        s = fused_system(s, cfg.get("fused_scale"))
    return s


def fused_scale_values(K, spec):
    """D per UP row (float64, length K) from --fused-scale: None = ones, an integer = seed, a path = .npy."""
    if spec is None or str(spec).lower() == "none":
        return np.ones(K)
    if str(spec).startswith("counts:"):          # as mutation counts per node: 1 for three rows in four, else 2..6
        rng = np.random.default_rng(int(str(spec).split(":")[1]))
        return np.where(rng.random(K) < 0.75, 1.0, rng.integers(2, 7, K).astype(np.float64))
    try:
        seed = int(spec)
    except ValueError:
        D = np.load(spec).astype(np.float64)
        assert D.shape == (K,), f"--fused-scale {spec}: {D.shape}, the system has {K} rows"
        return D
    return np.random.default_rng(seed).uniform(0.5, 1.5, K)


def fused_system(s, scale=None):
    """UP -> scale -> DOWN as one strictly lower triangular system of 2K rows (x = b + N2 x):

        [ y ]   [ b ]   [ N     0   ] [ y ]        y = (I - N)^-1 b            (UP: node values from the samples)
        [ z ] = [ 0 ] + [ C    N_dn ] [ z ]        z = (I - N_dn)^-1 C y       (DOWN, row K-1-i of N_dn = node i)

    with C[K-1-i, i] = D_i on UP's output rows (the mutation nodes; all rows without an output list). DOWN's outputs
    are UP's rows without inputs (the samples), reversed. So the second half's values on the sample rows are
    G D G^T w for b = w on the samples, and nothing of the mutation vector crosses the host link: b in and the
    sample values out are the two smallest vectors of the application.
    The kernel is the general solver, unchanged: this is only a larger matrix (2 nnz + one entry per mutation)."""
    assert "alias" not in s, "--fused with --contract: not supported"
    assert s["kind"].startswith("grg"), "--fused applies to a GRG adjacency"
    N = sp.csr_matrix(s["N"])
    K = N.shape[0]
    dn = down_system(s)
    y_up = s.get("y_rows")
    mut = np.arange(K, dtype=np.int64) if y_up is None else np.flatnonzero(np.asarray(y_up, dtype=bool))
    D = fused_scale_values(K, scale)[mut]
    C = sp.coo_matrix((D, (K - 1 - mut, mut)), shape=(K, K))
    N2 = sp.bmat([[N, None], [C, dn["N"]]], format="csr")
    N2.sum_duplicates()
    N2.sort_indices()
    _check_sorted_lower(N2)
    height = heights_from_adjacency(N2).astype(np.int64)
    b_rows = np.concatenate([np.diff(N.indptr) == 0, np.zeros(K, dtype=bool)])
    y_rows = np.concatenate([np.zeros(K, dtype=bool), np.asarray(dn["y_rows"], dtype=bool)])
    valued = bool(s["valued"] or (D != 1.0).any())
    # host memory: a binary 2K matrix keeps its ones in 8 bits (chr1: 1.1 B nonzeros, 8.8 GB as float64; the planner
    # never reads the values of a binary system, and the reference solve multiplies by them as they are)
    if not valued:
        N2.data = N2.data.astype(np.int8)
    return dict(N=N2, d=np.ones(2 * K), height=height, cut=None, valued=valued,
                kind=s["kind"] + f" FUSED (UP, D on {len(mut):,} rows, DOWN: 2 x {K:,} rows)", K=2 * K,
                nnz=int(N2.nnz), b_rows=b_rows, y_rows=y_rows, fused=True, K_half=K)


def _down_graph(N):
    """Return the reversed transpose and its dependency heights in the same node order."""
    k = N.shape[0]
    ptr, col, val = N.indptr, N.indices, N.data
    native = None
    if (os.environ.get("DLD_DOWN_CSR") != "0" and os.environ.get("DLD_NO_NATIVE") != "1"
            and N.shape == (k, k) and k < 2**31 - 1 and len(val) < 2**31 - 1
            and len(ptr) == k + 1 and len(col) == len(val)
            and ptr.dtype == col.dtype == np.int32 and val.dtype == np.float64
            and all(a.flags.c_contiguous and a.flags.aligned for a in (ptr, col, val))):
        try:
            native = ctypes.CDLL(os.path.join(_HERE, "io_native.so")).io_down_graph
        except (OSError, AttributeError):
            pass
    if native is None:
        rev = np.arange(k - 1, -1, -1)
        out = sp.csr_matrix(sp.csr_matrix(N.T)[rev][:, rev])
        out.sort_indices()
        return out, heights_from_adjacency(out).astype(np.int64, copy=False)
    native.argtypes = [ctypes.c_int32] * 2 + [ctypes.c_void_p] * 8
    native.restype = ctypes.c_int
    out_ptr, out_col, out_val = np.zeros_like(ptr), np.empty_like(col), np.empty_like(val)
    cursor = np.empty(k, dtype=np.int32)
    height = np.zeros(k, dtype=np.int64)
    arrays = (ptr, col, val, out_ptr, out_col, out_val, cursor, height)
    if native(k, len(val), *(a.ctypes.data for a in arrays)) != 0:
        raise ValueError("DOWN requires valid strictly lower-triangular CSR input")
    return sp.csr_matrix((out_val, out_col, out_ptr), shape=N.shape), height


def down_system(s):
    """DOWN (G v) from the UP system: z = v + Aᵀ z, i.e. N_down = Aᵀ with the row order reversed (row i -> K-1-i), so
    it is strictly lower triangular again. Exact for the reduced GRG too (relative difference 1.4e-15).
    b lives on UP's output rows (mutation nodes; all rows if UP has no output list); the outputs are UP's rows
    without inputs (the samples). Binary or path-count values carry over; d = 1."""
    assert "alias" not in s, "--down with --contract: not supported (the alias map is an UP construction)"
    assert s["kind"].startswith("grg"), "--down applies to a GRG adjacency"
    N = s["N"]
    K = N.shape[0]
    D, height = _down_graph(N)
    b_up = np.diff(N.indptr) == 0
    y_up = s.get("y_rows")
    b_rows = np.ones(K, dtype=bool) if y_up is None else y_up[::-1].copy()
    return dict(N=D, d=np.ones(K), height=height, cut=None, valued=s["valued"], kind=s["kind"] + " DOWN (Aᵀ reversed)",
                K=K, nnz=int(D.nnz), b_rows=b_rows, y_rows=b_up[::-1].copy(), down=True)


def _build_system(cfg):
    general = cfg.get("general")
    if general:
        kind, *rest = general.split(":")
        assert kind == "lap2d", f"unknown general matrix {general}"
        n = int(rest[0]); gseed = int(rest[1]) if len(rest) > 1 else 0
        L = _lap2d_factor(n, gseed)
        d = L.diagonal().astype(np.float64)
        assert np.all(d != 0)
        Loff = sp.tril(L, k=-1, format="csr")
        N = sp.csr_matrix(-(sp.diags(1.0 / d) @ Loff))
        N.sort_indices()
        height = heights_from_adjacency(N)
        return dict(N=N, d=d, height=height, cut=None, valued=True, kind=f"general {general}",
                    K=N.shape[0], nnz=int(N.nnz))
    A, cut = _grg_structure(cfg)
    K = A.shape[0]
    height = np.repeat(np.arange(len(cut) - 1, dtype=np.int64), np.diff(cut))
    vs = cfg.get("val_seed")
    if vs is None:
        N = A.astype(np.float64, copy=False)
        if cfg.get("contract"):
            N2, alias, keep = contract_aliases(N)
            valued = bool((N2.data != 1.0).any())           # two inputs aliased to one row -> path count 2
            h2 = heights_from_adjacency(N2)
            return dict(N=N2, d=np.ones(N2.shape[0]), height=h2.astype(np.int64), cut=None, valued=valued,
                        kind=f"grg binary contracted ({K:,} -> {N2.shape[0]:,} rows, {N.nnz:,} -> {N2.nnz:,} nnz)",
                        K=N2.shape[0], nnz=int(N2.nnz), alias=alias, keep=keep, K_full=K)
        counts = bool((N.data != 1.0).any())                # grg_reduce.py fold: path counts on some edges
        return dict(N=N, d=np.ones(K), height=height, cut=cut, valued=counts,
                    kind="grg with path counts" if counts else "grg binary", K=K, nnz=int(N.nnz))
    assert not cfg.get("contract"), "--contract applies to the binary GRG solve only"
    rng = np.random.default_rng(int(vs))
    lo, hi = cfg.get("val_lo", 0.5), cfg.get("val_hi", 1.5)
    dlo, dhi = cfg.get("diag_lo", 1.0), cfg.get("diag_hi", 2.0)
    w = rng.uniform(lo, hi, A.nnz) * np.where(rng.random(A.nnz) < 0.5, -1.0, 1.0)
    d = rng.uniform(dlo, dhi, K) * np.where(rng.random(K) < 0.5, -1.0, 1.0)
    rows = np.repeat(np.arange(K), np.diff(A.indptr))
    N = sp.csr_matrix((w / d[rows], A.indices.copy(), A.indptr.copy()), shape=(K, K))   # N = D^-1 W
    return dict(N=N, d=d, height=height, cut=cut, valued=True,
                kind=f"grg valued (W=±U({lo},{hi}), D=±U({dlo},{dhi}), seed {vs})", K=K, nnz=int(N.nnz))


def reference_solve_N(N, height, bt):
    """x = (I - N)^{-1} bt in float64, level by level (rows of one height depend only on lower heights)."""
    N = sp.csr_matrix(N)
    x = np.asarray(bt, dtype=np.float64).copy()
    order = np.argsort(height, kind="stable")
    hs = height[order]
    bounds = np.searchsorted(hs, np.arange(int(hs.max()) + 2))
    for h in range(1, len(bounds) - 1):
        rows = order[bounds[h]:bounds[h + 1]]
        if len(rows):
            x[rows] += N[rows, :] @ x
    return x


def scale_solve_N(N, height, bt):
    """(I - |N|)^{-1} |bt|: the componentwise scale of the solution (sum of |terms| feeding each x_i).
    Errors are reported as |x - x_ref| / max(1, scale): for a binary N and b >= 0 this is the
    relative error of trsv/ v1; for signed values it does not blow up where terms cancel."""
    Na = sp.csr_matrix(N, copy=True)
    Na.data = np.abs(Na.data)
    return reference_solve_N(Na, height, np.abs(bt))
