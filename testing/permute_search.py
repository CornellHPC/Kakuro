"""
permute_search.py — Random permutation search for SpMV load balancing.

Tries n_trials random permutations of A, picks the one with the best
load balance score (avg_nnz / max_nnz per PE block, higher = better).

Importable functions:
    best_permutation(A, x, H, W, n_trials, seed) -> (A_perm, x_perm, pi_r_inv, score)

Standalone usage:
    python permute_search.py --help
"""

import numpy as np
import scipy.sparse as sp


def _block_max_nnz(A: sp.csr_matrix, H: int, W: int) -> int:
    """Return the max nnz in any PE block. O(nnz)."""
    N, K = A.shape
    rbs = int(np.ceil(N / H))
    cbs = int(np.ceil(K / W))
    counts = np.zeros((H, W), dtype=np.int64)
    for i in range(N):
        rb = min(i // rbs, H - 1)
        cols = A.indices[A.indptr[i]:A.indptr[i+1]]
        if len(cols):
            np.add.at(counts[rb], np.minimum(cols // cbs, W - 1), 1)
    return int(counts.max())


def _apply_permutation(A: sp.csr_matrix, x: np.ndarray,
                       pi_r: np.ndarray, pi_c: np.ndarray):
    """Apply row permutation pi_r and col permutation pi_c to A and x."""
    K = A.shape[1]
    pi_c_inv = np.empty(K, dtype=np.int64)
    pi_c_inv[pi_c] = np.arange(K)

    pi_r_inv = np.empty(A.shape[0], dtype=np.int64)
    pi_r_inv[pi_r] = np.arange(A.shape[0])

    A_perm = A[pi_r, :].copy()
    A_perm.indices = pi_c_inv[A_perm.indices]
    A_perm.sort_indices()

    x_perm = x[pi_c]
    return A_perm, x_perm, pi_r_inv


def best_permutation(A: sp.csr_matrix, x: np.ndarray,
                     H: int, W: int,
                     n_trials: int = 10,
                     seed: int = 42):
    """
    Try n_trials random permutations, return the best one.

    Returns
    -------
    A_perm    : permuted CSR matrix
    x_perm    : permuted x vector
    pi_r_inv  : inverse row permutation (apply to y_perm to recover original order)
    best_score: avg_nnz / max_nnz of the best permutation (0=worst, 1=perfect)
    """
    N, K = A.shape
    avg_nnz = A.nnz / (H * W)
    rng = np.random.default_rng(seed)

    best_score = -1.0
    best_pi_r = None
    best_pi_c = None

    for trial in range(n_trials):
        pi_r = rng.permutation(N)
        pi_c = rng.permutation(K)

        # fast score: apply perm then measure
        pi_c_inv = np.empty(K, dtype=np.int64)
        pi_c_inv[pi_c] = np.arange(K)
        A_trial = A[pi_r, :].copy()
        A_trial.indices = pi_c_inv[A_trial.indices]

        mx = _block_max_nnz(A_trial, H, W)
        score = avg_nnz / mx if mx > 0 else 1.0

        print(f"  trial {trial+1:>{len(str(n_trials))}}/{n_trials}:  "
              f"max_nnz={mx:6d}  score={score:.4f}"
              + ("  <-- best" if score > best_score else ""))

        if score > best_score:
            best_score = score
            best_pi_r = pi_r.copy()
            best_pi_c = pi_c.copy()

    A_perm, x_perm, pi_r_inv = _apply_permutation(A, x, best_pi_r, best_pi_c)
    return A_perm, x_perm, pi_r_inv, best_score


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Search for best random permutation for SpMV load balancing")
    parser.add_argument("--rows",     type=int, default=6000)
    parser.add_argument("--cols",     type=int, default=10000)
    parser.add_argument("--H",        type=int, default=10)
    parser.add_argument("--W",        type=int, default=10)
    parser.add_argument("--trials",   type=int, default=10,
                        help="Number of random permutations to try")
    parser.add_argument("--seed",     type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    N, K = args.rows, args.cols

    # simulate dense top-left matrix
    rows_hot = rng.integers(0, N // 10, 7000)
    cols_hot = rng.integers(0, K // 10, 7000)
    rows_bg  = rng.integers(0, N, 500)
    cols_bg  = rng.integers(0, K, 500)
    rows = np.concatenate([rows_hot, rows_bg])
    cols = np.concatenate([cols_hot, cols_bg])
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(N, K))
    A.sum_duplicates(); A.data[:] = 1.0
    x = rng.standard_normal(K).astype(np.float32)

    avg = A.nnz / (args.H * args.W)
    print(f"Matrix: {N} x {K}, nnz={A.nnz:,}, avg nnz/block={avg:.1f}")
    print(f"PE grid: {args.H} x {args.W}, running {args.trials} trials\n")

    A_perm, x_perm, pi_r_inv, score = best_permutation(
        A, x, args.H, args.W, args.trials, args.seed)

    # correctness
    y_ref = A @ x
    y_out = (A_perm @ x_perm)[pi_r_inv]
    print(f"\nBest score: {score:.4f}")
    print(f"Correctness: max_err={np.abs(y_ref - y_out).max():.2e}")