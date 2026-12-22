"""gen_matrix.py: the 16 x 512 binary CSR test matrix of the SDK 1.4.0 / 2.10 @map comparison (mat_16x512.npz).
On a 2 x 2 PE grid (8 rows x 256 columns per PE) the four PEs hold 96 / 202 / 321 / 498 nonzeros, so one run gives
local-SpMV cycles at four nnz values (slope and intercept per compiler)."""
import numpy as np
from scipy import sparse

rng = np.random.default_rng(7)
R, C = 16, 512
dens = [[0.05, 0.10], [0.15, 0.25]]
rows, cols = [], []
for py in range(2):
    for px in range(2):
        m = rng.random((8, 256)) < dens[py][px]
        r, c = np.nonzero(m)
        rows += list(r + 8 * py)
        cols += list(c + 256 * px)
A = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(R, C))
A.sum_duplicates()
A.sort_indices()
sparse.save_npz("mat_16x512.npz", A)
print("per-PE nnz:", [[A[8 * py:8 * py + 8, 256 * px:256 * px + 256].nnz for px in range(2)] for py in range(2)])
