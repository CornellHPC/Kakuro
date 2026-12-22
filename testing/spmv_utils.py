"""Shared utilities for sparse matrix generation and max_nnz computation.

Used by gen_matrix.py to compute max_nnz before compilation.
Matches the partition layout in run_test.py / run_production.py:
  - W PE columns, H PE rows
  - PE(px, py) gets rows [py*rows_per_PE : min((py+1)*rows_per_PE, num_rows)]
  - PE(px, py) gets cols [px*cols_per_PE : min((px+1)*cols_per_PE, num_cols)]
  - rows_per_PE = ceil(num_rows / H), cols_per_PE = ceil(num_cols / W)
  - Binary matrix (no values), COO indices in i16
"""

import os
import math
import numpy as np
import scipy.sparse as sp


def load_csr_from_file(path):
  """Load a CSR matrix from .npz (scipy) or .mtx (Matrix Market)."""
  ext = os.path.splitext(path)[1].lower()
  if ext == '.npz':
    A = sp.load_npz(path)
  elif ext == '.mtx':
    from scipy.io import mmread
    A = mmread(path)
  else:
    raise ValueError(f"Unsupported file extension: {ext} (use .npz or .mtx)")
  return A.tocsr().astype(np.float32)


def generate_binary_sparse(num_rows, num_cols, sparsity, seed):
  """Generate a random binary sparse matrix (entries are 0 or 1).

  Sparse construction: samples ~density*rows*cols nonzero positions directly
  and NEVER allocates a dense array, so it scales to matrices whose dense form
  would be far too large (e.g. 200k x 1M). density = 1 - sparsity.

  Returns: scipy.sparse.csr_matrix of shape (num_rows, num_cols), dtype float32
  """
  rng = np.random.default_rng(seed)
  density = 1.0 - sparsity
  total = int(num_rows) * int(num_cols)
  if density <= 0:
    return sp.csr_matrix((num_rows, num_cols), dtype=np.float32)
  # We sample WITH replacement then dedupe, so the expected unique count after
  # drawing k is total*(1 - e^{-k/total}). Invert that so the *achieved* density
  # matches the target (matters at high density; negligible when very sparse).
  if density >= 1.0:
    k = total
  else:
    k = int(round(-total * math.log(1.0 - density)))
  if k <= 0:
    return sp.csr_matrix((num_rows, num_cols), dtype=np.float32)
  # Sample WITH replacement then dedupe via linear index (O(k) memory; the
  # collision rate ~ k/total is negligible for sparse matrices). This keeps a
  # 200k x 1M matrix at ~6M nnz instead of a 1.6 TB dense array.
  rows = rng.integers(0, num_rows, size=k, dtype=np.int64)
  cols = rng.integers(0, num_cols, size=k, dtype=np.int64)
  lin = np.unique(rows * np.int64(num_cols) + cols)
  r = (lin // num_cols).astype(np.int32)
  c = (lin %  num_cols).astype(np.int32)
  data = np.ones(lin.shape[0], dtype=np.float32)
  return sp.csr_matrix((data, (r, c)), shape=(num_rows, num_cols))


def compute_max_nnz(A_csr, num_rows, num_cols, W, H):
  """Compute the maximum per-PE nonzero count across the W x H grid.

  Partitions A into tiles matching the run_test.py / run_production.py
  layout and returns the worst-case nnz for any single PE.
  Uses vectorized numpy ops (O(nnz)) instead of looping over W*H tiles.
  """
  rows_per_PE = math.ceil(num_rows / H)
  cols_per_PE = math.ceil(num_cols / W)

  # One PE row (rows_per_PE matrix rows) at a time, straight from the CSR arrays: the old
  # whole-matrix tocoo() + int64 tile indices needed ~36 B per nonzero (~190 GB for chr21's 5.28 B).
  A_csr = A_csr.tocsr()
  indptr, indices = A_csr.indptr, A_csr.indices
  best = 0
  for py in range(H):
    r0 = py * rows_per_PE
    if r0 >= num_rows:
      break
    r1 = min(r0 + rows_per_PE, num_rows)
    seg = indices[indptr[r0]:indptr[r1]]
    if len(seg):
      best = max(best, int(np.bincount(seg // cols_per_PE, minlength=W).max()))
  return max(1, best)
