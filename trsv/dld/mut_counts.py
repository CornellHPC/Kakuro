"""mut_counts.py <M prefix> <R prefix> <out dir>: the number of mutations on every row of the build's matrix M,
written to <out dir>/counts.npy. These are the D = counts weights of the operator and PCA builds (--fused-scale), and
the input of `dld_pca.py weights --counts` (the standardized weights). A collapsed matrix M keeps the rows of its
reduction rung R, so the mutation of every row comes from R_map.npz (mut_node_new, written by grg_reduce.py).
Mutations without a node carry no samples (zero variance) and are dropped."""
import sys
import numpy as np
import scipy.sparse as sp

M, R, P = sys.argv[1:4]
K = sp.load_npz(M + "_A.npz").shape[0]
mut = np.load(R + "_map.npz")["mut_node_new"]
print(f"mutations without a node: {int((mut < 0).sum()):,} of {len(mut):,} (dropped)")
mut = mut[mut >= 0]
c = np.bincount(mut, minlength=K).astype(np.float64)
assert len(c) == K
assert np.array_equal(np.flatnonzero(c), np.sort(np.load(R + "_outputs.npy"))), "count rows != outputs"
np.save(P + "/counts.npy", c)
print(f"counts: K={K:,}, {len(mut):,} mutations on {int((c > 0).sum()):,} rows, max {int(c.max())} per row")
