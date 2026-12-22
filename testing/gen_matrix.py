#!/usr/bin/env python3
"""Pre-compile helper: compute max_nnz for the given matrix and PE grid.

Usage (generate mode):
  python3 gen_matrix.py --num_rows 64 --num_cols 64 --W 4 --H 4 --sparsity 0.9 --seed 42

Usage (file mode):
  python3 gen_matrix.py --file matrix.npz --W 4 --H 4 --print_dims
"""

import argparse
from spmv_utils import generate_binary_sparse, load_csr_from_file, compute_max_nnz

parser = argparse.ArgumentParser()
parser.add_argument('--file', type=str, default=None,
                    help='Path to .npz or .mtx CSR file (overrides generate mode)')
parser.add_argument('--num_rows', type=int, default=None)
parser.add_argument('--num_cols', type=int, default=None)
parser.add_argument('--W', type=int, required=True, help='PE grid width (columns)')
parser.add_argument('--H', type=int, required=True, help='PE grid height (rows)')
parser.add_argument('--sparsity', type=float, default=0.0)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--print_dims', action='store_true',
                    help='Also print num_rows and num_cols (lines 2 and 3)')
parser.add_argument('--permute', action='store_true', default=False,
                    help='Apply random permutation (computes max_nnz on permuted matrix)')
parser.add_argument('--permute-trials', type=int, default=10,
                    dest='permute_trials')
parser.add_argument('--permute-seed', type=int, default=None,
                    dest='permute_seed')
args, _ = parser.parse_known_args()

if args.file is not None:
  A_csr = load_csr_from_file(args.file)
  num_rows, num_cols = A_csr.shape
else:
  assert args.num_rows is not None and args.num_cols is not None, \
      "Provide --num_rows and --num_cols, or --file"
  num_rows, num_cols = args.num_rows, args.num_cols
  A_csr = generate_binary_sparse(num_rows, num_cols, args.sparsity, args.seed)

# If permute, find the best permutation and compute max_nnz on the permuted matrix
if args.permute:
    import sys
    import numpy as np
    from permute_search import best_permutation
    perm_seed = args.permute_seed if args.permute_seed is not None else args.seed
    x_dummy = np.zeros(num_cols, dtype=np.float32)
    # Redirect trial output to stderr so stdout stays clean for max_nnz capture
    old_stdout, sys.stdout = sys.stdout, sys.stderr
    A_csr, _, _, _ = best_permutation(A_csr, x_dummy,
                                      H=args.H, W=args.W,
                                      n_trials=args.permute_trials,
                                      seed=perm_seed)
    sys.stdout = old_stdout

max_nnz = compute_max_nnz(A_csr, num_rows, num_cols, args.W, args.H)

# Memory check: estimate per-PE SRAM usage
import math
rows_per_PE = math.ceil(num_rows / args.H)
cols_per_PE = math.ceil(num_cols / args.W)
pe_mem_bytes = (max_nnz * 2          # row_indices (i16)
              + max_nnz * 2          # col_indices (i16)
              + cols_per_PE * 4      # x_chunk (f32)
              + rows_per_PE * 4      # y_partial (f32)
              + 4)                   # nnz_count (i32)

PE_SRAM_BYTES = 48 * 1024
if pe_mem_bytes > PE_SRAM_BYTES:
  import sys
  print(f"ERROR: per-PE data requires {pe_mem_bytes} bytes ({pe_mem_bytes/1024:.1f} KB) "
        f"but PE SRAM is only {PE_SRAM_BYTES/1024:.0f} KB.", file=sys.stderr)
  print(f"  max_nnz={max_nnz}, rows_per_PE={rows_per_PE}, cols_per_PE={cols_per_PE}", file=sys.stderr)
  print(f"  Increase W and/or H to reduce per-PE tile size.", file=sys.stderr)
  sys.exit(1)

print(max_nnz)
if args.print_dims:
  print(num_rows)
  print(num_cols)