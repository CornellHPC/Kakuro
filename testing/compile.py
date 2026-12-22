#!/usr/bin/env python3
"""
compile.py — Compile SpMV CSL code for the Cerebras Wafer-Scale Cluster.

Computes max_nnz from a synthetic matrix, then launches a remote compile job
via SdkCompiler. Saves the artifact path to artifact_path.json for launch.py.

Usage:
  python3 compile.py --W 8 --H 8 --num_rows 1000 --num_cols 2500 --sparsity 0.9 --seed 42
"""

import argparse
import json
import math
import sys
import os

from spmv_utils import generate_binary_sparse, load_csr_from_file, compute_max_nnz

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "trsv"))
from sdk_compile import compile_local   # noqa: E402  (appliance client imported lazily below)

parser = argparse.ArgumentParser()
parser.add_argument("--W",        type=int,   required=True)
parser.add_argument("--H",        type=int,   required=True)
parser.add_argument("--num_rows", type=int,   default=None)
parser.add_argument("--num_cols", type=int,   default=None)
parser.add_argument("--sparsity", type=float, default=0.9)
parser.add_argument("--seed",     type=int,   default=42)
parser.add_argument("--file",     type=str,   default=None,
                    help="Load matrix from .npz/.mtx instead of generating")
parser.add_argument("--sim",      action="store_true", default=False,
                    help="Compile for the simulator (tight W+7,H+2 fabric). "
                         "Default compiles for REAL HARDWARE (full wafer dims).")
parser.add_argument("--local",    action="store_true", default=False,
                    help="Compile with a local cslc ($CSLC: the usernode SDK 2.10.1 container) "
                         "instead of an appliance job; implies --sim. launch.py then runs "
                         "cs_python locally.")
parser.add_argument("--local-hw", action="store_true", default=False,
                    help="Compile with the local cslc for REAL HARDWARE (full wafer dims); package with "
                         "trsv/sdk_tools/package_artifact.py and launch on the appliance (off-queue build).")
parser.add_argument("--channels", type=int, default=1, help="memcpy I/O channels (1..16)")
parser.add_argument("--packed", action="store_true", default=False,
                    help="with --stream: build spmv_stream2/ (A packed to 16 bits per nonzero in a_words; "
                         "loadable by copy or by memcpy streaming, see run_stream_test.py --a-modes)")
parser.add_argument("--row-bits", type=int, default=None,
                    help="--packed: row field bits (default: smallest with rows_per_PE <= 2^b - 1). A larger "
                         "value shrinks the gap field and forces escape entries (testing)")
parser.add_argument("--x-bands", type=int, default=1,
                    help="--packed: x ingress groups. Columns split into this many contiguous groups, each streamed "
                         "into the centre row of its own row band (one nonblocking call per group); 1 = all of x "
                         "into row 0 (the original spmv_stream2)")
parser.add_argument("--stream", action="store_true", default=False,
                    help="build spmv_stream/ (x streamed once into row 0 and multicast down columns, "
                         "compute as x arrives, y streamed out of column W-1) instead of cerebras/; "
                         "launch.py then runs run_stream_test.py")
parser.add_argument("--params-only", action="store_true", default=False,
                    help="compute max_nnz and the cslc args (full-wafer dims with --local-hw) and write "
                         "artifact_path.json without compiling; compile it elsewhere with "
                         "trsv/sdk_tools/compile_from_json.py (matrix stays where it is)")
parser.add_argument("--fabric-dims", type=str, default=None,
                    help="Override fabric dims, e.g. '762,1172'. Use if the system "
                         "reports dims different from the WSE-3 default.")
parser.add_argument("--permute",        action="store_true", default=False,
                    help="Load-balance via random permutation search. MUST match the "
                         "--permute flags passed to launch.py/run_test.py so max_nnz "
                         "is computed on the same permuted matrix.")
parser.add_argument("--permute-trials", type=int, default=10)
parser.add_argument("--permute-seed",   type=int, default=None)
parser.add_argument("--dist",         type=str, default="uniform",
                    choices=["uniform", "grg"],
                    help="Synthetic distribution: 'uniform' (Erdos-Renyi) or "
                         "'grg' (uniform rows + heavy-tailed columns).")
parser.add_argument("--balance-cols", action="store_true", default=False,
                    help="Apply a balanced column permutation (sort+round-robin) so "
                         "the heavy column tail fits SRAM. MUST match launch.py.")
parser.add_argument("--balance-rows", action="store_true", default=False,
                    help="Apply a balanced row permutation. No-op on the synthetic "
                         "proxy (uniform-random rows) but scatters the real matrix's "
                         "row-clustering (largest per-pass max_nnz 2478->2294 at K=3). MUST match launch.py.")
parser.add_argument("--K",            type=int, default=1,
                    help="Column-split passes; balanced groups = W*K.")
parser.add_argument("--rcb", type=int, choices=(0, 1), default=1,
                    help="cerebras/ kernel: 1 (default) = one u32 per nonzero of packed BYTE offsets (row*4 | col*4 << 16), "
                         "15 cycles per nonzero on SDK 2.10 instead of 18; 0 = row_indices + col_indices (i32, "
                         "the older form)")
parser.add_argument("--memcpy-ids", type=int, choices=(0, 1),
                    help="stream kernels' memcpy API: 1 (default) = SDK 2.10 color IDs; 0 = legacy SDK 1.4.0 colors")
args = parser.parse_args()
if args.packed:
    args.stream = True
elif args.x_bands != 1:
    parser.error("--x-bands needs --packed (spmv_stream2)")
if args.local:
    args.sim = True

W, H = args.W, args.H

if args.file is not None:
    A_csr = load_csr_from_file(args.file)
    num_rows, num_cols = A_csr.shape
else:
    assert args.num_rows and args.num_cols, "Provide --num_rows and --num_cols, or --file"
    num_rows, num_cols = args.num_rows, args.num_cols
    if args.dist == "grg":
        from grg_gen import generate_grg_like
        A_csr = generate_grg_like(num_rows, num_cols,
                                  density=1.0 - args.sparsity, seed=args.seed)
    else:
        A_csr = generate_binary_sparse(num_rows, num_cols, args.sparsity, args.seed)

rows_per_PE = math.ceil(num_rows / H)
cols_per_PE = math.ceil(num_cols / W)

# If permuting, apply the SAME search run_test.py will use, then size max_nnz on
# the permuted matrix. best_permutation only tries random perms (no identity
# baseline), so the permuted max_nnz can exceed the unpermuted one — sizing on
# the unpermuted matrix would then trip run_test.py's `nnz <= max_nnz` assert.
# Selection depends only on A (score uses A, not x), and is deterministic given
# the seed, so both sides pick the identical permutation.
if args.permute:
    import numpy as np
    from permute_search import best_permutation
    perm_seed = args.permute_seed if args.permute_seed is not None else args.seed
    A_csr, _, _, _ = best_permutation(
        A_csr, np.zeros(num_cols, dtype=np.float32),
        H, W, args.permute_trials, perm_seed)

# Balanced column permutation: sort columns by degree and round-robin across the
# W*K column groups so per-PE nnz ~ average (deterministic; run_test.py applies
# the identical permutation). Needed for GRG-like column skew to fit SRAM.
if args.balance_rows:
    from grg_gen import balanced_row_perm
    A_csr = A_csr[balanced_row_perm(A_csr.getnnz(axis=1), H), :]
if args.balance_cols:
    from grg_gen import balanced_col_perm
    _perm = balanced_col_perm(A_csr.getnnz(axis=0), W * args.K)
    A_csr = A_csr[:, _perm]

max_nnz     = compute_max_nnz(A_csr, num_rows, num_cols, W, H)

# The H2D memcpy uses 32-bit element counts: the per-index buffer is
# max_nnz * W * H elements and must stay < 2^31, or memcpy_h2d segfaults.
# Packed A (spmv_stream2) is one a_words array of (max_words + 1) words per PE instead; it is
# checked below and can always be loaded in PE-row bands (run_stream_test.py --a-modes c<k>...).
if not args.packed and max_nnz * W * H >= 2**31:
    print(f"ERROR: H2D buffer max_nnz*W*H = {max_nnz}*{W}*{H} = {max_nnz*W*H:,} "
          f">= 2^31 ({2**31:,}); memcpy would overflow/segfault. Use more column "
          f"splits (higher K) or a smaller grid so max_nnz*W*H < 2^31.",
          file=sys.stderr)
    sys.exit(1)

# Real-hardware runs MUST compile against the FULL wafer dimensions, not a tight
# box — otherwise the memcpy ingress tiles land off the physical fabric edge and the
# launch fails with "All ingress tiles must be at the edge of the fabric".
# The tight W+7,H+2 box is valid ONLY for the simulator.
# (see https://sdk.cerebras.net/appliance-mode : "pass the full dimensions of the
#  target system to --fabric-dims to compile for a real hardware run")
WSE3_FABRIC_DIMS = "762,1172"  # full WSE-3 wafer

if args.fabric_dims is not None:
    fabric_dims = args.fabric_dims
elif args.sim:
    fabric_dims = f"{W + 7},{H + 2}"
else:
    fabric_dims = WSE3_FABRIC_DIMS

pack_params = {}
if args.packed:
    from stream_buffers import row_bits_for, max_words_for, gap_max
    row_bits = args.row_bits if args.row_bits is not None else row_bits_for(rows_per_PE)
    assert rows_per_PE <= (1 << row_bits) - 1 and 1 <= row_bits <= 15, (rows_per_PE, row_bits)
    max_words = max_words_for(max_nnz, cols_per_PE, row_bits)
    assert 1 <= args.x_bands <= W, f"--x-bands must be 1..W ({args.x_bands})"
    pack_params = dict(max_words=max_words, row_bits=row_bits, x_bands=args.x_bands)
    print(f"packed A: row_bits={row_bits} gap_max={gap_max(row_bits)} max_words={max_words} "
          f"({4 * (max_words + 1)} B/PE vs {8 * max_nnz + 4} B/PE unpacked)")
    # one memcpy call moves < 2^31 elements: a band of b PE rows moves (max_words + 1) * W * b words
    _band_max = (2**31 - 1) // ((max_words + 1) * W)
    if _band_max < 1:
        print(f"ERROR: one PE row of packed A is {(max_words + 1) * W:,} words >= 2^31", file=sys.stderr)
        sys.exit(1)
    min_a_bands = math.ceil(H / _band_max)
    if min_a_bands > 1:
        print(f"packed A: {(max_words + 1) * W * H:,} words >= 2^31: load A in >= {min_a_bands} PE-row bands "
              f"(at most {_band_max} PE rows per memcpy call; e.g. run_stream_test.py --a-modes c16n)")
else:
    min_a_bands = 1
if not args.stream:   # cerebras/: index layout of the @map scatter
    if args.rcb:
        assert 4 * rows_per_PE <= 65536 and 4 * cols_per_PE <= 65536, \
            f"--rcb 1: byte offsets need rows_per_PE, cols_per_PE <= 16384 ({rows_per_PE}, {cols_per_PE}); use --rcb 0"
    pack_params["RCB"] = args.rcb
if args.stream:   # spmv_stream / spmv_stream2: SDK 2.10 get_params takes color IDs (every build; 0 = legacy SDK 1.4.0)
    pack_params["MEMCPY_IDS"] = 1 if args.memcpy_ids is None else args.memcpy_ids
params = dict(W=W, H=H, num_rows=num_rows, num_cols=num_cols, max_nnz=max_nnz, **pack_params,
              rows_per_PE=rows_per_PE, cols_per_PE=cols_per_PE,
              MEMCPYH2D_DATA_1_ID=2, MEMCPYH2D_DATA_2_ID=3, MEMCPYD2H_DATA_1_ID=4)
param_flag = ",".join(f"{key}:{value}" for key, value in params.items())
cslc_args = (
    f"--arch=wse3 "
    f"--fabric-dims={fabric_dims} "
    f"--fabric-offsets=4,1 "
    f"--params={param_flag} "
    f"--memcpy --channels {args.channels} -o out"
)

target = ("LOCAL SIMULATOR" if args.local else "SIMULATOR" if args.sim else
          "REAL HARDWARE (local cslc, off-queue)" if args.local_hw else "REAL HARDWARE")
print(f"Config:  W={W} H={H}  num_rows={num_rows}  num_cols={num_cols}")
print(f"         rows_per_PE={rows_per_PE}  cols_per_PE={cols_per_PE}  max_nnz={max_nnz}")
print(f"         target={target}  fabric-dims={fabric_dims}")
print(f"cslc args: {cslc_args}")
print("Submitting compile job...")

cerebras_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                            "spmv_stream2" if args.packed else "spmv_stream" if args.stream else "cerebras")
print(f"kernel:  {os.path.basename(cerebras_dir)}/")

if args.params_only:
    artifact_path = None
    print("--params-only: not compiling")
elif args.local or args.local_hw:
    artifact_path = compile_local(cerebras_dir, "layout.csl", cslc_args, ".")
else:
    from cerebras.sdk.client import SdkCompiler
    with SdkCompiler(disable_version_check=True) as compiler:
        artifact_path = compiler.compile(
            cerebras_dir,
            "layout.csl",
            cslc_args,
            ".",
        )

with open("artifact_path.json", "w", encoding="utf-8") as f:
    json.dump({
        "artifact_path": artifact_path,
        "W":           W,
        "H":           H,
        "num_rows":    num_rows,
        "num_cols":    num_cols,
        "max_nnz":     max_nnz,
        "rows_per_PE": rows_per_PE,
        "cols_per_PE": cols_per_PE,
        "fabric_dims": fabric_dims,
        "channels":    args.channels,
        "cslc_args":   cslc_args,
        "params":      params,
        "name":        "out",
        "sim":         args.sim,
        "local":       args.local,
        "local_hw":    args.local_hw,
        "permute":     args.permute,
        "permute_trials": args.permute_trials,
        "dist":        args.dist,
        "balance_cols": args.balance_cols,
        "balance_rows": args.balance_rows,
        "K":           args.K,
        "sparsity":    args.sparsity,
        "seed":        args.seed,
        "file":        args.file,
        "stream":      args.stream,
        "packed":      args.packed,
        "x_bands":     args.x_bands if args.packed else 1,
        "min_a_bands": min_a_bands,
    }, f, indent=2)


print(f"Done. artifact_path = {artifact_path}")
print("Run `python3 launch.py` to execute on hardware.")
