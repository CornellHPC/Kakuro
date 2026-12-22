#!/usr/bin/env cs_python
"""
run_test.py — Test harness for SpMV on Cerebras WSE.

Generates a random binary sparse matrix (or loads one from a .npz/.mtx file),
runs SpMV on the device, verifies the result against a numpy dense reference,
and reports wall-clock timing for each phase.

Usage:
  cs_python run_test.py --name out --sparsity 0.9
  cs_python run_test.py --name out --sparsity 0.9 --seed 7
  cs_python run_test.py --name out --file matrix.npz
  cs_python run_test.py --name out --file matrix.mtx

  # with permutation:
  cs_python run_test.py --name out --sparsity 0.9 --permute
  cs_python run_test.py --name out --sparsity 0.9 --permute --permute-trials 20
  cs_python run_test.py --name out --sparsity 0.9 --permute --permute-seed 7
"""

import argparse
import json
import time
import numpy as np
from scipy import sparse
from cerebras.sdk.runtime.sdkruntimepybind import (
    SdkRuntime, MemcpyDataType, MemcpyOrder
)
from permute_search import best_permutation
from spmv_utils import generate_binary_sparse

# =============================================================================
# Argument parsing
# =============================================================================
parser = argparse.ArgumentParser()
parser.add_argument("--name",     required=True, help="Compile output dir")
parser.add_argument("--cmaddr",   default=None,  help="IP:port for CS system")
parser.add_argument("--file",     default=None,  help="Path to .npz or .mtx CSR file")
parser.add_argument("--sparsity", type=float, default=0.9,
                    help="Fraction of zeros (used only in generate mode)")
parser.add_argument("--seed",     type=int, default=42, help="RNG seed")

# permutation arguments
parser.add_argument("--permute",        action="store_true", default=False,
                    help="Apply random permutation for load balancing")
parser.add_argument("--permute-trials", type=int, default=10,
                    help="Number of permutations to try (default: 10)")
parser.add_argument("--permute-seed",   type=int, default=None,
                    help="Seed for permutation RNG (default: same as --seed)")

# distribution / balanced-column arguments (must match compile.py)
parser.add_argument("--dist", type=str, default="uniform", choices=["uniform", "grg"],
                    help="Synthetic distribution: 'uniform' or 'grg'")
parser.add_argument("--balance-cols", action="store_true", default=False,
                    help="Apply balanced column permutation (matches compile.py)")
parser.add_argument("--balance-rows", action="store_true", default=False,
                    help="Apply balanced row permutation (matches compile.py); "
                         "permutes y, un-permuted before verify")
parser.add_argument("--K", type=int, default=1, help="Balanced group multiplier (W*K)")
parser.add_argument("--barrier", action="store_true",
                    help="before every launch, read 1 word from every PE (memcpy D2H of nnz_count): each PE "
                         "runs its memcpy commands in order, so this returns only once every PE holds the "
                         "preceding H2D data and the launch reaches all PEs with nothing in flight (their "
                         "spmv-hypersparse driver does a chip-wide allreduce sync for the same reason)")
parser.add_argument("--barrier-reps", action="store_true",
                    help="also barrier before each repeat (default: repeats run like hypersparse_worker's, "
                         "no barrier, so the per-solve end-to-end times compare like for like; the y D2H then "
                         "absorbs any data still landing and the repeat TSC may include start skew)")
parser.add_argument("--reps", type=int, default=0,
                    help="repeat x H2D + y init + kernel + y D2H this many times (A resident), for RESULT_E2E")

args = parser.parse_args()

# Report the worker's RAM and per-process memory cap up front (diagnose OOM).
try:
    with open("/proc/meminfo") as _f:
        print("worker " + _f.readline().strip(), flush=True)
except Exception:
    pass
for _p in ("/sys/fs/cgroup/memory.max",
           "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
    try:
        _v = open(_p).read().strip()
        print(f"worker cgroup mem limit ({_p}): {_v}", flush=True)
        break
    except Exception:
        pass

# =============================================================================
# Read compile-time parameters
# =============================================================================
with open(f"{args.name}/out.json", encoding="utf-8") as f:
    compile_data = json.load(f)

W           = int(compile_data["params"]["W"])
H           = int(compile_data["params"]["H"])
num_rows    = int(compile_data["params"]["num_rows"])
num_cols    = int(compile_data["params"]["num_cols"])
max_nnz     = int(compile_data["params"]["max_nnz"])
rows_per_PE = int(compile_data["params"]["rows_per_PE"])
cols_per_PE = int(compile_data["params"]["cols_per_PE"])
RCB         = int(compile_data["params"].get("RCB", 0))   # 1: rc_indices (packed byte offsets); 0 / older builds: row + col

# =============================================================================
# Matrix loading / generation
# =============================================================================

def load_csr_from_file(path):
    """Load a sparse matrix from .npz (scipy) or .mtx (Matrix Market)."""
    import os
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npz":
        A = sparse.load_npz(path)
    elif ext == ".mtx":
        from scipy.io import mmread
        A = mmread(path)
    else:
        raise ValueError(f"Unsupported file type: {ext} (use .npz or .mtx)")
    return A.tocsr().astype(np.float32)


def generate_sparse_matrix(num_rows, num_cols, sparsity, seed):
    """Generate a random binary sparse matrix with the given sparsity.

    Delegates to spmv_utils.generate_binary_sparse (sparse construction, no
    dense array) so this matches compile.py's max_nnz computation exactly and
    scales to matrices whose dense form would not fit in host memory.
    """
    return generate_binary_sparse(num_rows, num_cols, sparsity, seed)

print("=" * 60)
print(" SpMV Test Harness")
print("=" * 60)
print(f"  PE grid:     W={W} x H={H} ({W*H} PEs)")
print(f"  Matrix:      {num_rows} x {num_cols}")
print(f"  Per PE:      {rows_per_PE} rows x {cols_per_PE} cols")
print(f"  max_nnz:     {max_nnz}")
print(f"  Permute:     {'yes' if args.permute else 'no'}")
if args.permute:
    print(f"    trials:    {args.permute_trials}")
    print(f"    seed:      {args.permute_seed if args.permute_seed is not None else args.seed}")
print()

t0 = time.perf_counter()

if args.file is not None:
    print(f"Loading matrix from file: {args.file}")
    A_csr = load_csr_from_file(args.file)
    assert A_csr.shape == (num_rows, num_cols), (
        f"File matrix shape {A_csr.shape} != compile-time ({num_rows}, {num_cols})")
elif args.dist == "grg":
    print(f"Generating GRG-like matrix (heavy-tailed cols): "
          f"density={1.0-args.sparsity:.4f}, seed={args.seed}")
    from grg_gen import generate_grg_like
    A_csr = generate_grg_like(num_rows, num_cols,
                              density=1.0 - args.sparsity, seed=args.seed)
else:
    print(f"Generating random binary sparse matrix: "
          f"sparsity={args.sparsity}, seed={args.seed}")
    A_csr = generate_sparse_matrix(num_rows, num_cols, args.sparsity, args.seed)

# Generate x vector (deterministic, seeded separately from A)
rng_x = np.random.default_rng(args.seed + 1)
x_full = rng_x.random(num_cols).astype(np.float32)

t_matrix = time.perf_counter()
density = A_csr.nnz / (num_rows * num_cols)
print(f"  nnz = {A_csr.nnz}, density = {density:.6f}")
print(f"  Matrix + x ready:  {t_matrix - t0:.3f}s")

# =============================================================================
# Compute dense reference (always on original A and x, before any permutation)
# =============================================================================
y_expected = (A_csr @ x_full).astype(np.float32)
t_ref = time.perf_counter()
print(f"  Dense reference:   {t_ref - t_matrix:.3f}s")

# =============================================================================
# Optional permutation
# =============================================================================

pi_r_inv = None  # if no permutation, y needs no un-permuting

if args.permute:
    print(f"\nRunning permutation search ({args.permute_trials} trials)...")
    perm_seed = args.permute_seed if args.permute_seed is not None else args.seed
    A_csr, x_full, pi_r_inv, perm_score = best_permutation(
        A_csr, x_full,
        H=H, W=W,
        n_trials=args.permute_trials,
        seed=perm_seed
    )
    t_permute = time.perf_counter()
    print(f"  Best permutation score: {perm_score:.4f}")
    print(f"  Permutation search:     {t_permute - t_ref:.3f}s\n")
else:
    t_permute = t_ref

# Balancing is applied as index REMAPPING during the buffer build below, NOT by
# materializing permuted copies of A (which doubles/triples host memory and OOMs
# the worker on billion-nnz matrices). row_map: old_row -> new_row; col_map:
# old_col -> new_col. Row balancing permutes y, so row_map doubles as pi_r_inv.
row_map = None
col_map = None
if args.balance_rows:
    from grg_gen import balanced_row_perm
    _rp = balanced_row_perm(A_csr.getnnz(axis=1), H)
    row_map = np.empty(num_rows, dtype=np.int32)
    row_map[_rp] = np.arange(num_rows, dtype=np.int32)
    pi_r_inv = row_map
    print(f"  Applied balanced row permutation ({H} groups)")

if args.balance_cols:
    from grg_gen import balanced_col_perm
    _perm = balanced_col_perm(A_csr.getnnz(axis=0), W * args.K)
    col_map = np.empty(num_cols, dtype=np.int32)
    col_map[_perm] = np.arange(num_cols, dtype=np.int32)
    x_full = x_full[_perm]
    print(f"  Applied balanced column permutation ({W * args.K} groups)")

# =============================================================================
# Partition + build per-PE memcpy buffers (VECTORIZED: O(nnz) instead of the old
# O(W*H) per-tile slicing loop, which took minutes at large grids). Produces the
# same per-PE buffers; the order of nonzeros within a PE may differ, which is
# irrelevant to the scatter-add SpMV. Validated to reconstruct A and y = A@x
# exactly against the old loop.
# =============================================================================

def build_memcpy_buffers_vec(indptr, indices, total, x_full,
                             row_map=None, col_map=None, chunk=64_000_000):
    """Chunked, memory-bounded build of the per-PE H2D buffers. Takes CSR
    indptr/indices directly so the caller can free the matrix (incl. its unused
    binary `data` array) first. Processes `chunk` nonzeros at a time (running
    per-PE cursor for slots), so peak memory is ~chunk + the final buffers, not
    ~10 billion-element arrays. Balancing is index remapping (row_map/col_map)."""
    n_pes = W * H

    if RCB:   # one word per nonzero: (row * 4) | ((col * 4) << 16), the byte offsets into y_partial and x_chunk
        assert 4 * rows_per_PE <= 65536 and 4 * cols_per_PE <= 65536, "RCB: byte offsets must fit 16 bits"
        row_indices_flat = np.zeros(max_nnz * n_pes, dtype=np.uint32)
        col_indices_flat = None
    else:
        row_indices_flat = np.zeros(max_nnz * n_pes, dtype=np.int32)
        col_indices_flat = np.zeros(max_nnz * n_pes, dtype=np.int32)
    nnz_count_flat = np.zeros(n_pes, dtype=np.int64)
    cursor = np.zeros(n_pes, dtype=np.int64)   # next free slot per PE

    s = 0
    while s < total:
        e = min(s + chunk, total)
        cols = indices[s:e].astype(np.int64)
        rows = np.searchsorted(indptr, np.arange(s, e), side="right") - 1
        if row_map is not None:
            rows = row_map[rows]
        if col_map is not None:
            cols = col_map[cols]
        py = rows // rows_per_PE
        px = cols // cols_per_PE
        pe = px * H + py
        lrow = (rows - py * rows_per_PE).astype(np.int32)
        lcol = (cols - px * cols_per_PE).astype(np.int32)
        o = np.argsort(pe, kind="stable")
        pe_s = pe[o]
        cnt = np.bincount(pe_s, minlength=n_pes)
        cs = np.zeros(n_pes + 1, dtype=np.int64)
        cs[1:] = np.cumsum(cnt)
        slot = cursor[pe_s] + (np.arange(len(pe), dtype=np.int64) - cs[pe_s])
        flat = slot * n_pes + pe_s
        if RCB:
            row_indices_flat[flat] = (lrow[o].astype(np.uint32) << 2) | (lcol[o].astype(np.uint32) << 18)
        else:
            row_indices_flat[flat] = lrow[o]
            col_indices_flat[flat] = lcol[o]
        cursor += cnt
        nnz_count_flat += cnt
        s = e

    peak = int(nnz_count_flat.max()) if total else 0
    assert peak <= max_nnz, f"max per-PE nnz {peak} > max_nnz={max_nnz}"

    # x_chunk: x_mat[cc, px*H+py] = x_full[px*cols_per_PE + cc]  (same for all py)
    x_chunk_flat = np.zeros(cols_per_PE * n_pes, dtype=np.float32)
    x_pad = np.zeros(W * cols_per_PE, dtype=np.float32)
    x_pad[:num_cols] = x_full.astype(np.float32)
    x_chunk_flat.reshape(cols_per_PE, W, H)[:] = x_pad.reshape(W, cols_per_PE).T[:, :, None]

    y_partial_flat = np.zeros(rows_per_PE * n_pes, dtype=np.float32)
    nnz_count_flat = nnz_count_flat.astype(np.int32)
    return (row_indices_flat, col_indices_flat, nnz_count_flat,
            x_chunk_flat, y_partial_flat), nnz_count_flat


# Extract CSR arrays and free the matrix (esp. the ~unused binary `data` array)
# before building the large H2D buffers, to keep worker-node peak memory down.
_indptr = A_csr.indptr
_indices = A_csr.indices
_nnz = A_csr.nnz
del A_csr
buffers, nnz_counts = build_memcpy_buffers_vec(_indptr, _indices, _nnz, x_full,
                                               row_map, col_map)
del _indices, _indptr   # free CSR arrays before the H2D memcpy (buffers hold the data now)

# Report load balance
print(f"\n  Per-PE nnz:  min={nnz_counts.min()}, max={nnz_counts.max()}, "
      f"mean={nnz_counts.mean():.1f}")
print(f"  Load imbalance (max/mean): {nnz_counts.max() / max(nnz_counts.mean(), 1):.2f}")

t_partition = time.perf_counter()
print(f"  Partition + buffers: {t_partition - t_permute:.3f}s")
t_buffers = t_partition   # folded into one vectorized step

# =============================================================================
# Copy to device
# =============================================================================

def copy_data_to_device(runner, row_indices_flat, col_indices_flat,
                        nnz_count_flat, x_chunk_flat, y_partial_flat):
    nnz_sym = runner.get_id("nnz_count")
    x_sym   = runner.get_id("x_chunk")
    y_sym   = runner.get_id("y_partial")
    if RCB:   # row_indices_flat holds the packed words
        a_arrays = (("rc_indices", runner.get_id("rc_indices"), row_indices_flat, max_nnz),)
    else:
        a_arrays = (("row_indices", runner.get_id("row_indices"), row_indices_flat, max_nnz),
                    ("col_indices", runner.get_id("col_indices"), col_indices_flat, max_nnz))

    # each copy timed separately (blocking): A = the index arrays + nnz counts, then x, then y init
    times = {}
    for name, sym, flat, L in (*a_arrays,
                               ("nnz_count", nnz_sym, nnz_count_flat, 1),
                               ("x_chunk", x_sym, x_chunk_flat, cols_per_PE),
                               ("y_partial", y_sym, y_partial_flat, rows_per_PE)):
        t = time.perf_counter()
        runner.memcpy_h2d(sym, flat, 0, 0, W, H, L,
                          streaming=False, order=MemcpyOrder.COL_MAJOR,
                          data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
        times[name] = (time.perf_counter() - t, flat.nbytes)
    return times


runner = SdkRuntime(args.name, cmaddr=args.cmaddr, suppress_simfab_trace=True)
runner.load()
runner.run()

t_h2d_start = time.perf_counter()
h2d_times = copy_data_to_device(runner, *buffers)
t_h2d_end = time.perf_counter()
print(f"  H2D transfer:     {t_h2d_end - t_h2d_start:.3f}s")
for _n, (_t, _b) in h2d_times.items():
    print(f"    {_n:12s} {_b/1e6:9.3f} MB {_t:9.4f}s")

# =============================================================================
# Launch kernel and read results
# =============================================================================

def launch_and_read_results(runner):
    # 1. Time the kernel execution
    t_launch_start = time.perf_counter()
    runner.launch('spmv_compute', nonblock=False)
    t_launch_end = time.perf_counter()

    # # Tiny probe D2H — should be fast if kernel is done, slow if not
    # probe = np.zeros(W * H, dtype=np.int32)
    # nnz_sym = runner.get_id("nnz_count")
    # runner.memcpy_d2h(probe, nnz_sym, 0, 0, W, H, 1,
    #                 streaming=False, order=MemcpyOrder.COL_MAJOR,
    #                 data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
    # t_probe_end = time.perf_counter()
    # print(f"  Probe D2H:   {t_probe_end - t_launch_end:.4f}s")


    # 2. D2H the full grid, then slice column W-1 on the host
    y_sym = runner.get_id("y_partial")
    y_raw_full = np.zeros(W * H * rows_per_PE, dtype=np.float32)
    runner.memcpy_d2h(y_raw_full, y_sym, 0, 0, W, H, rows_per_PE,
                      streaming=False, order=MemcpyOrder.COL_MAJOR,
                      data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
    t_d2h_end = time.perf_counter()

    # COL_MAJOR interleaved layout: y_raw_full[j * (W*H) + (px*H + py)] = PE(px,py)[j]
    # Reshape to (rows_per_PE, W, H), then pick px = W-1
    y_reshaped = y_raw_full.reshape(rows_per_PE, W, H)
    y_rightmost = y_reshaped[:, W - 1, :]   # shape (rows_per_PE, H)

    # Stack PE rows into the final vector: PE(W-1, 0) rows, then PE(W-1, 1), ...
    y_full = y_rightmost.T.flatten()        # shape (H * rows_per_PE,)

    return y_full[:num_rows], (t_launch_end - t_launch_start), (t_d2h_end - t_launch_end)

_bar_buf = np.zeros(W * H, dtype=np.int32)
def barrier():
    if not args.barrier:
        return 0.0
    t = time.perf_counter()
    runner.memcpy_d2h(_bar_buf, runner.get_id("nnz_count"), 0, 0, W, H, 1, streaming=False,
                      order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
    return time.perf_counter() - t

first_bar_s = barrier()
if args.barrier:
    print(f"  barrier after H2D (1-word D2H from all PEs): {first_bar_s*1e3:.3f} ms")
y_result, time_kernel_only, time_d2h_y = launch_and_read_results(runner)

# =============================================================================
# Read TSC timestamp buffer from all PEs (9 x u16 per PE)
# =============================================================================

def make_u48(w):
    """Combine 3 x u16 words into a 48-bit timestamp."""
    return int(w[0]) + (int(w[1]) << 16) + (int(w[2]) << 32)

time_buf_symbol = runner.get_id("time_buf_u16")

# Allocate 32-bit container for 9 words per PE
time_buf_raw = np.zeros(W * H * 9, dtype=np.uint32)

t_d2h_tsc_start = time.perf_counter()
runner.memcpy_d2h(time_buf_raw, time_buf_symbol, 0, 0, W, H, 9,
                  streaming=False, order=MemcpyOrder.COL_MAJOR,
                  data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
t_d2h_tsc_end = time.perf_counter()

# repeated solves with A resident: x on, y init (the kernel accumulates into y_partial), kernel, y off
rep_rows, rep_y, rep_bar, rep_tsc = [], [], [], []
if args.reps > 0:
    _x_sym, _y_sym = runner.get_id("x_chunk"), runner.get_id("y_partial")
    _tb = np.zeros(W * H * 9, dtype=np.uint32)
    for _r in range(args.reps):
        t_a = time.perf_counter()
        runner.memcpy_h2d(_x_sym, buffers[3], 0, 0, W, H, cols_per_PE, streaming=False,
                          order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
        runner.memcpy_h2d(_y_sym, buffers[4], 0, 0, W, H, rows_per_PE, streaming=False,
                          order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
        rep_bar.append(barrier() if args.barrier_reps else 0.0)
        t_b = time.perf_counter()
        _y, _tk, _td = launch_and_read_results(runner)
        rep_rows.append((t_b - t_a, _tk, _td))
        rep_y.append(_y)
        runner.memcpy_d2h(_tb, time_buf_symbol, 0, 0, W, H, 9, streaming=False,
                          order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
        _w = (_tb.reshape(9, W * H).astype(np.int64) & 0xFFFF)
        rep_tsc.append(int(((_w[6] + (_w[7] << 16) + (_w[8] << 32)) - (_w[0] + (_w[1] << 16) + (_w[2] << 32))).max()))

runner.stop()

time_buf_u16 = time_buf_raw.astype(np.uint16)
n_pes = W * H

cycles_spmv   = np.zeros(n_pes, dtype=np.int64)
cycles_reduce = np.zeros(n_pes, dtype=np.int64)
cycles_total  = np.zeros(n_pes, dtype=np.int64)

for px in range(W):
    for py in range(H):
        pe_idx = px * H + py
        
        # Extract 9 u16 words for this PE from interleaved layout
        pe_words = np.array([time_buf_u16[j * n_pes + pe_idx] for j in range(9)],
                            dtype=np.uint16)
        t_start = make_u48(pe_words[0:3])
        t_mid   = make_u48(pe_words[3:6])
        t_end   = make_u48(pe_words[6:9])
        
        cycles_spmv[pe_idx]   = t_mid - t_start
        cycles_reduce[pe_idx] = t_end - t_mid
        cycles_total[pe_idx]  = t_end - t_start

print(f"\n  TSC cycles per PE (Local SpMV math):")
print(f"    Min:  {int(cycles_spmv.min())}")
print(f"    Max:  {int(cycles_spmv.max())}")
print(f"    Mean: {float(cycles_spmv.mean()):.1f}")

print(f"\n  TSC cycles per PE (Network Reduction):")
print(f"    Min:  {int(cycles_reduce.min())}")
print(f"    Max:  {int(cycles_reduce.max())}")
print(f"    Mean: {float(cycles_reduce.mean()):.1f}")

print(f"\n  TSC cycles per PE (Total compute):")
print(f"    Min:  {int(cycles_total.min())}")
print(f"    Max:  {int(cycles_total.max())}")
print(f"    Mean: {float(cycles_total.mean()):.1f}")

# Bottleneck PE breakdown — find the PE with max T_total and report its
# T_local and T_reduce directly (avoids independent-maxima measurement error)
bottleneck_idx = int(cycles_total.argmax())
bottleneck_px  = bottleneck_idx // H
bottleneck_py  = bottleneck_idx %  H
print(f"\n  Bottleneck PE ({bottleneck_px},{bottleneck_py}) breakdown:")
print(f"    T_local  = {int(cycles_spmv[bottleneck_idx])}")
print(f"    T_reduce = {int(cycles_reduce[bottleneck_idx])}")
print(f"    T_total  = {int(cycles_total[bottleneck_idx])}")

# =============================================================================
# Verify — un-permute y if permutation was applied
# =============================================================================
if pi_r_inv is not None:  # set by --permute or --balance-rows; un-permute y
    y_result = y_result[pi_r_inv]

print()
status = "PASS"
try:
    np.testing.assert_allclose(y_result, y_expected, atol=1e-3, rtol=1e-3)
    print("PASS: y = A @ x verified.")
except AssertionError as e:
    status = "FAIL"
    max_abs = float(np.abs(y_result - y_expected).max())
    nonzero_diffs = int(np.sum(np.abs(y_result - y_expected) > 1e-3))
    print(f"FAIL: {e}")
    print(f"  max abs error:    {max_abs:.6e}")
    print(f"  entries > 1e-3:   {nonzero_diffs} / {num_rows}")

# Machine-readable summary for the sweep drivers (they grep 'RESULT,'). This single
# line is the reliable record: the appliance egress stream can drop the human-readable
# min/max/mean blocks, so full min/mean/max for every metric is carried here. Fields:
# max_nnz, {tl,tr,tt} x {min,mean,max}, status
print(f"RESULT,{max_nnz},"
      f"{int(cycles_spmv.min())},{cycles_spmv.mean():.1f},{int(cycles_spmv.max())},"
      f"{int(cycles_reduce.min())},{cycles_reduce.mean():.1f},{int(cycles_reduce.max())},"
      f"{int(cycles_total.min())},{cycles_total.mean():.1f},{int(cycles_total.max())},{status}")

# End to end (host wall clock, blocking copies): data on + kernel + data off.
A_NAMES = ("rc_indices", "nnz_count") if RCB else ("row_indices", "col_indices", "nnz_count")
a_s = sum(h2d_times[n][0] for n in A_NAMES)
a_b = sum(h2d_times[n][1] for n in A_NAMES)
x_s = h2d_times["x_chunk"][0]; yi_s = h2d_times["y_partial"][0]
first_total = a_s + x_s + yi_s + first_bar_s + time_kernel_only + time_d2h_y
rep_status = "NONE"
if rep_rows:
    ok = []
    for _r, _y in enumerate(rep_y):
        if pi_r_inv is not None:
            _y = _y[pi_r_inv]
        _e = float(np.abs(_y - y_expected).max())
        ok.append(bool(np.allclose(_y, y_expected, atol=1e-3, rtol=1e-3)))
        print(f"  repeat {_r}: x+y-init{'+barrier' if args.barrier_reps else ''} {rep_rows[_r][0]*1e3:.3f} ms "
              f"(barrier {rep_bar[_r]*1e3:.3f}), kernel launch {rep_rows[_r][1]*1e3:.3f} ms, "
              f"y {rep_rows[_r][2]*1e3:.3f} ms, TSC max {rep_tsc[_r]:,} cycles, max abs err {_e:.3e}")
    rep_status = "PASS" if all(ok) else "FAIL"
    tot = np.array(rep_rows).sum(axis=1)
print(f"  end to end (host wall, blocking copies): A {a_s*1e3:.3f} ms ({a_b/1e6:.3f} MB), x {x_s*1e3:.3f} ms, "
      f"y init {yi_s*1e3:.3f} ms, barrier {first_bar_s*1e3:.3f} ms, kernel launch {time_kernel_only*1e3:.3f} ms, y {time_d2h_y*1e3:.3f} ms "
      f"(reads the whole W x H x rows_per_PE y_partial grid) -> first total {first_total*1e3:.3f} ms")
if rep_rows:
    print(f"  per solve with A resident (x + y init + kernel + y), n={len(tot)}: min {tot.min()*1e3:.3f} ms, "
          f"median {np.median(tot)*1e3:.3f} ms; repeats {rep_status}")
# RESULT_E2E,ours,W,H,nnz,A_s,x_s,init_s(y zero + barrier),kernel_s,y_s,first_total_s,solve_min_s,solve_median_s,reps,rep_status
if rep_tsc:
    print(f"RESULT_REPTSC,ours,{W},{H},barrier={int(args.barrier_reps)},tsc_min={min(rep_tsc)},tsc_max={max(rep_tsc)},"
          f"bar_min_ms={min(rep_bar)*1e3:.3f}")
print(f"RESULT_E2E,ours,{W},{H},{int(nnz_counts.sum())},{a_s:.5f},{x_s:.5f},{yi_s + first_bar_s:.5f},{time_kernel_only:.5f},"
      f"{time_d2h_y:.5f},{first_total:.5f},{(tot.min() if rep_rows else float('nan')):.5f},"
      f"{(np.median(tot) if rep_rows else float('nan')):.5f},{len(rep_rows)},{rep_status}")

# =============================================================================
# Timing summary
# =============================================================================
t_total = time.perf_counter()
print()
print("-" * 60)
print(" Timing Summary (Wall Clock)")
print("-" * 60)
print(f"  Matrix load/gen:   {t_matrix - t0:.4f}s")
print(f"  Dense reference:   {t_ref - t_matrix:.4f}s")
if args.permute:
    print(f"  Permutation search:{t_permute - t_ref:.3f}s  ({args.permute_trials} trials)")
print(f"  Partition:         {t_partition - t_permute:.4f}s")
print(f"  Build buffers:     {t_buffers - t_partition:.4f}s")
print(f"  H2D transfer:      {t_h2d_end - t_h2d_start:.4f}s")
print(f"  Kernel launch:     {time_kernel_only:.4f}s")
print(f"  D2H (y_result):    {time_d2h_y:.4f}s")
print(f"  D2H (timestamps):  {t_d2h_tsc_end - t_d2h_tsc_start:.4f}s")
print(f"  Total Script Time: {t_total - t0:.4f}s")