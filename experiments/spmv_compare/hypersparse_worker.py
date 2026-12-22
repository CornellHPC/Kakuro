#!/usr/bin/env cs_python
"""
hypersparse_worker.py — on-appliance driver for Cerebras' spmv-hypersparse
kernel on a matrix we supply (CSR .npz). Mirrors benchmarks/spmv-hypersparse/
run.appliance.py (Apache-2.0, Cerebras Systems) step for step, but uses the
sdkruntimepybind SdkRuntime (SdkLauncher flow) and vectorised host packing.

Prints a RESULT line:
  RESULT,hypersparse,W,H,rows,cols,nnz,max_local_nnz,cycles,us,mem_bytes,x_h2d_s,status
and an end-to-end line (data on + kernel + data off, host wall clock, blocking copies):
  RESULT_E2E,hypersparse,W,H,nnz,A_s,x_s,sync_s,kernel_s,y_s,first_total_s,solve_min_s,solve_median_s,reps,rep_status
  first_total = A + x + sync + kernel + y; solve = x + kernel + y with A resident (repeated --reps times).
Our change vs their run.appliance.py: every memcpy is blocking (theirs: nonblock=True) so each copy
can be timed; device semantics are unchanged.
"""
import argparse
import json
import math
import sys
import time

import numpy as np
import scipy.sparse as sp
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--cmaddr", default=None)
ap.add_argument("--matrix", required=True)
ap.add_argument("--weight-one", action="store_true", help="keep binary values (else random)")
ap.add_argument("--reps", type=int, default=3, help="repeated x H2D + spmv + y D2H (A resident)")
ap.add_argument("--slow-preprocess", action="store_true", help="their pure-Python preprocess.py")
ap.add_argument("--hs-dir", default=None,
                help="local runs: spmv-hypersparse dir holding preprocess.py (appliance: staged into cwd)")
args = ap.parse_args()
if args.hs_dir:
    sys.path.insert(0, args.hs_dir)

from preprocess import preprocess            # noqa: E402  staged from sdk-examples
from memory_usage import memory_per_pe       # noqa: E402  staged from sdk-examples
try:
    from preprocess_fast import preprocess_fast   # noqa: E402  vectorized, identical output (hypersparse_wse3)
except ImportError:
    preprocess_fast = None
sys.stdout.reconfigure(line_buffering=True)


def peak_gb():
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**30 if sys.platform == "darwin" else r / 2**20

with open(f"{args.name}/out.json", encoding="utf-8") as f:
    P = json.load(f)["params"]
W = int(P["pcols"]); H = int(P["prows"])
nrows = int(P["nrows"]); ncols = int(P["ncols"])
max_local_nnz = int(P["max_local_nnz"])
max_local_nnz_cols = int(P["max_local_nnz_cols"])
max_local_nnz_rows = int(P["max_local_nnz_rows"])
local_vec_sz = int(P["local_vec_sz"])
local_out_vec_sz = int(P["local_out_vec_sz"])

t0 = time.perf_counter()
fast = preprocess_fast is not None and not args.slow_preprocess
if fast:
    # memory-lean path for billion-nnz matrices: CSC only, binary values implicit, buffers built
    # directly in the memcpy (COL_MAJOR) order so the flattening below costs no copy
    A_csc = sp.load_npz(args.matrix).tocsc()
    A_csc.sort_indices()
    assert A_csc.shape == (nrows, ncols)
    nnz = A_csc.nnz
    if not args.weight_one:
        np.random.seed(123)
        A_csc = A_csc.astype(np.float32)
        A_csc.data[:] = np.random.rand(nnz).astype(np.float32)
    # x and the reference before the per-PE buffers exist (keeps the peak down at 1-2 B nnz);
    # int8/f32 matrix @ f32 x -> f32 temporaries only
    np.random.seed(0)
    x = np.random.rand(ncols).astype(np.float32)
    y_ref = np.asarray(A_csc @ x, dtype=np.float32)
    print(f"matrix {nrows}x{ncols} nnz={nnz:,} ({time.perf_counter()-t0:.1f}s load + reference); "
          f"preprocess_fast (vectorized, identical to preprocess.py)...")
    vals = None if args.weight_one else A_csc.data
    if args.weight_one:
        A_csc.data = None   # binary: values are implicit 1.0, free the array
    info = preprocess_fast(nrows, ncols, W, H, A_csc.indptr, A_csc.indices,
                           vals=vals, lwh=True, verbose=True)
    del vals
    A_csr = A_csc = None
else:
    A_csr = sp.load_npz(args.matrix).tocsr().astype(np.float32)
    A_csr.sort_indices()
    assert A_csr.shape == (nrows, ncols)
    nnz = A_csr.nnz
    if not args.weight_one:
        np.random.seed(123)
        A_csr.data[:] = np.random.rand(nnz).astype(np.float32)
    A_csc = A_csr.tocsc(copy=True); A_csc.sort_indices()
    print(f"matrix {nrows}x{ncols} nnz={nnz:,}; preprocessing (pure Python, O(nnz))...")
    info = preprocess(nrows, ncols, nnz, W, H, A_csr.indptr, A_csr.indices,
                      A_csc.indptr, A_csc.indices, A_csc.data)
t1 = time.perf_counter()
print(f"  host process peak memory after preprocess: {peak_gb():.1f} GB")
print(f"  preprocess: {t1-t0:.1f}s")
for k, v in (("max_local_nnz", max_local_nnz), ("max_local_nnz_cols", max_local_nnz_cols),
             ("max_local_nnz_rows", max_local_nnz_rows)):
    assert int(info[k]) == v, f"{k}: plan {info[k]} != compile {v}"
mem = memory_per_pe(max_local_nnz, max_local_nnz_cols, max_local_nnz_rows, local_vec_sz, local_out_vec_sz)
print(f"  memory per PE (their model): {mem:,} B")

# ---- vectors (their layouts) ---------------------------------------------------------
if not fast:
    np.random.seed(0)
    x = np.random.rand(ncols).astype(np.float32)
    y_ref = A_csr @ x
del A_csr, A_csc   # the per-PE buffers hold the matrix from here on

def dist_x_to_hwl(x):
    per_col = math.ceil(ncols / W); per_pe = math.ceil(per_col / H)
    assert per_pe == local_vec_sz
    xx = np.append(x, np.ones(per_col * W - ncols, np.float32)).astype(np.float32)
    out = np.zeros((H, W, per_pe), np.float32)
    for c in range(W):
        col = xx[c * per_col:(c + 1) * per_col]
        col = np.append(col, np.ones(per_pe * H - per_col, np.float32)).astype(np.float32)
        out[:, c, :] = col.reshape(H, per_pe)
    return out

def hwl_to_1d(a_hwl, dtype):
    """flat[l*(W*H) + w*H + h] = a[h, w, l]  (their hwl_to_oned_colmajor, vectorised)."""
    a = np.asarray(a_hwl)
    if a.dtype == np.uint16:
        a = a.astype(np.uint32)   # 16-bit memcpy takes u32 containers (order kept: no extra copy below)
    return np.ascontiguousarray(np.transpose(a, (2, 1, 0))).reshape(-1).astype(dtype, copy=False)

def unpad_y(y_hwl):
    per_row = math.ceil(nrows / H); per_pe = math.ceil(per_row / W)
    assert per_pe == local_out_vec_sz
    res = np.zeros(per_row * H, np.float32)
    for r in range(H):
        row = np.concatenate([y_hwl[r, c, :] for c in range(W)])
        res[r * per_row:(r + 1) * per_row] = row[:per_row]
    return res[:nrows]

x_hwl = dist_x_to_hwl(x)

# ---- device -------------------------------------------------------------------------
runner = SdkRuntime(args.name, cmaddr=args.cmaddr, suppress_simfab_trace=True)
runner.load(); runner.run()
status = "FAIL"
try:
    h2d_t = {}
    def h2d(sym, arr_hwl, L, bits):
        dt = MemcpyDataType.MEMCPY_16BIT if bits == 16 else MemcpyDataType.MEMCPY_32BIT
        host_dtype = np.uint32 if bits == 16 else np.float32
        flat = hwl_to_1d(arr_hwl, host_dtype)
        t = time.perf_counter()
        runner.memcpy_h2d(runner.get_id(sym), flat, 0, 0, W, H, L,
                          streaming=False, data_type=dt, order=MemcpyOrder.COL_MAJOR, nonblock=False)
        h2d_t[sym] = (time.perf_counter() - t, W * H * L * (2 if bits == 16 else 4))

    def d2h_y():
        y1 = np.zeros(H * W * local_out_vec_sz, np.float32)
        t = time.perf_counter()
        runner.memcpy_d2h(y1, runner.get_id("y_local_buf"), 0, 0, W, H, local_out_vec_sz, streaming=False,
                          data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.COL_MAJOR, nonblock=False)
        return y1, time.perf_counter() - t

    runner.launch("f_enable_tsc", nonblock=False)
    t_h2d0 = time.perf_counter()
    h2d("mat_vals_buf", info["mat_vals_buf"], max_local_nnz, 32)
    t_x0 = time.perf_counter()
    h2d("x_tx_buf", x_hwl, local_vec_sz, 32)
    t_x1 = time.perf_counter()
    h2d("mat_rows_buf", info["mat_rows_buf"], max_local_nnz, 16)
    h2d("mat_col_idx_buf", info["mat_col_idx_buf"], max_local_nnz_cols, 16)
    h2d("mat_col_loc_buf", info["mat_col_loc_buf"], max_local_nnz_cols, 16)
    h2d("mat_col_len_buf", info["mat_col_len_buf"], max_local_nnz_cols, 16)
    h2d("y_rows_init_buf", info["y_rows_init_buf"], max_local_nnz_rows, 16)
    h2d("local_nnz", info["local_nnz"], 1, 16)
    h2d("local_nnz_cols", info["local_nnz_cols"], 1, 16)
    h2d("local_nnz_rows", info["local_nnz_rows"], 1, 16)
    t_s0 = time.perf_counter()
    runner.launch("f_sync", np.int16(1), nonblock=False)
    t_h2d1 = time.perf_counter()
    sync_s = t_h2d1 - t_s0
    a_s = sum(v[0] for k, v in h2d_t.items() if k != "x_tx_buf")
    a_b = sum(v[1] for k, v in h2d_t.items() if k != "x_tx_buf")
    x_s, x_b = h2d_t["x_tx_buf"]
    print(f"  H2D (all, incl. sync): {t_h2d1-t_h2d0:.4f}s  (x alone: {x_s:.4f}s; sync {sync_s:.4f}s)")
    for k, (tt, bb) in h2d_t.items():
        print(f"    {k:16s} {bb/1e6:9.3f} MB {tt:9.4f}s")

    runner.launch("f_tic", nonblock=False)
    t_k0 = time.perf_counter()
    runner.launch("f_spmv", nonblock=False)
    t_k1 = time.perf_counter()
    runner.launch("f_toc", nonblock=False)
    runner.launch("f_memcpy_timestamps", nonblock=False)

    tb = np.zeros(H * W * 6, np.uint32)
    runner.memcpy_d2h(tb, runner.get_id("time_buf_u16"), 0, 0, W, H, 6, streaming=False,
                      data_type=MemcpyDataType.MEMCPY_16BIT, order=MemcpyOrder.COL_MAJOR, nonblock=False)
    y1, y_s = d2h_y()
    runner.launch("f_reference_timestamps", nonblock=False)
    tr = np.zeros(H * W * 3, np.uint32)
    runner.memcpy_d2h(tr, runner.get_id("time_ref_u16"), 0, 0, W, H, 3, streaming=False,
                      data_type=MemcpyDataType.MEMCPY_16BIT, order=MemcpyOrder.COL_MAJOR, nonblock=False)
    first_total = a_s + x_s + sync_s + (t_k1 - t_k0) + y_s

    # repeated solves with A resident: x on, spmv, y off (their kernel re-inits its state per spmv call)
    rep_rows, rep_err = [], []
    x_flat = hwl_to_1d(x_hwl, np.float32)
    for r in range(args.reps):
        t_a = time.perf_counter()
        runner.memcpy_h2d(runner.get_id("x_tx_buf"), x_flat, 0, 0, W, H, local_vec_sz, streaming=False,
                          data_type=MemcpyDataType.MEMCPY_32BIT, order=MemcpyOrder.COL_MAJOR, nonblock=False)
        t_b = time.perf_counter()
        runner.launch("f_spmv", nonblock=False)
        t_c = time.perf_counter()
        yr, _ = d2h_y()
        t_d = time.perf_counter()
        rep_rows.append((t_b - t_a, t_c - t_b, t_d - t_c))
        rep_err.append(yr)
finally:
    runner.stop()

# ---- timing (their analysis, vectorised) --------------------------------------------
def to_hwl(flat, L):
    return np.reshape(flat, (H, W, L), order="F")

def u48(words):   # words[..., 3] of u16-in-u32
    w = words.astype(np.int64) & 0xFFFF
    return w[..., 0] + (w[..., 1] << 16) + (w[..., 2] << 32)

tbw = to_hwl(tb, 6)
t_start = u48(tbw[..., 0:3]); t_end = u48(tbw[..., 3:6])
t_ref = u48(to_hwl(tr, 3))
py, px = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
t_ref = t_ref - ((W + H - 2) - (px + py))          # propagation-delay correction (theirs)
t_start = t_start - t_ref; t_end = t_end - t_ref
cycles = int(t_end.max() - t_start.min())
us = cycles / 0.85 * 1e-3
bw = ((2 * nnz + H) * 4) / us                      # their "bandwidth" metric, MB/s
print(f"\n  cycles (max end - min start, sync-corrected): {cycles:,}  = {us:.2f} us @850MHz")
print(f"  per-PE cycles: max {int((t_end-t_start).max()):,} mean {float((t_end-t_start).mean()):,.0f}")
print(f"  their bandwidth metric: {bw:.1f} MB/s;  kernel wall (launch, blocking): {t_k1-t_k0:.4f}s")

y = unpad_y(to_hwl(y1, local_out_vec_sz))
err = np.abs(y - y_ref) / np.maximum(1.0, np.abs(y_ref))
status = "PASS" if err.max() < 1e-3 else "FAIL"
print(f"  verify: max rel err {err.max():.3e} -> {status}")
if status != "PASS":
    bad = np.argsort(err)[-5:][::-1]
    for i in bad:
        print(f"    row {i}: device {y[i]:.6g} ref {y_ref[i]:.6g}")
print(f"RESULT,hypersparse,{W},{H},{nrows},{ncols},{nnz},{max_local_nnz},{cycles},{us:.2f},{mem},"
      f"{x_s:.4f},{status}")

rep_status = "NONE"
if rep_rows:
    rep_ok = []
    for r, yr in enumerate(rep_err):
        e = np.abs(unpad_y(to_hwl(yr, local_out_vec_sz)) - y_ref) / np.maximum(1.0, np.abs(y_ref))
        rep_ok.append(bool(e.max() < 1e-3))
        print(f"  repeat {r}: x {rep_rows[r][0]*1e3:.3f} ms, spmv launch {rep_rows[r][1]*1e3:.3f} ms, "
              f"y {rep_rows[r][2]*1e3:.3f} ms, max rel err {e.max():.3e}")
    rep_status = "PASS" if all(rep_ok) else "FAIL"
    tot = np.array(rep_rows).sum(axis=1)
print(f"\n  end to end (host wall, blocking copies): A {a_s*1e3:.3f} ms ({a_b/1e6:.3f} MB), x {x_s*1e3:.3f} ms "
      f"({x_b/1e6:.3f} MB), sync {sync_s*1e3:.3f} ms, spmv launch {(t_k1-t_k0)*1e3:.3f} ms, y {y_s*1e3:.3f} ms "
      f"-> first total {first_total*1e3:.3f} ms")
if rep_rows:
    print(f"  per solve with A resident (x + spmv + y), n={len(tot)}: min {tot.min()*1e3:.3f} ms, "
          f"median {np.median(tot)*1e3:.3f} ms; repeats {rep_status}")
print(f"RESULT_E2E,hypersparse,{W},{H},{nnz},{a_s:.5f},{x_s:.5f},{sync_s:.5f},{t_k1-t_k0:.5f},{y_s:.5f},"
      f"{first_total:.5f},{(tot.min() if rep_rows else float('nan')):.5f},"
      f"{(np.median(tot) if rep_rows else float('nan')):.5f},{len(rep_rows)},{rep_status}")
