#!/usr/bin/env cs_python
"""
run_production.py — Production SpMV runner for Cerebras WSE.

Loads a sparse matrix from a CSR file (.npz or .mtx) and a vector x from
a .npy file, runs SpMV on the device, and writes the result y = A @ x
to an output file.

Usage:
  cs_python run_production.py --name out --matrix A.npz --x x.npy --out y.npy
  cs_python run_production.py --name out --matrix A.mtx --x x.npy --out y.npy
"""

import argparse
import json
import os
import numpy as np
from scipy import sparse
from cerebras.sdk.runtime.sdkruntimepybind import (
    SdkRuntime, MemcpyDataType, MemcpyOrder
)

# =============================================================================
# Argument parsing
# =============================================================================
parser = argparse.ArgumentParser()
parser.add_argument("--name",   required=True, help="Compile output dir")
parser.add_argument("--cmaddr", default=None,  help="IP:port for CS system")
parser.add_argument("--matrix", required=True,
                    help="Path to sparse matrix file (.npz or .mtx)")
parser.add_argument("--x",      required=True,
                    help="Path to input vector file (.npy)")
parser.add_argument("--out",    required=True,
                    help="Path to write output vector y (.npy)")
args = parser.parse_args()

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

# =============================================================================
# Load matrix and vector
# =============================================================================

def load_csr_from_file(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npz":
        A = sparse.load_npz(path)
    elif ext == ".mtx":
        from scipy.io import mmread
        A = mmread(path)
    else:
        raise ValueError(f"Unsupported file type: {ext} (use .npz or .mtx)")
    return A.tocsr().astype(np.float32)


A_csr = load_csr_from_file(args.matrix)
assert A_csr.shape == (num_rows, num_cols), (
    f"Matrix shape {A_csr.shape} != compile-time ({num_rows}, {num_cols})")

x_full = np.load(args.x).astype(np.float32)
assert x_full.shape == (num_cols,), (
    f"x vector length {x_full.shape[0]} != num_cols={num_cols}")

# =============================================================================
# Partition into per-PE tiles
# =============================================================================

def partition_into_tiles(A_csr):
    tiles = {}
    for px in range(W):
        for py in range(H):
            col_start = px * cols_per_PE
            col_end   = min(col_start + cols_per_PE, num_cols)
            row_start = py * rows_per_PE
            row_end   = min(row_start + rows_per_PE, num_rows)

            tile = A_csr[row_start:row_end, col_start:col_end].tocoo()

            rows_local = tile.row.astype(np.int16)
            cols_local = tile.col.astype(np.int16)
            nnz = len(rows_local)
            assert nnz <= max_nnz, (
                f"PE ({px},{py}) has {nnz} nnz > max_nnz={max_nnz}")

            tiles[(px, py)] = {
                'rows': rows_local, 'cols': cols_local, 'nnz': nnz
            }
    return tiles


tiles = partition_into_tiles(A_csr)

# =============================================================================
# Build flat memcpy buffers
# =============================================================================

def build_memcpy_buffers(tiles, x_full):
    n_pes = W * H

    row_indices_flat = np.zeros(n_pes * max_nnz,    dtype=np.int16)
    col_indices_flat = np.zeros(n_pes * max_nnz,    dtype=np.int16)
    nnz_count_flat   = np.zeros(n_pes,               dtype=np.int16)
    x_chunk_flat     = np.zeros(n_pes * cols_per_PE, dtype=np.float32)
    y_partial_flat   = np.zeros(n_pes * rows_per_PE, dtype=np.float32)

    for px in range(W):
        col_start = px * cols_per_PE
        col_end   = min(col_start + cols_per_PE, num_cols)
        x_slice   = x_full[col_start:col_end].astype(np.float32)

        for py in range(H):
            pe_idx = px * H + py
            t = tiles[(px, py)]
            n = t['nnz']

            base_nnz = pe_idx * max_nnz
            row_indices_flat[base_nnz : base_nnz + n] = t['rows']
            col_indices_flat[base_nnz : base_nnz + n] = t['cols']
            nnz_count_flat[pe_idx] = n

            base_x = pe_idx * cols_per_PE
            x_chunk_flat[base_x : base_x + len(x_slice)] = x_slice

    return (row_indices_flat, col_indices_flat, nnz_count_flat,
            x_chunk_flat, y_partial_flat)


buffers = build_memcpy_buffers(tiles, x_full)

# =============================================================================
# Copy to device
# =============================================================================

def copy_data_to_device(runner, row_indices_flat, col_indices_flat,
                        nnz_count_flat, x_chunk_flat, y_partial_flat):
    ri_sym  = runner.get_id("row_indices")
    ci_sym  = runner.get_id("col_indices")
    nnz_sym = runner.get_id("nnz_count")
    x_sym   = runner.get_id("x_chunk")
    y_sym   = runner.get_id("y_partial")

    runner.memcpy_h2d(ri_sym,  row_indices_flat, 0, 0, W, H, max_nnz,
                      streaming=False, order=MemcpyOrder.COL_MAJOR,
                      data_type=MemcpyDataType.MEMCPY_16BIT, nonblock=False)
    runner.memcpy_h2d(ci_sym,  col_indices_flat, 0, 0, W, H, max_nnz,
                      streaming=False, order=MemcpyOrder.COL_MAJOR,
                      data_type=MemcpyDataType.MEMCPY_16BIT, nonblock=False)
    runner.memcpy_h2d(nnz_sym, nnz_count_flat,   0, 0, W, H, 1,
                      streaming=False, order=MemcpyOrder.COL_MAJOR,
                      data_type=MemcpyDataType.MEMCPY_16BIT, nonblock=False)
    runner.memcpy_h2d(x_sym,   x_chunk_flat,     0, 0, W, H, cols_per_PE,
                      streaming=False, order=MemcpyOrder.COL_MAJOR,
                      data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
    runner.memcpy_h2d(y_sym,   y_partial_flat,   0, 0, W, H, rows_per_PE,
                      streaming=False, order=MemcpyOrder.COL_MAJOR,
                      data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)


runner = SdkRuntime(args.name, cmaddr=args.cmaddr, suppress_simfab_trace=True)
runner.load()
runner.run()

copy_data_to_device(runner, *buffers)

# =============================================================================
# Launch kernel and read results
# =============================================================================

runner.launch('spmv_compute', nonblock=False)

y_sym = runner.get_id("y_partial")
y_raw = np.zeros(H * rows_per_PE, dtype=np.float32)
runner.memcpy_d2h(y_raw, y_sym, W - 1, 0, 1, H, rows_per_PE,
                  streaming=False, order=MemcpyOrder.COL_MAJOR,
                  data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)

runner.stop()

# Reconstruct y in row order
y_full = np.zeros(H * rows_per_PE, dtype=np.float32)
for py in range(H):
    src_start = py * rows_per_PE
    dst_start = py * rows_per_PE
    y_full[dst_start : dst_start + rows_per_PE] = \
        y_raw[src_start : src_start + rows_per_PE]

y_result = y_full[:num_rows]

# =============================================================================
# Write output
# =============================================================================
np.save(args.out, y_result)
print(f"Wrote y ({y_result.shape[0]} elements) to {args.out}")
