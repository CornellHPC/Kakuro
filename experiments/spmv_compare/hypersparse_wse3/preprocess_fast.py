"""
preprocess_fast.py — vectorized drop-in for Cerebras' preprocess.py (spmv-hypersparse, v1.4.0).

Produces the same per-PE arrays, element for element (checked by test_preprocess_fast.py against
preprocess.py), without per-nonzero Python loops: theirs costs ~25 us/nnz (about an hour for the
paper's 145 M-nnz strong matrix, half a day for the 1.94 B-nnz weak one). Host-side only; the kernel
and its input format are unchanged.

Differences from preprocess.py, none of which change the arrays' contents:
* takes only the CSC arrays (theirs also takes CSR, which it uses only to find each block's nonzero
  rows; those are the distinct rows of the block's CSC entries);
* `vals=None` means all values 1.0 (binary matrices: no value array needed);
* `lwh=True` stores every per-PE array in the memcpy (COL_MAJOR) order, i.e. a C-contiguous
  (L, fabx, faby) buffer returned as a (faby, fabx, L) view, so the driver's transpose to the
  flat layout costs no copy (needed at 1-2 billion nonzeros);
* `rows_dtype` lets the caller keep the u16 arrays in a wider container;
* `counts_only=True` returns just the three maxima (compile parameters).

Per block Aij = PE(px = col block, py = row block), as in preprocess.py:
  local_nnz, local_nnz_cols, local_nnz_rows   counts
  y_rows_init_buf[: nzrows]   local indices of the block's nonzero rows, ascending
  mat_col_idx_buf[: nzcols]   local indices of the block's nonzero columns, ascending
  mat_col_len_buf[: nzcols]   nonzeros per nonzero column
  mat_col_loc_buf[: nzcols]   exclusive prefix sum of mat_col_len_buf
  mat_rows_buf[: nnz]         per nonzero (column-major, rows ascending): position of its row in y_rows
  mat_vals_buf[: nnz]         per nonzero: value
"""
import time

import numpy as np


def _blocks(ncols, nrows, fabx, faby):
    bx = (ncols + fabx - 1) // fabx
    by = (nrows + faby - 1) // faby
    return bx, by


def _alloc(faby, fabx, L, dtype, lwh):
    if lwh:
        return np.zeros((L, fabx, faby), dtype=dtype).transpose(2, 1, 0)
    return np.zeros((faby, fabx, L), dtype=dtype)


def preprocess_fast(nrows, ncols, fabx, faby, cscColPtr, cscRowInd, vals=None, lwh=False,
                    rows_dtype=np.uint16, verbose=False, counts_only=False):
    t0 = time.perf_counter()
    cscColPtr = np.asarray(cscColPtr, dtype=np.int64)
    nnz = int(cscColPtr[ncols])
    assert cscColPtr[0] == 0, "CSC must be base-0"
    bx, by = _blocks(ncols, nrows, fabx, faby)

    # pass 1: per-block counts (to size the buffers)
    local_nnz = np.zeros((faby, fabx), np.int64)
    local_nzcols = np.zeros((faby, fabx), np.int64)
    local_nzrows = np.zeros((faby, fabx), np.int64)
    for cb in range(fabx):
        c0 = cb * bx
        c1 = min(ncols, c0 + bx)
        if c0 >= c1:
            continue
        s, e = cscColPtr[c0], cscColPtr[c1]
        if s == e:
            continue
        rows = np.asarray(cscRowInd[s:e])
        rb = rows // by
        local_nnz[:, cb] = np.bincount(rb, minlength=faby)
        cl = np.repeat(np.arange(c1 - c0, dtype=np.int64), np.diff(cscColPtr[c0:c1 + 1]))
        key = np.unique(rb.astype(np.int64) * bx + cl)          # distinct (row block, column)
        local_nzcols[:, cb] = np.bincount(key // bx, minlength=faby)
        u = np.unique(rows)                                     # distinct rows
        local_nzrows[:, cb] = np.bincount(u // by, minlength=faby)

    max_local_nnz = int(local_nnz.max())
    max_local_nnz_cols = int(local_nzcols.max())
    max_local_nnz_rows = int(local_nzrows.max())
    u16max = np.iinfo(np.uint16).max
    assert max_local_nnz < u16max, "LOCAL NUMBER OF NONZEROS WILL OVERFLOW, TRY USING A LARGER FABRIC"
    assert max_local_nnz_cols < u16max, "LOCAL NUMBER OF NZCOLS WILL OVERFLOW, TRY USING A LARGER FABRIC"
    assert max_local_nnz_rows < u16max, "LOCAL NUMBER OF NZROWS WILL OVERFLOW, TRY USING A LARGER FABRIC"
    if verbose:
        print(f"  preprocess_fast pass 1: {time.perf_counter()-t0:.1f}s  max nnz/cols/rows "
              f"{max_local_nnz}/{max_local_nnz_cols}/{max_local_nnz_rows}", flush=True)

    if counts_only:   # sizes for the compile parameters, no buffers
        return dict(nrows=nrows, ncols=ncols, nnz=nnz, max_local_nnz=np.int32(max_local_nnz),
                    max_local_nnz_cols=np.int32(max_local_nnz_cols),
                    max_local_nnz_rows=np.int32(max_local_nnz_rows))

    # pass 2: fill
    A_vals = _alloc(faby, fabx, max_local_nnz, np.float32, lwh)
    A_rows = _alloc(faby, fabx, max_local_nnz, rows_dtype, lwh)
    A_colloc = _alloc(faby, fabx, max_local_nnz_cols, rows_dtype, lwh)
    A_collen = _alloc(faby, fabx, max_local_nnz_cols, rows_dtype, lwh)
    A_colidx = _alloc(faby, fabx, max_local_nnz_cols, rows_dtype, lwh)
    y_rows = _alloc(faby, fabx, max_local_nnz_rows, rows_dtype, lwh)
    for cb in range(fabx):
        c0 = cb * bx
        c1 = min(ncols, c0 + bx)
        if c0 >= c1:
            continue
        s, e = cscColPtr[c0], cscColPtr[c1]
        if s == e:
            continue
        rows = np.asarray(cscRowInd[s:e]).astype(np.int64)
        cl = np.repeat(np.arange(c1 - c0, dtype=np.int64), np.diff(cscColPtr[c0:c1 + 1]))
        rb = rows // by
        # group by row block, keeping CSC order (column, then row) inside each block
        order = np.argsort(rb.astype(np.int16) if faby < 32768 else rb, kind="stable")
        rb_s, rows_s, cl_s = rb[order], rows[order], cl[order]
        cnt = np.bincount(rb, minlength=faby)
        bstart = np.concatenate(([0], np.cumsum(cnt)[:-1]))
        k = np.arange(rb_s.size, dtype=np.int64) - bstart[rb_s]          # position inside the block
        # rows: rank of each entry's row among the block's distinct rows
        u = np.unique(rows)
        ub = u // by
        ustart = np.searchsorted(ub, np.arange(faby))
        rank = np.searchsorted(u, rows_s) - ustart[rb_s]
        A_rows[rb_s, cb, k] = rank
        if vals is None:
            A_vals[rb_s, cb, k] = 1.0
        else:
            A_vals[rb_s, cb, k] = np.asarray(vals[s:e])[order]
        uj = np.arange(u.size, dtype=np.int64) - ustart[ub]
        y_rows[ub, cb, uj] = u - ub * by
        # columns: a new column starts where the block or the local column changes
        newc = np.ones(rb_s.size, dtype=bool)
        newc[1:] = (rb_s[1:] != rb_s[:-1]) | (cl_s[1:] != cl_s[:-1])
        starts = np.flatnonzero(newc)
        lens = np.diff(np.append(starts, rb_s.size))
        crb = rb_s[starts]
        cstart_blk = np.searchsorted(crb, np.arange(faby))
        cpos = np.arange(starts.size, dtype=np.int64) - cstart_blk[crb]
        A_colidx[crb, cb, cpos] = cl_s[starts]
        A_collen[crb, cb, cpos] = lens
        A_colloc[crb, cb, cpos] = k[starts]
        if verbose and (cb % 100 == 0 or cb == fabx - 1):
            print(f"  preprocess_fast pass 2: column block {cb + 1}/{fabx}  {time.perf_counter()-t0:.1f}s",
                  flush=True)

    info = dict(nrows=nrows, ncols=ncols, nnz=nnz,
                max_local_nnz=np.int32(max_local_nnz), max_local_nnz_cols=np.int32(max_local_nnz_cols),
                max_local_nnz_rows=np.int32(max_local_nnz_rows),
                mat_vals_buf=A_vals, mat_rows_buf=A_rows, mat_col_loc_buf=A_colloc,
                mat_col_len_buf=A_collen, mat_col_idx_buf=A_colidx, y_rows_init_buf=y_rows,
                local_nnz=local_nnz.astype(np.uint16)[:, :, None],
                local_nnz_cols=local_nzcols.astype(np.uint16)[:, :, None],
                local_nnz_rows=local_nzrows.astype(np.uint16)[:, :, None])
    if verbose:
        print(f"  preprocess_fast done: {time.perf_counter()-t0:.1f}s for {nnz:,} nnz", flush=True)
    return info
