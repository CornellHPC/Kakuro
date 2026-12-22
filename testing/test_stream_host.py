#!/usr/bin/env python3
"""test_stream_host.py — host checks for spmv_stream/ (no SDK): buffers sorted per PE, the kernel
emulator reproduces y = A x, every PE's cursor ends at its nnz, and the stream host-array orders
round-trip. Small sizes only (runs in seconds).

  python3 test_stream_host.py
"""

import math
import numpy as np
from scipy import sparse
from stream_buffers import (build_buffers, check_sorted, emulate, x_stream_array, y_from_stream,
                            row_bits_for, gap_max, max_words_for, pack_buffers, emulate_packed,
                            band_rows, band_array)


def one(W, H, rows, cols, density, seed, chunk, balance=False):
    rng = np.random.default_rng(seed)
    A = sparse.random(rows, cols, density=density, format="csr", random_state=seed, dtype=np.float32)
    A.data[:] = 1.0
    R, C = math.ceil(rows / H), math.ceil(cols / W)
    row_map = col_map = None
    x = rng.random(cols).astype(np.float32)
    y_ref = A @ x.astype(np.float64)
    x_dev = x
    if balance:   # same remapping style as the driver (row_map = inverse perm; x permuted)
        rp = rng.permutation(rows); row_map = np.empty(rows, np.int64); row_map[rp] = np.arange(rows)
        cp = rng.permutation(cols); col_map = np.empty(cols, np.int64); col_map[cp] = np.arange(cols)
        x_dev = x[cp]
    # per-PE nnz bound
    r = A.tocoo()
    rr = row_map[r.row] if row_map is not None else r.row
    cc = col_map[r.col] if col_map is not None else r.col
    max_nnz = max(1, int(np.bincount((cc // C) * H + rr // R, minlength=W * H).max()))
    row_f, col_f, nnz = build_buffers(A.indptr, A.indices, A.nnz, W, H, R, C, max_nnz, row_map, col_map,
                                      chunk=chunk, pe_block=3)
    check_sorted(col_f, nnz, W * H, max_nnz, sample=W * H)
    assert int(nnz.sum()) == A.nnz
    x_pad = np.zeros(W * C, np.float32); x_pad[:cols] = x_dev
    for order in ("row", "col"):   # the host array must deliver PE px's C values in column order
        xs = x_stream_array(x_pad, W, C, order)
        back = xs if order == "row" else xs.reshape(C, W).T.ravel()
        assert np.array_equal(back, x_pad)
    pk = []
    y, cur_ok = emulate(row_f, col_f, nnz, x_pad, W, H, R, C, max_nnz)
    assert cur_ok.all(), "cursor did not end at nnz on some PE"
    for order in ("row", "col"):
        buf = y.astype(np.float32) if order == "row" else y.reshape(H, R).T.ravel().astype(np.float32)
        yy = y_from_stream(buf, H, R, order)[:rows]
        if row_map is not None:
            yy = yy[row_map]
        assert np.allclose(yy, y_ref, rtol=1e-5, atol=1e-5), (W, H, order, np.abs(yy - y_ref).max())
    # packed format (spmv_stream2): natural row field, then forced wide row field (tiny gap field ->
    # many escapes)
    for rb in sorted({row_bits_for(R), 12, 14}):
        if R > (1 << rb) - 1:
            continue
        mw = max_words_for(max_nnz, C, rb)
        a, n_ent, n_esc = pack_buffers(row_f, col_f, nnz, W, H, max_nnz, rb, mw, pe_block=2)
        assert (n_ent <= 2 * mw).all()
        yp, okp = emulate_packed(a, x_pad, W, H, R, C, mw, rb)
        assert okp.all(), f"packed cursor mismatch rb={rb}"
        yy = yp[:rows]
        if row_map is not None:
            yy = yy[row_map]
        assert np.allclose(yy, y_ref, rtol=1e-5, atol=1e-5), (W, H, rb, np.abs(yy - y_ref).max())
        pk.append(f"rb={rb}(gm={gap_max(rb)},esc={n_esc},words={mw})")
        # bands: concatenating band ROIs (COL_MAJOR per band) covers every PE word exactly once
        L = mw + 1
        for nb in (1, 2, 3):
            seen = np.zeros(L * W * H, dtype=np.int64)
            full = a.reshape(L, W, H)
            for y0, y1 in band_rows(H, nb):
                b = band_array(a, L, W, H, y0, y1).reshape(L, W, y1 - y0)
                assert np.array_equal(b, full[:, :, y0:y1])
                seen.reshape(L, W, H)[:, :, y0:y1] += 1
            assert (seen == 1).all()
    print(f"  W={W} H={H} {rows}x{cols} nnz={A.nnz} R={R} C={C} max_nnz={max_nnz} chunk={chunk} "
          f"balance={balance}: OK; packed {' '.join(pk)}")


def x_groups_check():
    """x ingress groups (multi-row x): cover every column once, contiguous, rows in range, distinct row bands,
    and the full-wafer XB = 16 rows sit at the band centres (no i16 overflow in the CSL rule)."""
    from stream_buffers import x_band_groups, x_entry_row
    for W, H in ((1, 1), (4, 3), (5, 1), (8, 8), (17, 5), (755, 1170)):
        for XB in sorted({1, 2, 3, 4, 8, 16, W} & set(range(1, W + 1))):
            gs = x_band_groups(W, H, XB)
            cols = [px for c0, c1, _ in gs for px in range(c0, c1)]
            assert cols == list(range(W)), (W, H, XB)
            assert all(0 <= r < H for _, _, r in gs)
            assert max(c1 - c0 for c0, c1, _ in gs) - min(c1 - c0 for c0, c1, _ in gs) <= 1
            if XB == 1:
                assert gs == [(0, W, 0)]
            else:      # band centres: row r lies in band g = [g*H/XB, (g+1)*H/XB)
                assert all(g * H // XB <= r < -(-(g + 1) * H // XB) for g, (_, _, r) in enumerate(gs)), (W, H, XB, gs)
    rows = [r for _, _, r in x_band_groups(755, 1170, 16)]
    assert rows == [((2 * g + 1) * 1170) // 32 for g in range(16)] and max((2 * g + 1) * 1170 for g in range(16)) > 32767
    print(f"  x ingress groups: OK (755x1170 XB=16 rows {rows})")


if __name__ == "__main__":
    x_groups_check()
    for args in [(1, 1, 7, 9, 0.3, 1, 1000), (1, 4, 30, 11, 0.2, 2, 7), (5, 1, 9, 40, 0.2, 3, 5),
                 (4, 3, 50, 70, 0.05, 4, 13), (6, 5, 101, 203, 0.02, 5, 50), (8, 8, 300, 900, 0.01, 6, 977)]:
        one(*args)
    one(4, 3, 50, 70, 0.05, 7, 9, balance=True)
    one(8, 8, 300, 900, 0.01, 8, 300, balance=True)
    one(2, 2, 40, 4000, 0.004, 9, 1000)        # long column runs: escapes even at the natural row field
    print("all OK")
