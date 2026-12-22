"""stream_buffers.py — host-side A buffers and a kernel emulator for spmv_stream/.

build_buffers: per-PE A arrays in copy-mode COL_MAJOR layout (flat[slot * n_pes + pe],
pe = px * H + py), each PE's nonzeros sorted by local column, because the kernel walks them
once per solve while x values arrive in column order.

emulate: replays the kernel on those buffers (per PE: walk columns 0..C-1 with a cursor, then
sum partials along each PE row) — used by test_stream_host.py and as a reference for bugs.
"""

import numpy as np


def build_buffers(indptr, indices, total, W, H, R, C, max_nnz, row_map=None, col_map=None,
                  chunk=64_000_000, pe_block=None):
    n_pes = W * H
    row_f = np.zeros(max_nnz * n_pes, dtype=np.int32)
    col_f = np.zeros(max_nnz * n_pes, dtype=np.int32)
    nnz = np.zeros(n_pes, dtype=np.int64)
    s = 0
    while s < total:
        e = min(s + chunk, total)
        cols = indices[s:e].astype(np.int64)
        rows = np.searchsorted(indptr, np.arange(s, e), side="right") - 1
        if row_map is not None:
            rows = row_map[rows]
        if col_map is not None:
            cols = col_map[cols]
        py = rows // R
        px = cols // C
        pe = px * H + py
        o = np.argsort(pe, kind="stable")
        pe_s = pe[o]
        cnt = np.bincount(pe_s, minlength=n_pes)
        cs = np.zeros(n_pes + 1, dtype=np.int64)
        cs[1:] = np.cumsum(cnt)
        slot = nnz[pe_s] + (np.arange(len(pe), dtype=np.int64) - cs[pe_s])
        assert slot.max(initial=0) < max_nnz, f"per-PE nnz > max_nnz={max_nnz}"
        flat = slot * n_pes + pe_s
        row_f[flat] = (rows - py * R)[o].astype(np.int32)
        col_f[flat] = (cols - px * C)[o].astype(np.int32)
        nnz += cnt
        s = e

    # per-PE sort by local column, in blocks of PEs (bounded memory); padding slots get key C
    r2 = row_f.reshape(max_nnz, n_pes)
    c2 = col_f.reshape(max_nnz, n_pes)
    B = pe_block or max(1, 40_000_000 // max(max_nnz, 1))
    slots = np.arange(max_nnz, dtype=np.int64)[None, :]
    for p0 in range(0, n_pes, B):
        p1 = min(p0 + B, n_pes)
        cb = np.ascontiguousarray(c2[:, p0:p1].T)
        rb = np.ascontiguousarray(r2[:, p0:p1].T)
        pad = slots >= nnz[p0:p1, None]
        o = np.argsort(np.where(pad, C, cb), axis=1, kind="stable")
        cb = np.take_along_axis(cb, o, axis=1)
        rb = np.take_along_axis(rb, o, axis=1)
        cb[np.take_along_axis(pad, o, axis=1)] = 0
        c2[:, p0:p1] = cb.T
        r2[:, p0:p1] = rb.T
    return row_f, col_f, nnz.astype(np.int32)


def check_sorted(col_f, nnz, n_pes, max_nnz, sample=64):
    c2 = col_f.reshape(max_nnz, n_pes)
    for pe in np.unique(np.linspace(0, n_pes - 1, min(n_pes, sample)).astype(np.int64)):
        n = int(nnz[pe])
        if n > 1:
            assert np.all(np.diff(c2[:n, pe]) >= 0), f"PE {pe} not sorted by column"


def x_entry_row(px, W, H, XB):
    """Row where column px's x enters (same rule as spmv_stream2/layout.csl and pe_program.csl)."""
    if XB == 1:
        return 0
    g = (px * XB) // W
    return ((2 * g + 1) * H) // (2 * XB)


def x_band_groups(W, H, XB):
    """x ingress groups: list of (c0, c1, row): columns [c0, c1) stream into row `row`. Group g holds the px with
    px*XB // W == g (contiguous, sizes differ by at most one)."""
    groups = []
    for g in range(XB):
        cols = [px for px in range(W) if (px * XB) // W == g]
        assert cols and cols == list(range(cols[0], cols[-1] + 1)), (W, XB, g)
        row = x_entry_row(cols[0], W, H, XB)
        assert all(x_entry_row(px, W, H, XB) == row for px in cols) and 0 <= row < H
        groups.append((cols[0], cols[-1] + 1, row))
    return groups


def x_stream_array(x_pad, W, C, order):
    """Host array for memcpy_h2d streaming into ROI (0,0,W,1), C values per PE."""
    return x_pad if order == "row" else np.ascontiguousarray(x_pad.reshape(W, C).T).ravel()


def y_from_stream(buf, H, R, order):
    """y (padded, H*R) from memcpy_d2h streaming of ROI (W-1,0,1,H), R values per PE."""
    return buf if order == "row" else buf.reshape(R, H).T.ravel()


def emulate(row_f, col_f, nnz, x_pad, W, H, R, C, max_nnz):
    """Kernel replay: returns y (H*R) and per-PE (cursor_end, solves_ok)."""
    n_pes = W * H
    r2 = row_f.reshape(max_nnz, n_pes)
    c2 = col_f.reshape(max_nnz, n_pes)
    y = np.zeros((H, R), dtype=np.float64)
    cursor_ok = np.zeros(n_pes, dtype=bool)
    for px in range(W):
        xs = x_pad[px * C:(px + 1) * C]
        for py in range(H):
            pe = px * H + py
            n = int(nnz[pe])
            yp = np.zeros(R, dtype=np.float64)
            k = 0
            for c in range(C):          # one data-task activation per x value
                while k < n and c2[k, pe] == c:
                    yp[r2[k, pe]] += xs[c]
                    k += 1
            cursor_ok[pe] = (k == n)
            y[py] += yp                 # row reduce (order of adds differs on device; f32 there)
    return y.ravel(), cursor_ok


# ----------------------------------------------------------------------------- packed A (spmv_stream2)
# Entry (16 bits) = (gap << rb) | row, nonzeros sorted by local column; gap = column - previous
# entry's column (first from column 0); row == 2^rb - 1 marks an escape (advance column, no add).
# Words: per PE, word 0 = entry count n, entry k in word 1 + k//2 (low half even k, high half odd k).

def row_bits_for(R):
    """Smallest row field that leaves the all-ones value free for the escape (R <= 2^rb - 1)."""
    import math
    return max(1, int(math.ceil(math.log2(R + 1))))


def gap_max(rb):
    return (1 << (16 - rb)) - 1


def max_words_for(max_nnz, C, rb):
    """Packed words per PE (excluding the count word). Escapes per PE <= (C-1) // gap_max(rb),
    because the gaps of one PE sum to its last column <= C-1."""
    ent = max_nnz + (C - 1) // gap_max(rb)
    return (ent + 1) // 2


def pack_buffers(row_f, col_f, nnz, W, H, max_nnz, rb, max_words, pe_block=None):
    """From build_buffers' column-sorted arrays: a_flat (COL_MAJOR, (1 + max_words) words per PE)
    and n_ent per PE (entries incl. escapes)."""
    n_pes = W * H
    L = max_words + 1
    gm, esc = gap_max(rb), (1 << rb) - 1
    a = np.zeros(L * n_pes, dtype=np.uint32)
    a2 = a.reshape(L, n_pes)
    r2 = row_f.reshape(max_nnz, n_pes)
    c2 = col_f.reshape(max_nnz, n_pes)
    n_ent = np.zeros(n_pes, dtype=np.int64)
    E = 2 * max_words
    B = pe_block or max(1, 20_000_000 // max(E, 1))
    slots = np.arange(max_nnz, dtype=np.int64)[None, :]
    n_esc_total = 0
    for p0 in range(0, n_pes, B):
        p1 = min(p0 + B, n_pes)
        cb = c2[:, p0:p1].T.astype(np.int64)
        rw = r2[:, p0:p1].T.astype(np.int64)
        valid = slots < nnz[p0:p1, None]
        assert (rw[valid] < esc).all(), "row >= escape marker; rb too small"
        prev = np.concatenate([np.zeros((p1 - p0, 1), np.int64), cb[:, :-1]], axis=1)
        g = np.where(valid, cb - prev, 0)
        assert (g >= 0).all(), "columns not sorted within a PE"
        nesc = np.where(g > 0, (g - 1) // gm, 0)
        ent = np.zeros((p1 - p0, E), dtype=np.uint32)
        has = nesc.sum(axis=1) > 0
        plain = ~has
        if plain.any():
            ev = ((g[plain] << rb) | rw[plain]).astype(np.uint32)
            ev[~valid[plain]] = 0
            ent[plain, :max_nnz] = ev
            n_ent[p0:p1][plain] = nnz[p0:p1][plain]
        for i in np.flatnonzero(has):          # rare: PEs with column gaps > gm
            lst = []
            for s in range(int(nnz[p0 + i])):
                gi, ne = int(g[i, s]), int(nesc[i, s])
                lst += [(gm << rb) | esc] * ne
                lst.append(((gi - ne * gm) << rb) | int(rw[i, s]))
            assert len(lst) <= E, (len(lst), E)
            ent[i, :len(lst)] = lst
            n_ent[p0 + i] = len(lst)
            n_esc_total += int(nesc[i].sum())
        words = ent[:, 0::2] | (ent[:, 1::2] << 16)
        a2[0, p0:p1] = n_ent[p0:p1].astype(np.uint32)
        a2[1:, p0:p1] = words.T
    return a, n_ent, n_esc_total


def emulate_packed(a_flat, x_pad, W, H, R, C, max_words, rb):
    """Replays spmv_stream2's recv_x loop (column cursor, escapes) on the packed words."""
    n_pes = W * H
    L = max_words + 1
    a2 = a_flat.reshape(L, n_pes)
    esc = (1 << rb) - 1
    y = np.zeros((H, R), dtype=np.float64)
    cursor_ok = np.zeros(n_pes, dtype=bool)
    for px in range(W):
        xs = x_pad[px * C:(px + 1) * C]
        for py in range(H):
            pe = px * H + py
            n = int(a2[0, pe])
            k, base = 0, 0
            yp = np.zeros(R, dtype=np.float64)
            for c in range(C):
                while k < n:
                    w = int(a2[1 + (k >> 1), pe])
                    e = (w >> 16) if (k & 1) else (w & 0xFFFF)
                    col = base + (e >> rb)
                    if col != c:
                        break
                    base = col
                    k += 1
                    r = e & esc
                    if r != esc:
                        yp[r] += xs[c]
            cursor_ok[pe] = (k == n)
            y[py] += yp
    return y.ravel(), cursor_ok


def band_rows(H, nb):
    """nb contiguous bands of PE rows: [(y0, y1), ...]."""
    nb = max(1, min(nb, H))
    edges = np.linspace(0, H, nb + 1).round().astype(int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(nb) if edges[i + 1] > edges[i]]


def band_array(flat, L, W, H, y0, y1):
    """Host array for an ROI (0, y0, W, y1-y0) in COL_MAJOR order from a full-grid COL_MAJOR array."""
    if y0 == 0 and y1 == H:
        return flat
    return np.ascontiguousarray(flat.reshape(L, W, H)[:, :, y0:y1]).ravel()
