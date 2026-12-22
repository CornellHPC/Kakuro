"""
trsv_partition.py — 2D-cyclic partition of the level-ordered adjacency A for
the on-chip block triangular solve, per-PE tables, flat memcpy buffers, a
faithful host emulator of the device algorithm, and output reassembly.

Mapping (square S x S grid, PE(px, py); px = column = x, py = row = y):
    node i  -> PE row    py = i mod S          (output / reduce role)
    node j  -> PE column px = j mod S          (input / broadcast role)
    A[i, j] stored on PE(px = j mod S, py = i mod S)

Level m, residue p: the nodes {i in [c_m, c_{m+1}) : i mod S == p}, in
increasing order, are split into chunks of <= CHUNK. Chunk k of residue p is
position pos = k*CHUNK + cpos  <->  node  first(m, p) + pos*S.
The chunk sequence of residue p over all levels gets a running index
c = Coff[m, p] + k  ("row chunk" when p is a PE row, "column chunk" when p is
a PE column). Row p reduces its chunk c to the diagonal PE(p, p); the diagonal
broadcasts the same chunk down column p.

Per-PE tables (all i32 unless stated; sizes padded to grid-wide maxima):
    nz_slot[k], nz_pos[k]  nonzero k: accumulator slot of its row i, position
                           of its column j inside j's broadcast chunk; sorted
                           by the column chunk index; nz_seg[c]..nz_seg[c+1]
                           is the nonzero range of column chunk c
    red_pos[s], red_seg[c] slot s (slots = distinct local rows, sorted by
                           node id): position inside its row chunk; slots of
                           row chunk c are red_seg[c]..red_seg[c+1]
    len_row[c], len_col[c] chunk lengths of my row residue / column residue
    q_row[m], q_col[m]     number of chunks of level m for my row / column
    x_local[c*R + r] (f32) x of the node at position px + r*S of row chunk c
    y_local[c*R + r] (f32) y of the node at position py + r*S of column chunk c
with R = ceil(CHUNK / S). The x/y "home" rule spreads the RHS and the output
over all PEs of a row / column (K/S^2 values per PE) instead of parking
K/S values on the diagonal.
"""
import math
import numpy as np
import scipy.sparse as sp


def ragged_arange(counts):
    counts = np.asarray(counts, dtype=np.int64)
    total = int(counts.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    starts = np.cumsum(counts) - counts
    return np.arange(total, dtype=np.int64) - np.repeat(starts, counts)


class Plan:
    """Result of plan_partition(); holds per-PE tables and sizing."""
    pass


def plan_partition(A, cutoffs, S, CHUNK, verbose=False):
    A = sp.csr_matrix(A)
    K = A.shape[0]
    cutoffs = np.asarray(cutoffs, dtype=np.int64)
    L = len(cutoffs) - 1
    S = int(S)
    CHUNK = int(CHUNK)
    R = max(1, -(-CHUNK // S))
    n_pes = S * S
    coo = A.tocoo()
    I = coo.row.astype(np.int64)
    J = coo.col.astype(np.int64)
    assert (I > J).all(), "A must be strictly lower triangular in level order"

    # ---- per-(level, residue) tables ------------------------------------------------
    p = np.arange(S, dtype=np.int64)[None, :]
    cm = cutoffs[:-1, None]
    cm1 = cutoffs[1:, None]
    n_mp = (cm1 - 1 - p) // S - (cm - 1 - p) // S            # (L, S) nodes per level/residue
    first_mp = cm + ((p - cm) % S)                            # first node id of (m, p)
    Q_mp = -(-n_mp // CHUNK)                                  # chunks per (m, p)
    Coff = np.zeros((L + 1, S), dtype=np.int64)
    Coff[1:] = np.cumsum(Q_mp, axis=0)
    C_p = Coff[L]                                             # total chunks per residue
    MAX_CH = int(C_p.max())
    assert MAX_CH >= 1

    # chunk lengths per residue: len_tab[p, c]
    len_tab = np.zeros((S, MAX_CH), dtype=np.int32)
    for m in range(L):
        Q = Q_mp[m]
        if Q.sum() == 0:
            continue
        pp = np.repeat(np.arange(S), Q)
        tt = ragged_arange(Q)
        cidx = Coff[m][pp] + tt
        lens = np.minimum(CHUNK, n_mp[m][pp] - tt * CHUNK)
        len_tab[pp, cidx] = lens

    # ---- per-node chunk coordinates --------------------------------------------------
    node = np.arange(K, dtype=np.int64)
    lvl = np.searchsorted(cutoffs, node, side="right") - 1
    res = node % S
    pos = (node - first_mp[lvl, res]) // S
    chunk_t = pos // CHUNK
    cpos = pos % CHUNK
    cidx = Coff[lvl, res] + chunk_t                           # chunk index within residue

    # ---- nonzeros ---------------------------------------------------------------------
    py = I % S
    px = J % S
    pe = px * S + py
    ccol = cidx[J]
    bpos = cpos[J]

    # slots: distinct (pe, row) pairs, sorted by pe then node
    key = pe * np.int64(K) + I
    uniq, inv = np.unique(key, return_inverse=True)
    slot_pe = uniq // K
    slot_node = uniq % K
    pe_start = np.searchsorted(slot_pe, np.arange(n_pes), side="left")
    nslots_pe = np.bincount(slot_pe, minlength=n_pes)
    MAX_SLOTS = int(max(1, nslots_pe.max()))
    slot_local = np.arange(len(uniq), dtype=np.int64) - pe_start[slot_pe]
    nz_slot_all = slot_local[inv]

    # order nonzeros by (pe, column chunk)
    order = np.lexsort((ccol, pe))
    pe_s = pe[order]
    ccol_s = ccol[order]
    nnz_pe = np.bincount(pe, minlength=n_pes)
    MAX_NNZ = int(max(1, nnz_pe.max()))
    nz_cnt = np.bincount(pe * MAX_CH + ccol, minlength=n_pes * MAX_CH).reshape(n_pes, MAX_CH)
    nz_seg = np.zeros((n_pes, MAX_CH + 1), dtype=np.int32)
    nz_seg[:, 1:] = np.cumsum(nz_cnt, axis=1)
    # local index of each (sorted) nonzero within its PE
    nz_local = np.arange(len(order), dtype=np.int64) - np.repeat(
        np.cumsum(nnz_pe) - nnz_pe, nnz_pe)

    nz_slot_tab = (nz_slot_all[order], pe_s, nz_local)
    nz_pos_tab = (bpos[order], pe_s, nz_local)

    # slot tables
    red_pos_slot = cpos[slot_node]
    crow_slot = cidx[slot_node]
    red_cnt = np.bincount(slot_pe * MAX_CH + crow_slot,
                          minlength=n_pes * MAX_CH).reshape(n_pes, MAX_CH)
    red_seg = np.zeros((n_pes, MAX_CH + 1), dtype=np.int32)
    red_seg[:, 1:] = np.cumsum(red_cnt, axis=1)

    # ---- x / y home maps (per node) -------------------------------------------------
    MAX_XY = MAX_CH * R
    x_pe = (cpos % S) * S + res                 # PE(px = cpos mod S, py = i mod S)
    x_idx = cidx * R + cpos // S
    y_pe = res * S + (cpos % S)                 # PE(px = j mod S, py = cpos mod S)
    y_idx = cidx * R + cpos // S

    # ---- per-PE row/col tables -------------------------------------------------------
    pe_all = np.arange(n_pes)
    pe_px = pe_all // S
    pe_py = pe_all % S
    len_row = len_tab[pe_py]                    # (n_pes, MAX_CH)
    len_col = len_tab[pe_px]
    q_row = Q_mp[:, pe_py].T.astype(np.int32)   # (n_pes, L)
    q_col = Q_mp[:, pe_px].T.astype(np.int32)

    pl = Plan()
    pl.K, pl.L, pl.S, pl.CHUNK, pl.R, pl.n_pes = K, L, S, CHUNK, R, n_pes
    pl.cutoffs = cutoffs
    pl.MAX_NNZ, pl.MAX_SLOTS, pl.MAX_CH, pl.MAX_XY = MAX_NNZ, MAX_SLOTS, MAX_CH, MAX_XY
    pl.n_mp, pl.first_mp, pl.Q_mp, pl.Coff, pl.len_tab = n_mp, first_mp, Q_mp, Coff, len_tab
    pl.nnz_pe, pl.nslots_pe = nnz_pe, nslots_pe
    pl.nz_slot_tab, pl.nz_pos_tab = nz_slot_tab, nz_pos_tab
    pl.nz_seg, pl.red_seg = nz_seg, red_seg
    pl.red_pos_slot, pl.slot_pe, pl.slot_node, pl.slot_local = red_pos_slot, slot_pe, slot_local, slot_local
    pl.slot_node = slot_node
    pl.len_row, pl.len_col, pl.q_row, pl.q_col = len_row, len_col, q_row, q_col
    pl.x_pe, pl.x_idx, pl.y_pe, pl.y_idx = x_pe, x_idx, y_pe, y_idx
    pl.node_lvl, pl.node_cidx, pl.node_cpos = lvl, cidx, cpos
    # per-level max nonzeros per PE with source in that level (for the time model)
    src_lvl = lvl[J]
    pl.nnz_pe_lvl_max = np.array(
        [np.bincount(pe[src_lvl == m], minlength=n_pes).max() if (src_lvl == m).any() else 0
         for m in range(L)], dtype=np.int64)
    pl.n_mp_max = n_mp.max(axis=1)
    # per-level max accumulator slots per PE whose row is in that level: the pack
    # step scatters each of them into red_buf with @map (same per-element cost as
    # the apply scatter-add). Measured (Perlmutter simulator, tiny/S=8):
    # without this term the model missed level 1 by 4x.
    slot_lvl = lvl[slot_node]
    pl.slots_pe_lvl_max = np.array(
        [np.bincount(slot_pe[slot_lvl == m], minlength=n_pes).max() if (slot_lvl == m).any() else 0
         for m in range(L)], dtype=np.int64)
    if verbose:
        print(describe(pl))
    return pl


def bytes_per_pe(pl, ts_levels=64):
    """Device SRAM footprint of the per-PE arrays (bytes), excluding code."""
    i32 = 4
    b = 0
    b += 2 * pl.MAX_NNZ * i32            # nz_slot, nz_pos
    b += 2 * (pl.MAX_CH + 1) * i32       # nz_seg, red_seg
    b += pl.MAX_SLOTS * i32              # red_pos
    b += pl.MAX_SLOTS * 4                # z
    b += 2 * pl.MAX_CH * i32             # len_row, len_col
    b += 2 * pl.L * i32                  # q_row, q_col
    b += 2 * pl.MAX_XY * 4               # x_local, y_local
    b += 2 * pl.CHUNK * 4                # red_buf, ybuf
    b += 3 * (2 + ts_levels) * 4         # time_buf
    return b


def describe(pl):
    nnz = pl.nnz_pe
    return (f"plan: K={pl.K:,} L={pl.L} S={pl.S} CHUNK={pl.CHUNK} R={pl.R}\n"
            f"  nnz/PE: max={pl.MAX_NNZ} mean={nnz.mean():.1f} (imbalance {pl.MAX_NNZ/max(nnz.mean(),1e-9):.2f}x)\n"
            f"  slots/PE: max={pl.MAX_SLOTS} mean={pl.nslots_pe.mean():.1f}\n"
            f"  chunks/residue: max={pl.MAX_CH}  (K/S = {pl.K/pl.S:.0f} nodes per residue)\n"
            f"  largest level per residue: {int(pl.n_mp.max())} nodes\n"
            f"  x/y home slots per PE: {pl.MAX_XY}\n"
            f"  device bytes/PE (tables+buffers): {bytes_per_pe(pl):,} of 49,152")


# ----------------------------------------------------------------------------
# flat memcpy buffers (COL_MAJOR interleave: flat[j * n_pes + pe] = PE[pe][j])
# ----------------------------------------------------------------------------
def _flat_from_tab(tab2d):
    """(n_pes, Lmax) -> flat COL_MAJOR."""
    return np.ascontiguousarray(tab2d.T).reshape(-1)


def _flat_from_scatter(values, pe, idx, Lmax, n_pes, dtype):
    flat = np.zeros(Lmax * n_pes, dtype=dtype)
    flat[idx.astype(np.int64) * n_pes + pe.astype(np.int64)] = values
    return flat


def build_buffers(pl, x):
    """All host->device buffers as a dict name -> (flat array, per-PE length)."""
    n = pl.n_pes
    x = np.asarray(x, dtype=np.float32)
    bufs = {}
    v, pe, loc = pl.nz_slot_tab
    bufs["nz_slot"] = (_flat_from_scatter(v.astype(np.int32), pe, loc, pl.MAX_NNZ, n, np.int32), pl.MAX_NNZ)
    v, pe, loc = pl.nz_pos_tab
    bufs["nz_pos"] = (_flat_from_scatter(v.astype(np.int32), pe, loc, pl.MAX_NNZ, n, np.int32), pl.MAX_NNZ)
    bufs["nz_seg"] = (_flat_from_tab(pl.nz_seg), pl.MAX_CH + 1)
    bufs["red_pos"] = (_flat_from_scatter(pl.red_pos_slot.astype(np.int32), pl.slot_pe, pl.slot_local,
                                          pl.MAX_SLOTS, n, np.int32), pl.MAX_SLOTS)
    bufs["red_seg"] = (_flat_from_tab(pl.red_seg), pl.MAX_CH + 1)
    bufs["len_row"] = (_flat_from_tab(pl.len_row), pl.MAX_CH)
    bufs["len_col"] = (_flat_from_tab(pl.len_col), pl.MAX_CH)
    bufs["q_row"] = (_flat_from_tab(pl.q_row), pl.L)
    bufs["q_col"] = (_flat_from_tab(pl.q_col), pl.L)
    bufs["x_local"] = (_flat_from_scatter(x, pl.x_pe, pl.x_idx, pl.MAX_XY, n, np.float32), pl.MAX_XY)
    return bufs


def gather_y(pl, y_local_flat):
    """Reassemble y (length K) from the flat COL_MAJOR y_local D2H buffer."""
    return y_local_flat[pl.y_idx.astype(np.int64) * pl.n_pes + pl.y_pe.astype(np.int64)]


# ----------------------------------------------------------------------------
# structural self-check and host emulation of the device algorithm
# ----------------------------------------------------------------------------
def reconstruct_A(pl, bufs):
    """Rebuild A (COO) from the per-PE tables exactly as the device reads
    them; used to validate the tables independently of the emulator."""
    n = pl.n_pes
    nz_slot = bufs["nz_slot"][0].reshape(pl.MAX_NNZ, n)
    nz_pos = bufs["nz_pos"][0].reshape(pl.MAX_NNZ, n)
    nz_seg = bufs["nz_seg"][0].reshape(pl.MAX_CH + 1, n)
    S = pl.S
    rows, cols = [], []
    # slot -> node map per PE
    slot_node_tab = np.full((pl.MAX_SLOTS, n), -1, dtype=np.int64)
    slot_node_tab[pl.slot_local, pl.slot_pe] = pl.slot_node
    # chunk -> (level, t) per residue: node = first(m, p) + (t*CHUNK + cpos)*S
    for pe in range(n):
        px, py = pe // S, pe % S
        nn = pl.nnz_pe[pe]
        if nn == 0:
            continue
        for c in range(pl.MAX_CH):
            a, b = nz_seg[c, pe], nz_seg[c + 1, pe]
            if b <= a:
                continue
            m = np.searchsorted(pl.Coff[:, px], c, side="right") - 1
            t = c - pl.Coff[m, px]
            base = pl.first_mp[m, px] + t * pl.CHUNK * S
            j = base + nz_pos[a:b, pe].astype(np.int64) * S
            i = slot_node_tab[nz_slot[a:b, pe], pe]
            rows.append(i)
            cols.append(j)
    rows = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    cols = np.concatenate(cols) if cols else np.zeros(0, np.int64)
    return sp.coo_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(pl.K, pl.K)).tocsr()


def emulate(pl, bufs, verbose=False):
    """Run the exact per-PE algorithm on the host (same tables, same chunk
    order). Returns the flat y_local buffer the device would produce."""
    n, S, R, CH = pl.n_pes, pl.S, pl.R, pl.CHUNK
    nz_slot = bufs["nz_slot"][0].reshape(pl.MAX_NNZ, n)
    nz_pos = bufs["nz_pos"][0].reshape(pl.MAX_NNZ, n)
    nz_seg = bufs["nz_seg"][0].reshape(pl.MAX_CH + 1, n)
    red_pos = bufs["red_pos"][0].reshape(pl.MAX_SLOTS, n)
    red_seg = bufs["red_seg"][0].reshape(pl.MAX_CH + 1, n)
    len_tab = pl.len_tab
    x_local = bufs["x_local"][0].reshape(pl.MAX_XY, n)
    y_local = np.zeros((pl.MAX_XY, n), dtype=np.float32)
    z = np.zeros((pl.MAX_SLOTS, n), dtype=np.float32)
    c_cur = np.zeros(S, dtype=np.int64)      # running chunk index per residue
    for m in range(pl.L):
        Qm = pl.Q_mp[m]
        Tm = int(Qm.max())
        for t in range(Tm):
            ychunk = {}
            # --- row reduces (all rows p with t < Q) ---
            for p in range(S):
                if t >= Qm[p]:
                    continue
                c = c_cur[p] + t
                ln = int(len_tab[p, c])
                red = np.zeros(ln, dtype=np.float32)
                for q in range(S):
                    pe = q * S + p
                    a, b = red_seg[c, pe], red_seg[c + 1, pe]
                    if b > a:
                        red[red_pos[a:b, pe]] += z[a:b, pe]
                    if ln > q:
                        nx = (ln - q + S - 1) // S
                        red[q:q + nx * S:S] += x_local[c * R:c * R + nx, pe]
                ychunk[p] = red
            # --- column broadcasts + local updates ---
            for q in range(S):
                if t >= Qm[q]:
                    continue
                c = c_cur[q] + t
                yb = ychunk[q]
                ln = len(yb)
                for p in range(S):
                    pe = q * S + p
                    a, b = nz_seg[c, pe], nz_seg[c + 1, pe]
                    if b > a:
                        np.add.at(z[:, pe], nz_slot[a:b, pe], yb[nz_pos[a:b, pe]])
                    if ln > p:
                        ny = (ln - p + S - 1) // S
                        y_local[c * R:c * R + ny, pe] = yb[p:p + ny * S:S]
        c_cur += Qm
        if verbose:
            print(f"  emulated level {m}/{pl.L-1}")
    return y_local.reshape(-1)


def device_params(pl, ts_levels=64):
    """Compile-time params for layout.csl."""
    return dict(S=pl.S, CHUNK=pl.CHUNK, R=pl.R, NLEVELS=pl.L, MAX_NNZ=pl.MAX_NNZ,
                MAX_SLOTS=pl.MAX_SLOTS, MAX_CH=pl.MAX_CH, MAX_XY=pl.MAX_XY,
                MAX_TS_LEVELS=ts_levels)
