"""
dld_plan.py — host side of the DLD solver (diagonal-rooted 2D line dataflow,
docs/design/solver.md): class map π, rounds r(i), (class, round) chunks, per-PE
tables, flat memcpy buffers, a table -> matrix rebuild, a host emulator that follows the device's
float32 operation order, and output reassembly.

Problem: x = (I - N)^{-1} b~, N strictly lower triangular (any values), rows in topological order
(see dld_matrix.py: L x = b is prescaled to this form on the host).

Mapping on an S x S grid, PE(px, py), flat PE index pe = px * S + py (as trsv/):
  π(i) in [0, S)       class of row/column i (solver.md §1: rows on PE row π(i), columns on PE column π(j))
  N[i, j]              lives on PE(px = π(j), py = π(i)); x_i is finalized on the diagonal PE(π(i), π(i))
  r(i)                 round: 0 without inputs, else max_j (r(j) + [π(j) != π(i)]): an edge inside a class
                       does not advance the round (solver.md §2.3); mode "level" uses the height instead
                       (every edge advances; with π = i mod S this is exactly trsv/ v1's chunking)
  chunks of class v    rows {π = v} sorted by (r, i), each round cut into pieces of <= CHUNK;
                       running index c = Coff[r, v] + t, position cpos in the piece
  intra-chunk edges    π(i) = π(j) and the same piece: applied by the diagonal PE(v, v) right after the
                       row reduce (local solve, in row order) and before the multicast — "local" tables
  all other edges      the scatter-add / reduce path of trsv/ v1, on PE(π(j), π(i))

Per-PE tables (padded to grid-wide maxima; flat COL_MAJOR memcpy buffers):
  nz_slot[, nz_val]  (byte offsets slot*4 | (pos*4) << 16) nonzeros sorted by column chunk; nz_seg[c]..nz_seg[c+1] = column chunk c
  red_pos, red_seg           accumulator slots (distinct local rows) sorted by (row chunk, row)
  len_row, len_col           chunk lengths of my row class / column class
  need[c]                    number of my column chunks that must be applied before row chunk c can be
                             packed: lets a PE run ahead of chunks it does not feed
  q_row[r], q_col[r]         pieces per round of my row / column class (round time stamps)
  loc_pair[, loc_val], loc_seg  diagonal only: intra-chunk edges (dst | src << 16, value) by row chunk
  x_local, y_local           homed b~ / x: K/S^2 values per PE (trsv/ v1 home rule with i mod S -> π)

Row reduce = two-phase chain (solver.md §2.4): on each side of the diagonal, segments of G PEs
(G odd); members chain into the segment's leader (the PE nearest the diagonal), leaders chain into
the diagonal past the other PEs' routers. The emulator reproduces that summation order.
"""
import ctypes
import os
from pathlib import Path

import numpy as np
import scipy.sparse as sp


class Plan:
    pass


def _native_loop(name, argtypes):
    """An optional planner loop. An old or absent shared library falls back to NumPy."""
    if os.environ.get("DLD_NO_NATIVE") == "1":
        return None
    try:
        fn = getattr(ctypes.CDLL(str(Path(__file__).with_name("io_native.so"))), name)
    except (OSError, AttributeError):
        return None
    fn.argtypes, fn.restype = argtypes, None
    return fn


def _bucket_orderer():
    if os.environ.get("DLD_PLAN_BUCKETS") == "0":
        return None
    ptr = ctypes.c_void_p
    return _native_loop("io_stable_buckets", [ptr, ctypes.c_int32, ptr, ptr])


def _row_slots(rows, pes, chunks, n_pes, max_ch):
    """Count and place reduction slots directly from filtered CSR rows when the bin table fits."""
    if len(rows) < n_pes * max_ch or os.environ.get("DLD_PLAN_SLOTS") == "0":
        return None
    ptr, i32 = ctypes.c_void_p, ctypes.c_int32
    args_type = [ptr, ptr, ptr, i32, i32]
    count = _native_loop("io_count_row_slots", args_type + [ptr, ptr])
    assign = _native_loop("io_assign_row_slots", args_type + [ptr] * 6)
    if count is None or assign is None:
        return None
    # The caller has already bounded all row, PE, bin and edge counts to signed 32 bits.
    args = (rows.ctypes.data, pes.ctypes.data, chunks.ctypes.data, len(rows), max_ch)
    last_row = np.full(n_pes, -1, dtype=np.int32)
    bins = np.zeros((n_pes, max_ch), dtype=np.int32)
    count(*args, last_row.ctypes.data, bins.ctypes.data)
    red_seg = np.zeros((n_pes, max_ch + 1), dtype=np.int32)
    np.cumsum(bins, axis=1, dtype=np.int32, out=red_seg[:, 1:])
    nslots_pe = red_seg[:, -1].astype(np.int64)
    pe_start = np.empty(n_pes + 1, dtype=np.int32)
    pe_start[0] = 0
    np.cumsum(nslots_pe, dtype=np.int32, out=pe_start[1:])
    bins[:] = red_seg[:, :-1]  # Reuse the counts as per-chunk cursors within a PE.
    last_row.fill(-1)
    last_slot = np.empty(n_pes, dtype=np.int32)
    nodes = np.empty(pe_start[-1], dtype=np.int32)
    edge_slot = np.empty(len(rows), dtype=np.int32)
    assign(*args, last_row.ctypes.data, last_slot.ctypes.data, bins.ctypes.data,
           pe_start.ctypes.data, nodes.ctypes.data, edge_slot.ctypes.data)
    del bins, last_row, last_slot
    slot_pe = np.repeat(np.arange(n_pes, dtype=np.int32), nslots_pe)
    local = np.arange(len(nodes), dtype=np.int32)
    local -= pe_start[slot_pe]
    return nodes, slot_pe, local, nslots_pe, edge_slot, red_seg


def _rss_gb():
    """Peak resident memory of this process so far (GB), for the stage logs."""
    import resource
    import sys as _sys
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1 << 30) if _sys.platform == "darwin" else r / (1 << 20)


def _log(msg, verbose):
    if verbose:
        print(f"    [plan] {msg} (peak RSS {_rss_gb():.1f} GB)", flush=True)


def ragged_arange(counts):
    counts = np.asarray(counts, dtype=np.int64)
    total = int(counts.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    starts = np.cumsum(counts) - counts
    return np.arange(total, dtype=np.int64) - np.repeat(starts, counts)


def default_G(S):
    """Odd segment length near sqrt(S) (odd G keeps the leader-chain colors a function of px parity)."""
    g = max(1, int(round(S ** 0.5)))
    return g if g % 2 == 1 else g + 1


# ------------------------------------------------------------------------------------------------
# class map and rounds
# ------------------------------------------------------------------------------------------------
def _level_groups(height):
    order = np.argsort(height, kind="stable")
    hs = height[order]
    bounds = np.searchsorted(hs, np.arange(int(hs.max()) + 2))
    return order, bounds


def rounds_for(N, pi, height, mode="round", floor=None):
    """r(i) for every row. mode 'level': r = height. mode 'round': inter-class edges advance by one,
    intra-class edges by zero (vectorized level by level: sources are always at lower heights).
    floor: no row earlier than floor[i] (a schedule's own rounds, raised only where the classes force it)."""
    if mode == "level":
        return height.astype(np.int64).copy()
    N = sp.csr_matrix(N)
    K = N.shape[0]
    r = np.zeros(K, dtype=np.int64) if floor is None else np.asarray(floor, dtype=np.int64).copy()
    order, bounds = _level_groups(height)
    for h in range(1, len(bounds) - 1):
        rows = np.sort(order[bounds[h]:bounds[h + 1]])
        if len(rows) == 0:
            continue
        st, en = N.indptr[rows], N.indptr[rows + 1]
        cnt = en - st
        src = N.indices[np.repeat(st, cnt) + ragged_arange(cnt)]
        dst = np.repeat(rows, cnt)
        val = r[src] + (pi[src] != pi[dst])
        seg = np.cumsum(cnt) - cnt
        r[rows] = np.maximum(r[rows], np.maximum.reduceat(val, seg))   # every row at height >= 1 has a source
    return r


def paired_homes(N, pi, rnd, S, y_rows, pair, slack=0, words=1):
    """Classes (and rounds) for the output rows of a system whose outputs live on the index set of its inputs (the
    fused G D Gᵀ: output row r = the sample whose input row is pair[r]), such that the input and the output of a
    sample can have their homes on the SAME PE:

        PE row  = the class of the input row  (b is added by a PE of the input's lane),
        PE column = the class of the output row (an output is captured from its class's column multicast),

    with at most one sample per PE. Inside every input class the outputs therefore take DISTINCT classes: the rank
    of the sample in its input class, rotated by the class so that the k classes of the range fill evenly; k = the
    largest number of paired inputs in one class (chr21: 530 samples per class, 541 with the placer's rounding).
    The x region and the y region of the host are then the same PE rectangle with one word per PE in the same
    order, and the y array of one application is the x array of the next (DevIO.operator_map: the identity).

    Output rows have no consumers, so any class is valid for them; their round is at least what it was and at
    least one past their latest input from another class (+ slack: more rounds between that input and the row, so
    that the row's piece does not wait for a value that crosses the wafer).
    Returns (pi2, rnd2, info) with info = dict(range=(first class, k), moved, later)."""
    N = sp.csr_matrix(N)
    K = N.shape[0]
    pi = np.asarray(pi, dtype=np.int64)
    rnd = np.asarray(rnd, dtype=np.int64)
    ys = np.flatnonzero(np.asarray(y_rows, dtype=bool))
    ins = np.asarray(pair, dtype=np.int64)[ys]
    assert len(ys) and (ins >= 0).all() and len(np.unique(ins)) == len(ins), "paired homes: one input per output"
    cons = np.zeros(K, dtype=bool)
    cons[N.indices] = True
    assert not cons[ys].any(), "paired homes: an output row has a consumer"
    u = pi[ins]
    cnt = np.bincount(u, minlength=S)
    # words > 1: the inputs are in fewer lanes (PE rows), several samples per PE; k output classes, a PE (output
    # class, input lane) holds at most `words` samples
    k = int(-(-int(cnt.max()) // int(words)))
    assert k <= S, (k, S)
    a0 = (S - k) // 2
    o = np.lexsort((ins, u))                                   # by input class, then input row
    rank = np.arange(len(ys), dtype=np.int64) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    g = max(1, int(round(k * 0.6180339887)))
    while np.gcd(g, k) != 1:
        g += 1
    col = a0 + (rank + (u[o] * g) % k) % k
    pi2 = pi.copy()
    pi2[ys[o]] = col
    rnd2 = rnd.copy()
    st, en = N.indptr[ys], N.indptr[ys + 1]
    c = en - st
    nz = c > 0
    if nz.any():
        rows, cc = ys[nz], c[nz]
        src = N.indices[np.repeat(st[nz], cc) + ragged_arange(cc)]
        dst = np.repeat(rows, cc)
        v = rnd[src] + np.where(pi2[src] != pi2[dst], 1 + int(slack), 0)
        rnd2[rows] = np.maximum(rnd[rows], np.maximum.reduceat(v, np.cumsum(cc) - cc))
    pe = pi2[ys] * S + u
    assert int(np.bincount(pe).max()) <= int(words)
    lanes = np.flatnonzero(cnt)
    return pi2, rnd2, dict(range=(a0, k), moved=int((pi2[ys] != pi[ys]).sum()),
                           later=int((rnd2[ys] > rnd[ys]).sum()), words=int(words),
                           rows=(int(lanes.min()), int(lanes.max()) - int(lanes.min()) + 1))


def _near_classes(N, height, S, near_rows, hop=2.07, fixed=700.0):
    """Thin levels next to their inputs. A dependency across classes costs about 2 * hop * |Δπ| + fixed (reduce and multicast
    distance plus the per-round cost); inside a class it costs nothing. The fat head stays cyclic for balance. A row of a
    level with fewer than near_rows rows per class goes to the class nearest its latest-arriving input that holds fewer than
    max(4, 2 * rows per class) rows of this level, so a thin level occupies a window of classes, not all of them."""
    K = N.shape[0]
    pi = np.arange(K, dtype=np.int64) % S
    T = np.zeros(K, dtype=np.float64)
    sizes = np.bincount(height)
    order, bounds = _level_groups(height)
    indptr, indices = N.indptr, N.indices
    moved = 0
    for lv in range(1, len(sizes)):
        rows = np.sort(order[bounds[lv]:bounds[lv + 1]])
        if len(rows) == 0:
            continue
        if sizes[lv] / S >= near_rows:
            st, cnt = indptr[rows], indptr[rows + 1] - indptr[rows]
            src = indices[np.repeat(st, cnt) + ragged_arange(cnt)]
            dst = np.repeat(rows, cnt)
            d = np.abs(pi[src] - pi[dst])
            T[rows] = np.maximum.reduceat(T[src] + np.where(d == 0, 0.0, 2 * hop * d + fixed), np.cumsum(cnt) - cnt)
            continue
        cap = max(4, int(np.ceil(2 * sizes[lv] / S)))
        load = np.zeros(S, dtype=np.int64)
        for i in rows:
            s = indices[indptr[i]:indptr[i + 1]]
            c = c2 = int(pi[s[np.argmax(T[s])]])
            for w in range(S):
                if c - w >= 0 and load[c - w] < cap:
                    c2 = c - w
                    break
                if c + w < S and load[c + w] < cap:
                    c2 = c + w
                    break
            pi[i] = c2
            load[c2] += 1
            moved += 1
            d = np.abs(pi[s] - c2)
            T[i] = (T[s] + np.where(d == 0, 0.0, 2 * hop * d + fixed)).max()
    return pi, dict(near_rows=near_rows, moved=moved, model_critical_path=int(T.max()))


def classes_for(N, height, S, mode="cyclic", tail_level=None, tail_cap=None, verbose=False, near_rows=256):
    """π for every row.
    near   : thin levels next to their inputs, see _near_classes.
    cyclic : π(i) = i mod S (trsv/ v1).
    tail   : the fat head (heights < tail_level) stays cyclic; tail rows are
             placed greedily in topological order into the class of one of their sources that gives
             the smallest round (fewest class crossings), unless that class already holds tail_cap tail
             rows (keeps the diagonal's local solve short); otherwise the least-loaded class.
             tail_level default: first height with fewer than S rows; tail_cap default: 2x the mean."""
    N = sp.csr_matrix(N)
    K = N.shape[0]
    pi = (np.arange(K, dtype=np.int64) % S)
    if mode == "cyclic":
        return pi, {}
    if mode in ("level", "levelcyc"):
        # the level-set mappings of Taylor & Olson (prior work; IPDPS 2026 PhD Forum abstract and poster,
        # simulator only), as class maps for this solver (row reduce + column broadcast = their CRLP layout):
        #   level    : "consecutive level sets are assigned to consecutive PE rows" (the abstract's simplest
        #              mapping): pi = height mod S, a whole level set in one class
        #   levelcyc : "order rows by level-set ... cyclic row and column distribution" (the poster): rows in
        #              (height, index) order dealt cyclically, pi = rank mod S
        # run them with --rounds level (their solve is level-synchronous)
        h = np.asarray(height, dtype=np.int64)
        if mode == "level":
            pi = h % S
        else:
            order = np.lexsort((np.arange(K), h))
            pi = np.empty(K, dtype=np.int64)
            pi[order] = np.arange(K, dtype=np.int64) % S
        load = np.bincount(pi, minlength=S)
        info = dict(levels=int(h.max()) + 1, classes_used=int((load > 0).sum()), max_rows_per_class=int(load.max()))
        if verbose:
            print(f"  classes '{mode}': {info}")
        return pi, info
    if mode == "near":
        return _near_classes(N, height, S, near_rows)
    assert mode == "tail", mode
    sizes = np.bincount(height)
    if tail_level is None:
        small = np.flatnonzero(sizes < S)
        tail_level = int(small[0]) if len(small) else int(height.max()) + 1
    tail = np.flatnonzero(height >= tail_level)          # increasing index = topological
    if len(tail) == 0:
        return pi, dict(tail_level=tail_level, tail_rows=0)
    if tail_cap is None:
        tail_cap = max(1, int(np.ceil(2.0 * len(tail) / S)))
    # rounds of head rows under the cyclic map are final (head rows only depend on head rows);
    # tail rounds are overwritten below as the tail rows are placed
    r = rounds_for(N, pi, height, "round")
    load = np.zeros(S, dtype=np.int64)
    next_c = 0
    for i in tail:
        st, en = N.indptr[i], N.indptr[i + 1]
        src = N.indices[st:en]
        if len(src) == 0:
            c = int(np.argmin(load)); pi[i] = c; r[i] = 0; load[c] += 1
            continue
        rs, ps = r[src], pi[src]
        cand = np.unique(ps)
        best, best_key = -1, None
        for c in cand:
            if load[c] >= tail_cap:
                continue
            rc = int(np.max(rs + (ps != c)))
            key = (rc, -int(np.sum(ps == c)), int(load[c]))
            if best_key is None or key < best_key:
                best, best_key = int(c), key
        if best < 0:                                       # all source classes full: least-loaded class
            best = int(np.argmin(load))
        pi[i] = best
        r[i] = int(np.max(rs + (ps != best)))
        load[best] += 1
    info = dict(tail_level=tail_level, tail_rows=int(len(tail)), tail_cap=int(tail_cap),
                tail_max_per_class=int(load.max()))
    if verbose:
        print(f"  classes 'tail': tail from height {tail_level}: {len(tail):,} rows, cap {tail_cap}/class, "
              f"max {load.max()} per class")
    return pi, info


def balance_sched(N, pi, rnd, S, masks, homes=None, caps=None):
    """Class swaps that even out the host I/O WITHOUT touching the rounds (replaces the earlier
    balance_io of the streaming branch, which recomputed the rounds and so could not be used on a placer schedule).

    Copy-mode memcpy moves the same number of words to or from every PE of a region, so a mask of rows (the rows
    that carry b, the output rows) costs ceil(busiest class / homes) words per PE, where homes is the number of PEs
    a class can spread the rows over (S, or --x-cols for b). One class a few rows over a multiple of `homes` costs a
    whole word on every PE: chr21 fill 32 has 1,654,833 outputs, 2,192 per class on average, 2,385 in the busiest
    class: 4 words per PE where 3 hold all of them (cap 3 * 755 = 2,265; 76 classes are over it).

    A swap gives mask row r of an over-cap class a the class b of a non-mask row q, and q the class a, where
      * r and q are in the same round, so the number of rows per (class, round), the pieces and their lengths stay;
      * r and q have the same membership in every other mask, so the other masks' class counts stay;
      * neither has a neighbour (source or consumer) in its own round. A schedule is valid iff
        r(i) >= r(j) + [pi(j) != pi(i)] on every edge j -> i; an edge whose two ends are in different rounds holds
        for any classes, so such a row can take any class.
    The rounds are therefore valid as they are (plan_dld checks every edge again). What changes is which PEs hold the
    nonzeros of the swapped rows (about 0.1 % of the rows on chr21).
    caps: rows per class allowed per mask (default: the smallest multiple of homes that holds an even split); one
    number per mask, or one per class (an array of S: e.g. more rows allowed in a range of classes whose PE columns
    get an extra word of a transfer).
    Returns (new pi, info per mask)."""
    N = sp.csr_matrix(N)
    K = N.shape[0]
    pi = np.asarray(pi, dtype=np.int64).copy()
    rnd = np.asarray(rnd, dtype=np.int64)
    masks = [np.asarray(m, dtype=bool) for m in masks]
    homes = [S] * len(masks) if homes is None else [int(h) for h in homes]
    if caps is None:
        caps = [(-(-int(m.sum()) // (S * h)) * h if m.any() else 0) for m, h in zip(masks, homes)]
    caps = [np.broadcast_to(np.asarray(c, dtype=np.int64), (S,)).copy() for c in caps]      # per class
    cnts = [np.bincount(pi[m], minlength=S) for m in masks]
    info = [dict(mask=i, rows=int(m.sum()), cap=int(c.max()), before=int(n.max()), after=int(n.max()), moves=0,
                 over=int(np.maximum(n - c, 0).sum()))
            for i, (m, c, n) in enumerate(zip(masks, caps, cnts))]
    if all(bool((n <= c).all()) for n, c in zip(cnts, caps)):
        return pi, info
    # rows with a neighbour in their own round keep their class
    busy = np.zeros(K, dtype=bool)
    indptr, indices = N.indptr, N.indices
    BLK = 1 << 25
    a = 0
    while a < K:
        b = int(np.searchsorted(indptr, indptr[a] + BLK, side="right")) - 1
        b = min(K, max(b, a + 1))
        st, en = int(indptr[a]), int(indptr[b])
        if en > st:
            cnt = np.diff(indptr[a:b + 1])
            src = indices[st:en]
            same = rnd[src] == np.repeat(rnd[a:b], cnt)
            if same.any():
                busy[src[same]] = True
                busy[np.repeat(np.arange(a, b), cnt)[same]] = True
        a = b
    free = ~busy
    key_all = np.zeros(K, dtype=np.int64)
    for i, m in enumerate(masks):
        key_all |= m.astype(np.int64) << i
    for mi, (m, cap) in enumerate(zip(masks, caps)):
        cnt = np.bincount(pi[m], minlength=S)
        if bool((cnt <= cap).all()):
            continue
        other = key_all & ~(1 << mi)
        # partners: free rows outside the mask in classes with room, by (round, pattern on the other masks) -> class
        # -> rows. Only the keys the movable rows have, and per (key, class) no more rows than could ever be used.
        kk = rnd * (1 << len(masks)) + other
        mov = m & free & (cnt[pi] > cap[pi])
        excess = int(np.maximum(cnt - cap, 0).sum())
        cand = np.flatnonzero(free & ~m & (cnt[pi] < cap[pi]) & np.isin(kk, np.unique(kk[mov])))
        o = np.lexsort((cand, pi[cand], kk[cand]))
        cand = cand[o]
        g = kk[cand] * S + pi[cand]
        first = np.r_[True, g[1:] != g[:-1]] if len(cand) else np.zeros(0, dtype=bool)
        rank = np.arange(len(cand)) - np.maximum.accumulate(np.where(first, np.arange(len(cand)), 0))
        cand = cand[rank < excess]
        part = {}
        for q in cand:
            part.setdefault((int(rnd[q]), int(other[q])), {}).setdefault(int(pi[q]), []).append(int(q))
        moves = 0
        for ca in np.argsort(-(cnt - cap)):
            if cnt[ca] <= cap[ca]:
                break
            for r in np.flatnonzero(m & free & (pi == ca)):
                if cnt[ca] <= cap[ca]:
                    break
                d = part.get((int(rnd[r]), int(other[r])))
                if not d:
                    continue
                best = -1
                for cb, lst in d.items():                      # the class with the most room that has a partner
                    if lst and cnt[cb] < cap[cb] and (best < 0 or cap[cb] - cnt[cb] > cap[best] - cnt[best]):
                        best = cb
                if best < 0:
                    continue
                q = d[best].pop()
                pi[r], pi[q] = best, ca
                free[r] = free[q] = False                      # one swap per row
                cnt[ca] -= 1; cnt[best] += 1; moves += 1
        info[mi].update(after=int(cnt.max()), moves=moves, over=int(np.maximum(cnt - cap, 0).sum()))
    return pi, info


def tail_range(N, pi, rnd, S, ymask, per=1, fixed=None, log=None):
    """Two-region y read: arrange the output rows so that only the PE columns of a contiguous range
    of classes need the LAST word of the per-PE outputs. The host then reads L - 1 words from every PE and one
    word from that range, instead of L words from every PE (chr1 fill 64: 17 words, 38.76 -> 36.90 MB).

    With balanced y homes a class of n outputs uses ceil(n / S) values on each of its PEs, so a class with at most
    (L - 1) * per * S outputs (per = values per word: 1, or 2 with half-precision outputs) never touches the last
    word. Classes outside the range are capped at that, classes inside may fill all L words; balance_sched moves
    the excess (class swaps of rows without a neighbour in their own round: rounds and pieces stay).
    fixed = (first class, columns): take this range (the driver repeats the compile's choice); else the smallest
    range whose room holds the excess is tried first, then wider ones.
    Returns (pi, info) with info = None when there is nothing to gain or the swaps do not exist (pi unchanged)."""
    ymask = np.asarray(ymask, dtype=bool)
    pi = np.asarray(pi, dtype=np.int64)
    cnt = np.bincount(pi[ymask], minlength=S).astype(np.int64)
    V = int(-(-int(cnt.max()) // S)) if ymask.any() else 0
    L = -(-V // per)
    if L < 2:
        return pi, None
    cap_lo, cap_hi = (L - 1) * per * S, L * per * S
    over = np.maximum(cnt - cap_lo, 0)
    cs = np.r_[0, np.cumsum(over)]
    room = np.r_[0, np.cumsum(np.maximum(cap_hi - cnt, 0))]

    def best(k):
        a = np.arange(0, S - k + 1)
        moves = cs[-1] - (cs[a + k] - cs[a])
        fits = (room[a + k] - room[a]) >= moves
        if not fits.any():
            return None
        j = int(np.argmin(np.where(fits, moves, 1 << 60)))
        return int(a[j]), int(moves[j])

    if fixed is not None:
        tries = [(int(fixed[0]), int(fixed[1]))]
    else:
        k0 = next((k for k in range(1, S) if best(k) is not None), None)
        if k0 is None:
            return pi, None
        tries = []
        for g in (1.0, 1.15, 1.3, 1.5, 2.0):
            k = int(round(k0 * g))
            if k < S and best(k) is not None and (not tries or k != tries[-1][1]):
                tries.append((best(k)[0], k))
    for a0, k in tries:
        cls = np.arange(S)
        caps = np.where((cls >= a0) & (cls < a0 + k), cap_hi, cap_lo)
        pi2, info = balance_sched(N, pi, rnd, S, [ymask], homes=[S * per], caps=[caps])
        if log is not None:
            log(f"    y tail: last word in {k} columns from {a0}: {info[0]['moves']:,} swaps, {info[0]['over']:,} "
                f"outputs still over")
        if info[0]["over"] == 0:
            return pi2, dict(range=(a0, k), L=L, moves=int(info[0]["moves"]),
                             words=(L - 1) * S * S + k * S, words_before=L * S * S)
    return pi, None


def _own_round_neighbours(N, rnd, split=False):
    """Rows with a source or a consumer in their own round (their class cannot change: see balance_sched).
    split: return (rows with a source in their own round, rows with a consumer in their own round)."""
    N = sp.csr_matrix(N)
    K = N.shape[0]
    busy = np.zeros(K, dtype=bool)
    feeds = np.zeros(K, dtype=bool)
    indptr, indices = N.indptr, N.indices
    BLK = 1 << 25
    a = 0
    while a < K:
        b = int(np.searchsorted(indptr, indptr[a] + BLK, side="right")) - 1
        b = min(K, max(b, a + 1))
        st, en = int(indptr[a]), int(indptr[b])
        if en > st:
            cnt = np.diff(indptr[a:b + 1])
            src = indices[st:en]
            same = rnd[src] == np.repeat(rnd[a:b], cnt)
            if same.any():
                (feeds if split else busy)[src[same]] = True
                busy[np.repeat(np.arange(a, b), cnt)[same]] = True
        a = b
    return (busy, feeds) if split else busy


def output_range(N, pi, rnd, S, ymask, per=1, slack=1.02, row_slack=0):
    """Few outputs (the fused operator: 400,000 outputs on 755 x 755 PEs, 0.70 per PE): put every
    output row into a contiguous range of classes, each with at most per * S of them. Only those PE columns then hold
    output homes (one word each), and the host's y read covers that range: full PE columns, so every channel, and
    k * S words instead of S * S (540 columns: 1.63 MB instead of 2.28 MB).

    A row MOVES to another class (no swap partner needed: the rows per class and round change, which a schedule made
    for the lane model would not accept, so this is for a schedule built from the rounds alone). As in balance_sched
    a row without a neighbour in its own round can take any class: an edge between two rounds holds for any classes.
    A row with a source in its own round (the tail classes put a row next to its source on purpose) moves too if
    nothing consumes it, and then waits one round (r + 1 >= r(source) + 1 for every source): the fused operator's
    outputs are the last rows of the DOWN half, so this adds at most one round at the end.
    per: output values a PE holds in the words of the read (1; 2 with half-precision outputs).
    row_slack: a moved row is put this many rounds past "one after its latest input from another class": its new
    class is unrelated to its inputs' classes, so with no slack its piece waits for a value that crosses the wafer
    (as paired_homes does for every output row).
    Returns (pi, rnd, info) with info = dict(range=(first class, classes), moves, later) or None when nothing is
    gained or a row that would have to move cannot (pi and rnd unchanged)."""
    ymask = np.asarray(ymask, dtype=bool)
    pi = np.asarray(pi, dtype=np.int64)
    n = int(ymask.sum())
    cap = int(per) * S
    k = int(-(-int(n * slack) // cap)) if n else 0
    rnd = np.asarray(rnd, dtype=np.int64)
    if n == 0 or k >= S:
        return pi, rnd, None
    cnt = np.bincount(pi[ymask], minlength=S).astype(np.int64)
    inside = np.minimum(cnt, cap)                       # outputs a class of the range can keep
    cs = np.r_[0, np.cumsum(inside)]
    a0 = int(np.argmax(cs[k:] - cs[:-k]))               # the range that already holds the most
    in_rng = np.zeros(S, dtype=bool)
    in_rng[a0:a0 + k] = True
    rows = np.flatnonzero(ymask)
    # movers: every output outside the range, and the outputs over the cap of a class inside (its last rows)
    o = np.lexsort((rows, pi[rows]))
    rs = rows[o]
    cl = pi[rs]
    rank = np.arange(len(rs)) - np.r_[0, np.cumsum(cnt)][cl]
    mov = rs[~in_rng[cl] | (rank >= cap)]
    if len(mov) == 0:
        return pi, rnd, dict(range=(a0, k), moves=0, later=0)
    has_src, feeds = _own_round_neighbours(N, rnd, split=True)
    consumed = np.zeros(len(pi), dtype=bool)
    consumed[sp.csr_matrix(N).indices] = True
    later = mov[has_src[mov]]                           # these wait one round in their new class
    if feeds[mov].any() or consumed[later].any():
        return pi, rnd, None
    room = np.where(in_rng, cap - np.minimum(cnt, cap), 0)
    if int(room.sum()) < len(mov):
        return pi, rnd, None
    # one free place of every class of the range before a second one: the moved rows spread evenly
    cls = np.repeat(np.arange(S, dtype=np.int64), room)
    lvl = np.arange(len(cls)) - np.r_[0, np.cumsum(room)][cls] + np.minimum(cnt, cap)[cls]
    slots = cls[np.lexsort((cls, lvl))]
    pi2 = pi.copy()
    pi2[np.sort(mov)] = slots[:len(mov)]
    c2 = np.bincount(pi2[ymask], minlength=S)
    assert int(c2[~in_rng].sum()) == 0 and int(c2.max()) <= cap
    rnd2 = rnd.copy()
    rnd2[later] += 1
    if row_slack:
        Nc = sp.csr_matrix(N)
        mv = np.sort(mov)
        st, en = Nc.indptr[mv], Nc.indptr[mv + 1]
        c = en - st
        nz = c > 0
        if nz.any():
            rr, cc = mv[nz], c[nz]
            src = Nc.indices[np.repeat(st[nz], cc) + ragged_arange(cc)]
            dst = np.repeat(rr, cc)
            v = rnd[src] + np.where(pi2[src] != pi2[dst], 1 + int(row_slack), 0)
            rnd2[rr] = np.maximum(rnd2[rr], np.maximum.reduceat(v, np.cumsum(cc) - cc))
    return pi2, rnd2, dict(range=(a0, k), moves=int(len(mov)), later=int((rnd2 > rnd).sum()))


def defer_outputs(N, rnd):
    """Rows nothing depends on (empty column) can fire last: move them to one extra final round. They leave the
    fat rounds, so the rows that do have consumers reach the fabric earlier. Total streaming is unchanged."""
    N = sp.csc_matrix(N)
    no_consumer = np.diff(N.indptr) == 0
    has_input = np.diff(sp.csr_matrix(N).indptr) > 0
    out = no_consumer & has_input
    r = rnd.copy()
    r[out] = int(rnd[~out].max()) + 1 if (~out).any() else 0
    return r, int(out.sum())


def ready_keys(N, pi, rnd, height, S):
    """Row order inside a (class, round): earliest-ready first. key(i) = latest arrival over the row's inputs, arrival
    of input j = round(j) + (position of j in its chunk sequence) / (rows of its (class, round)); an input in the same
    class and round contributes its own key, so inputs still come before their rows. A piece is packed once all its
    inputs are in (need[]), so a piece of early rows can start while the previous round's last pieces are still
    streaming, instead of every piece of a round waiting for the end of the previous round."""
    N = sp.csr_matrix(N)
    K = N.shape[0]
    key = np.zeros(K, dtype=np.float64)
    arrive = np.zeros(K, dtype=np.float64)
    ind = np.diff(N.indptr)
    NR = int(rnd.max()) + 1
    by_round = np.argsort(rnd, kind="stable")
    bounds = np.searchsorted(rnd[by_round], np.arange(NR + 1))
    for r in range(NR):
        rows = by_round[bounds[r]:bounds[r + 1]]                # increasing index = topological
        if len(rows) == 0:
            continue
        hs = height[rows]
        for h in np.unique(hs):
            rh = rows[(hs == h) & (ind[rows] > 0)]
            if len(rh) == 0:
                continue
            st, cnt = N.indptr[rh], ind[rh]
            src = N.indices[np.repeat(st, cnt) + ragged_arange(cnt)]
            same = rnd[src] == r
            val = np.where(same, key[src], arrive[src])
            key[rh] = np.maximum.reduceat(val, np.cumsum(cnt) - cnt)
        # positions inside (class, round) under this order, normalized: arrival time of each value
        c = pi[rows]
        o = np.lexsort((rows, key[rows], c))
        cs = c[o]
        cnts = np.bincount(cs, minlength=S)
        pos = ragged_arange(cnts[cnts > 0])
        arrive[rows[o]] = r + (pos + 1) / np.repeat(cnts[cnts > 0], cnts[cnts > 0])
    return key


# ------------------------------------------------------------------------------------------------
# two nonzeros per @map callback (kernel MAP2)
# ------------------------------------------------------------------------------------------------
def _map2_tables(slot_tab, pos_tab, nz_seg, nnz_pe, MAX_SLOTS):
    """The nonzero table for the apply that takes two nonzeros per @map callback (kernel MAP2, scatter_add2_bo):
    the callback reads table words 2k and 2k + 1 of an apply segment (one PE, one column chunk), loads both
    accumulators and both sources, then stores both: 14 cycles per nonzero instead of 15, and the call costs more
    (opbench kinds 5 / 6, SDK 2.10.1 simulator: + 8 alone, + 15 under a member stream, + 29 under the leader's FIFO).
    Two conditions on a segment: an even number of words, and the two slots of a pair differ (two loads before the
    first store). A segment arrives in (row, column) order, so the nonzeros of one slot are a run. With n nonzeros
    and m the longest run, p = max(0, 2 m - n) pads (+ 1 if n + p is odd) are enough: with h = (n + p) / 2 >= m, word
    k < h goes to position 2 k and word k >= h (the pads last) to 2 (k - h) + 1, so a pair holds words k and k + h
    and a run of at most h words cannot hold both; a pad is always the odd word next to a real one.
    A pad is a nonzero onto a spare accumulator, z[MAX_SLOTS - 1] of the enlarged table (cleared with the others,
    never packed), from position 0 of the piece. The sums into one slot keep the table's order on the device and in
    the emulator; for a slot whose run crosses word h that order is not the (row, column) order of the single form,
    so the two forms can differ in the last bits of a sum.
    Returns the tables with the pads appended, nz_seg, MAX_NNZ, MAX_SLOTS and the pads per PE; nz_local (shared by
    both tables) is rewritten in place."""
    slot, pe_s, loc = slot_tab
    pos = pos_tab[0]
    assert pos_tab[2] is loc and pos_tab[1] is pe_s
    nn = len(slot)
    n_pes, mc1 = nz_seg.shape
    MC = mc1 - 1
    c1 = np.diff(nz_seg, axis=1).astype(np.int64).ravel()      # nonzeros per segment, table order
    st = np.cumsum(c1) - c1                                     # first nonzero of every segment (sorted index)
    ne = np.flatnonzero(c1 > 0)
    m = np.zeros(len(c1), dtype=np.int64)
    if nn:
        run0 = np.empty(nn, dtype=bool)
        run0[0] = True
        np.not_equal(slot[1:], slot[:-1], out=run0[1:])
        run0[st[ne]] = True                                     # a segment starts a run
        ri = np.flatnonzero(run0)
        del run0
        rl = np.diff(np.append(ri, nn))
        m[ne] = np.maximum.reduceat(rl, np.searchsorted(ri, st[ne]))
        del ri, rl
    p = np.maximum(0, 2 * m - c1)
    p += (c1 + p) & 1
    c2 = c1 + p                                                 # words per segment, even
    h = c2 >> 1
    assert (h[ne] <= c1[ne]).all() and (h >= m).all()
    seg2 = np.zeros((n_pes, mc1), dtype=np.int64)
    seg2[:, 1:] = np.cumsum(c2.reshape(n_pes, MC), axis=1)
    pst = np.ascontiguousarray(seg2[:, :-1]).ravel()            # a segment's first word in its PE's table
    # the real nonzeros' new places, in blocks of whole PEs (no 64-bit array per nonzero of the matrix at once)
    pe_end = np.cumsum(nnz_pe.astype(np.int64))
    BLK = 1 << 24
    a = 0
    while a < n_pes:
        t0 = int(pe_end[a - 1]) if a else 0
        b = max(a + 1, int(np.searchsorted(pe_end, t0 + BLK, side="right")))
        b = min(b, n_pes)
        t1 = int(pe_end[b - 1])
        if t1 > t0:
            sl = slice(a * MC, b * MC)
            cb = c1[sl]
            k = np.arange(t1 - t0, dtype=np.int64)
            k -= np.repeat(st[sl] - t0, cb)                     # rank in the segment
            hh = np.repeat(h[sl], cb)
            hi = k >= hh
            k[hi] -= hh[hi]
            k <<= 1
            k[hi] += 1
            k += np.repeat(pst[sl], cb)
            loc[t0:t1] = k
            del k, hh, hi
        a = b
    gp = np.flatnonzero(p)
    pp = p[gp]
    npad = int(pp.sum())
    kk = np.arange(npad, dtype=np.int64) - np.repeat(np.cumsum(pp) - pp, pp) + np.repeat(c1[gp] - h[gp], pp)
    pad_loc = (np.repeat(pst[gp], pp) + 2 * kk + 1).astype(loc.dtype)
    pad_pe_idx = np.repeat(gp // MC, pp).astype(pe_s.dtype)
    pad_pe = np.bincount(gp // MC, weights=pp, minlength=n_pes).astype(np.int64)
    del kk
    sink = MAX_SLOTS                                            # the spare accumulator: the new last slot
    slot = np.concatenate([slot, np.full(npad, sink, dtype=slot.dtype)])
    pos = np.concatenate([pos, np.zeros(npad, dtype=pos.dtype)])
    pe2 = np.concatenate([pe_s, pad_pe_idx])
    loc2 = np.concatenate([loc, pad_loc])
    max_nnz = int(max(2, seg2[:, -1].max()))
    assert max_nnz % 2 == 0, max_nnz
    return (slot, pe2, loc2), (pos, pe2, loc2), seg2.astype(nz_seg.dtype), max_nnz, MAX_SLOTS + 1, pad_pe


def check_map2(pl, bufs):
    """The device table of a MAP2 plan: every segment has an even number of words and the two slots of every pair
    differ; the pads (slot MAX_SLOTS - 1) are odd words and as many as the plan says. Returns (ok, text)."""
    n, MX = pl.n_pes, pl.MAX_NNZ
    seg = bufs["nz_seg"][0].reshape(pl.MAX_CH + 1, n)
    even = not (seg & 1).any()
    tot = seg[pl.MAX_CH].astype(np.int64)
    u = bufs["nz_slot"][0].reshape(MX, n).view(np.uint32)
    sink = np.uint32(4 * (pl.MAX_SLOTS - 1))
    same = pads = pad_even = 0
    row = np.arange(0, MX, 2, dtype=np.int64)[:, None]
    for a in range(0, n, 4096):                                 # blocks of PEs
        s = u[:, a:a + 4096] & np.uint32(0xFFFF)
        live = row < tot[None, a:a + 4096]
        e, o = s[0::2], s[1::2]
        same += int(((e == o) & live).sum())
        pad_even += int(((e == sink) & live).sum())
        pads += int(((o == sink) & live).sum())
    ok = even and same == 0 and pad_even == 0 and pads == int(pl.n_pad)
    return ok, (f"segments even: {even}, pairs with one slot twice: {same}, pads {pads:,} (plan {int(pl.n_pad):,}), "
                f"pads in an even word: {pad_even}")


# ------------------------------------------------------------------------------------------------
# partition
# ------------------------------------------------------------------------------------------------
def plan_dld(N, pi, rnd, S, CHUNK, G=None, valued=True, verbose=False, row_key=None, y_rows=None, b_sources=False,
             x_homes="legacy", y_homes="legacy", packnz=True, b_rows=None, x_cols=None, y_order="plan", valp=False,
             y_pair=None, mirror=False, map2=False):
    """map2: two nonzeros per @map callback in the apply (kernel MAP2, binary N only, not --mirror): see _map2_tables.
    b_rows: boolean mask of the rows that can carry a nonzero b (overrides b_sources; DOWN = G v puts b on the
    mutation-node rows, which have inputs). x homes and XC cover only these rows.
    x_cols (balanced x homes): deal a class's b~ over the first x_cols PEs of its PE row (default all S). The host
    then copies b~ into those PE columns only: fewer padded words, and full columns are the fast region shape.
    x_cols "auto": the fewest PE columns that keep the fewest words per PE, ceil(n / ceil(n / S)) for the busiest
    class's n rows (the --mirror default: its outputs w_out sit at the x homes, so the x region is also
    the output region; chr21 / chr1 400k: n = 530 -> 530 columns, the same homes as all S; chr1 500k: n = 1,325, 2
    words per PE -> 663 columns instead of 755).
    packnz: must be true: one table word per nonzero in byte offsets, slot*4 | (pos*4) << 16; the
    two-word nz_slot + nz_pos form and element-index tables are gone (byte-offset @maps are the only form).
    y_rows: boolean mask of the rows whose x must come back to the host (default all); b_sources: b is zero on every
    row with inputs. Together they shrink the per-solve host I/O to what the problem needs (GRG: 1.2 % of x, 28 % of y).
    x_homes / y_homes: which PE holds a row's b~ (x_local) / output (y_local), see "homes" below. Copy-mode memcpy moves
    MAX_X / MAX_Y words to and from every PE, so the per-solve I/O is set by the busiest PE:
      legacy  : the r3 layout. b~ on PE (cpos % S, π), slot cidx*R + cpos//S (strided pack loop, XTAB = 0); output on
                PE (π, cpos % S). chr21 fill 8: MAX_X 2, MAX_Y 17 (mean 2.9).
      balanced: round-robin over the S PEs that can hold the row, in (chunk, position) order, so each PE holds
                ceil(rows of its class / S). b~ is added by any PE of PE row π(i) while it packs the piece (x_pos /
                x_seg tables, XTAB = 1); an output can be captured by any PE of PE column π(i), since the whole
                column receives the multicast (tables only, the r3 kernel already reads y_pos / y_seg).
                chr21 fill 8: MAX_X 1, MAX_Y 4.
    y_order (balanced y homes): which PE of the column takes which output. "plan": round-robin in (chunk, position)
      order. "natural": the class's outputs in ascending row number, PE row = floor(rank * S / outputs of the
      class): the same count per PE (floor or ceil of the even split), but the PE row now rises with the row
      number, so a host that wants the outputs in row order reads a ROW_MAJOR y array ([PE row][PE column][word])
      nearly front to back (chr21, 1.65 M outputs, 16 threads: 0.37 ms against 0.52 with "plan"; COL_MAJOR arrays
      take 0.32-0.38 either way). Tables only.
      "xhome" (with y_pair; balanced x homes): as "natural", but the class's outputs are ordered by the place of
      their PAIRED INPUT in the x array (y_pair[r] = the input row a caller fills from output r: the same sample of
      a fused system), so the PE row of an output's home rises with the PE row of that input's home. A caller that
      feeds outputs back as inputs (DevIO.operator_map: y array -> next x array in one pass) then reads the y
      array inside a window of a few PE rows while it writes the x array front to back, instead of at random
      (chr21 fused, 400,000 values: the pass took 0.225 ms with "natural"). Tables only."""
    assert x_homes in ("legacy", "balanced", "paired") and y_homes in ("legacy", "balanced", "paired"), (x_homes, y_homes)
    assert (x_homes == "paired") == (y_homes == "paired"), "paired homes: both x and y"
    assert x_homes != "paired" or (y_pair is not None and y_rows is not None), "paired homes: y_pair and y_rows"
    assert y_order in ("plan", "natural", "xhome") and (y_order == "plan" or y_homes == "balanced"), (y_order, y_homes)
    assert y_order != "xhome" or (y_pair is not None and x_homes == "balanced"), "y_order xhome: y_pair, balanced x homes"
    assert x_cols is None or x_homes == "balanced", "x_cols needs balanced x homes"
    # valp (kernel VALUED = 2): a valued system most of whose nonzeros are 1 (the fused operator: only
    # the coupling entries between its halves carry a weight). Each column-chunk segment of a PE holds its unit
    # nonzeros first and the others last, and nz_val has the values of those tails only (nz_vseg[c] = where chunk
    # c's start): 4 B per non-unit nonzero instead of 4 B per nonzero (chr1 fused: 483 against 2,901 on the
    # busiest PE). The local (intra-chunk) edges keep a value each.
    valp = bool(valp) and bool(valued)
    assert packnz, "packnz 0 is gone: byte-offset @maps need the packed nonzero word"
    N = sp.csr_matrix(N)
    K = N.shape[0]
    S, CHUNK = int(S), int(CHUNK)
    G = default_G(S) if G is None else int(G)
    assert G % 2 == 1 and G >= 1, "segment length G must be odd"
    R = max(1, -(-CHUNK // S))
    n_pes = S * S
    pi = np.asarray(pi, dtype=np.int64)
    rnd = np.asarray(rnd, dtype=np.int64)
    NR = int(rnd.max()) + 1
    # Host memory. Everything indexed by nonzero is held in 32 bits (rows, PEs, pieces and positions all fit), the
    # values only when the plan is valued, and the checks run block by block: the chr1 fill-64 plan (531.6 M
    # nonzeros) peaked above 65 GB with 64-bit arrays and the driver was killed on the appliance worker.
    assert N.nnz < 2**31 - 1 and K < 2**31 - 1 and n_pes < 2**31 - 1
    coo = N.tocoo(copy=False)
    I = coo.row.astype(np.int32, copy=False)
    J = coo.col.astype(np.int32, copy=False)                # may share N.indices: never written in place
    V = coo.data.astype(np.float32) if valued else None     # a binary plan never reads the values
    del coo
    pi32, rnd32 = pi.astype(np.int32), rnd.astype(np.int32)
    BLK = 1 << 25
    for a in range(0, len(I), BLK):
        ib, jb = I[a:a + BLK], J[a:a + BLK]
        assert (ib > jb).all(), "N must be strictly lower triangular (topological row order)"
        assert (rnd32[ib] >= rnd32[jb] + (pi32[ib] != pi32[jb])).all(), "rounds violate r(i) >= r(j) + [π(j) != π(i)]"
        del ib, jb
    _log(f"COO {len(I):,} nonzeros, {NR} rounds", verbose)

    # ---- chunks: class v, round r, piece t ------------------------------------------------------
    cnt_rv = np.bincount(rnd * S + pi, minlength=NR * S).reshape(NR, S)       # rows per (round, class)
    Q = -(-cnt_rv // CHUNK)                                                    # pieces per (round, class)
    Coff = np.zeros((NR + 1, S), dtype=np.int64)
    Coff[1:] = np.cumsum(Q, axis=0)
    MAX_CH = int(max(1, Coff[NR].max()))
    if row_key is None:
        order = np.lexsort((np.arange(K), rnd, pi))                            # by (π, r, i)
    else:
        order = np.lexsort((np.arange(K), row_key, rnd, pi))                   # by (π, r, key, i)
    gkey = pi[order] * NR + rnd[order]
    gcnt = np.bincount(gkey, minlength=S * NR)
    pos_sorted = ragged_arange(gcnt[gcnt > 0])                                 # position inside (π, r)
    pos = np.empty(K, dtype=np.int64); pos[order] = pos_sorted
    tpiece = pos // CHUNK
    cpos = pos % CHUNK
    cidx = Coff[rnd, pi] + tpiece
    len_tab = np.zeros((S, MAX_CH), dtype=np.int32)
    for r in range(NR):
        q = Q[r]
        if q.sum() == 0:
            continue
        vv = np.repeat(np.arange(S), q)
        tt = ragged_arange(q)
        len_tab[vv, Coff[r][vv] + tt] = np.minimum(CHUNK, cnt_rv[r][vv] - tt * CHUNK)
    del order, gkey, pos_sorted
    _log(f"chunks: MAX_CH {MAX_CH}", verbose)

    # ---- split nonzeros: intra-chunk (diagonal local solve) vs reduce path ------------------------
    assert n_pes * (MAX_CH + 1) < 2**31 - 1 and CHUNK < 2**31 - 1
    cidx32, cpos32 = cidx.astype(np.int32), cpos.astype(np.int32)
    piI, piJ = pi32[I], pi32[J]
    loc = (piI == piJ) & (cidx32[I] == cidx32[J])
    LI, LJ = I[loc].astype(np.int64), J[loc].astype(np.int64)
    LV = V[loc] if valued else None
    np.logical_not(loc, out=loc)                                               # loc is now "not local"
    I, J = I[loc], J[loc]
    if valued:
        V = V[loc]
    pe = piJ[loc]                                                              # PE = (column class, row class)
    pe *= np.int32(S)
    pe += piI[loc]
    del loc, piI, piJ
    nn = len(I)

    crow = cidx32[I]
    # slots = distinct (pe, row) sorted by (pe, row chunk, row): row chunk c's slots are contiguous
    indexed = _row_slots(I, pe, crow, n_pes, MAX_CH)
    if indexed is None:
        red_seg = None
        key = pe.astype(np.int64)
        key *= MAX_CH
        key += crow
        key *= np.int64(K)
        key += I
        del I                    # not read again: 4 B per nonzero less under the two sorts below (fused chr1: 4.4 GB)
        # np.unique(key, return_inverse=True) by hand: the inverse in 32 bits and no second copy of the permutation
        # (equal keys are equal slots, so the sort need not be stable)
        perm = np.argsort(key)
        key = key[perm]
        new = np.empty(nn, dtype=bool)
        if nn:
            new[0] = True
            np.not_equal(key[1:], key[:-1], out=new[1:])
        uniq = key[new]
        del key
        assert len(uniq) < 2**31 - 1
        inv = np.empty(nn, dtype=np.int32)
        inv[perm] = np.cumsum(new, dtype=np.int32) - np.int32(1)
        del perm, new
        slot_node = (uniq % K).astype(np.int32)
        slot_pe = (uniq // (np.int64(K) * MAX_CH)).astype(np.int32)
        slot_crow = ((uniq // K) % MAX_CH).astype(np.int32)
        del uniq
        nslots_pe = np.bincount(slot_pe, minlength=n_pes)
        pe_start = np.cumsum(nslots_pe) - nslots_pe
        slot_local = (np.arange(len(slot_node), dtype=np.int64) - pe_start[slot_pe]).astype(np.int32)
        nz_slot_all = slot_local[inv]
        del inv
    else:
        slot_node, slot_pe, slot_local, nslots_pe, nz_slot_all, red_seg = indexed
        del I, indexed
        _log(f"CSR row slots: {len(slot_node):,} distinct (PE, row) groups", verbose)
    MAX_SLOTS = int(max(1, nslots_pe.max()))
    _log(f"slots: MAX_SLOTS {MAX_SLOTS}", verbose)

    # need[pe, c]: column chunks to apply before packing row chunk c = 1 + max source column chunk
    ccol = cidx32[J]
    ptr, i32 = ctypes.c_void_p, ctypes.c_int32
    bounds = None if os.environ.get("DLD_PLAN_BOUNDS") == "0" else _native_loop(
        "io_chunk_bounds", [ptr, ptr, ptr, i32, i32, ptr, ptr])
    if bounds is not None:
        need = np.zeros((n_pes, MAX_CH), dtype=np.int32)
        need_d = np.full(need.shape, MAX_CH, np.int32) if mirror else None
        bounds(pe.ctypes.data, crow.ctypes.data, ccol.ctypes.data, nn, MAX_CH,
               need.ctypes.data, need_d.ctypes.data if mirror else None)
        _log("CSR chunk bounds: scanned forward and requested reverse dependencies", verbose)
    else:
        need = np.zeros(n_pes * MAX_CH, dtype=np.int64)
        idx = pe * np.int32(MAX_CH)
        need_d = None
        if mirror:
            # mirror (single-storage fused operator, dld_mirror.py): the transposed solve runs every chunk backwards on
            # these same tables, and a PE's column chunk c is gathered (pk[pos] += w[slot]) once the row chunks of all
            # its slots have arrived. Row chunks arrive in descending order, so the condition is "row chunk
            # need_d[pe, c] has arrived": the smallest row chunk among column chunk c's nonzeros (MAX_CH: none)
            need_d = np.full(n_pes * MAX_CH, MAX_CH, dtype=np.int64)
            np.minimum.at(need_d, idx.astype(np.int64) + ccol, crow)
            need_d = need_d.reshape(n_pes, MAX_CH).astype(np.int32)
        idx += crow
        np.maximum.at(need, idx, ccol + np.int32(1))
        del idx
        need = need.reshape(n_pes, MAX_CH).astype(np.int32)

    del crow

    # nonzeros ordered by (pe, column chunk); stable keeps (row, col) order inside a chunk
    # (valp: inside a chunk the unit nonzeros first, then the others, each group in (row, col) order)
    nonunit = (V != np.float32(1.0)) if valp else None
    # Use the bin counts already needed for the device tables. A very sparse
    # bin range would make a separate dense cursor costly; keep the old sort.
    bucket_order = _bucket_orderer() if not valp and nn >= n_pes * MAX_CH else None
    if bucket_order is None:
        order = np.lexsort((nonunit, ccol, pe)) if valp else np.lexsort((ccol, pe))
        order = order.astype(np.int32)
        nnz_pe = np.bincount(pe, minlength=n_pes)
    idx = pe * np.int32(MAX_CH)
    idx += ccol
    del ccol
    nz_cnt = np.bincount(idx, minlength=n_pes * MAX_CH).reshape(n_pes, MAX_CH)
    if bucket_order is not None:
        cursor = np.empty(nz_cnt.size, dtype=np.int32)
        cursor[0] = 0
        np.cumsum(nz_cnt.ravel()[:-1], dtype=np.int32, out=cursor[1:])
        order = np.empty(nn, dtype=np.int32)
        bucket_order(idx.ctypes.data, nn, cursor.ctypes.data, order.ctypes.data)
        del cursor
        nnz_pe = nz_cnt.sum(axis=1)
        _log(f"stable bucket order: {nn:,} nonzeros in {nz_cnt.size:,} bins", verbose)
    MAX_NNZ = int(max(1, nnz_pe.max()))
    nz_vseg, MAX_VNZ = None, 1
    if valp:
        vcnt = np.bincount(idx[nonunit], minlength=n_pes * MAX_CH).reshape(n_pes, MAX_CH)
        nz_vseg = np.zeros((n_pes, MAX_CH + 1), dtype=np.int32)
        nz_vseg[:, 1:] = np.cumsum(vcnt, axis=1)
        MAX_VNZ = int(max(1, nz_vseg[:, MAX_CH].max()))
        del vcnt
    del idx
    nz_seg = np.zeros((n_pes, MAX_CH + 1), dtype=np.int32)
    nz_seg[:, 1:] = np.cumsum(nz_cnt, axis=1)
    del nz_cnt
    pe_s = pe[order]
    nz_local = np.arange(nn, dtype=np.int32)
    nz_local -= np.repeat((np.cumsum(nnz_pe) - nnz_pe).astype(np.int32), nnz_pe)
    nz_slot_tab = (nz_slot_all[order], pe_s, nz_local)
    del nz_slot_all
    nz_pos_tab = (cpos32[J][order], pe_s, nz_local)
    nz_val_tab = (V[order], pe_s, nz_local) if valued else None
    n_pad, pad_pe = 0, None
    map2 = bool(map2)
    if map2:
        assert not valued and not mirror, "map2: a binary N (no values) and not --mirror (the gather reads the table too)"
        nz_slot_tab, nz_pos_tab, nz_seg, MAX_NNZ, MAX_SLOTS, pad_pe = _map2_tables(
            nz_slot_tab, nz_pos_tab, nz_seg, nnz_pe, MAX_SLOTS)
        n_pad = int(pad_pe.sum())
        _log(f"map2: {n_pad:,} pads ({100.0 * n_pad / max(1, nn):.2f} % of the nonzeros), MAX_NNZ {MAX_NNZ}, "
             f"MAX_SLOTS {MAX_SLOTS} (the last one is the pads' accumulator)", verbose)
    if valp:
        # the values of the non-unit nonzeros, in table order: the k-th of a PE is nz_val[k] there
        vm = nonunit[order]
        vpe = pe_s[vm]
        nv_pe = np.bincount(vpe, minlength=n_pes)
        v_local = np.arange(len(vpe), dtype=np.int32) - np.repeat((np.cumsum(nv_pe) - nv_pe).astype(np.int32), nv_pe)
        nz_val_tab = (V[order][vm], vpe, v_local)
        del vm, nonunit
    del order
    _log(f"nonzero tables: MAX_NNZ {MAX_NNZ}", verbose)

    if red_seg is None:
        red_cnt = np.bincount(slot_pe * np.int32(MAX_CH) + slot_crow, minlength=n_pes * MAX_CH).reshape(n_pes, MAX_CH)
        red_seg = np.zeros((n_pes, MAX_CH + 1), dtype=np.int32)
        red_seg[:, 1:] = np.cumsum(red_cnt, axis=1)
        del red_cnt

    # ---- local (intra-chunk) edges on the diagonal --------------------------------------------
    lpe = pi[LI] * S + pi[LI]
    lc = cidx[LI]
    ldst, lsrc = cpos[LI], cpos[LJ]
    assert (lsrc < ldst).all(), "intra-chunk source must precede its row in the chunk"
    lorder = np.lexsort((lsrc, ldst, lc, lpe))
    lpe, lc, ldst, lsrc = lpe[lorder], lc[lorder], ldst[lorder], lsrc[lorder]
    if valued:
        LV = LV[lorder]
    nloc_pe = np.bincount(lpe, minlength=n_pes)
    MAX_LOC = int(max(1, nloc_pe.max()))
    loc_local = np.arange(len(lpe), dtype=np.int64) - np.repeat(np.cumsum(nloc_pe) - nloc_pe, nloc_pe)
    loc_pair_tab = ((ldst | (lsrc << 16)).astype(np.uint32), lpe, loc_local)
    loc_val_tab = (LV.astype(np.float32), lpe, loc_local) if valued else None
    loc_cnt = np.bincount(lpe * MAX_CH + lc, minlength=n_pes * MAX_CH).reshape(n_pes, MAX_CH)
    loc_seg = np.zeros((n_pes, MAX_CH + 1), dtype=np.int32)
    loc_seg[:, 1:] = np.cumsum(loc_cnt, axis=1)
    loc_per_class = np.bincount(pi[LI], minlength=S)

    # ---- homes (see the docstring: legacy = r3 layout, balanced = round-robin) ------------------
    def _round_robin(rows):
        """rows sorted by (class, chunk, position) -> their rank inside the class (0, 1, ...)."""
        o = np.lexsort((cpos[rows], cidx[rows], pi[rows]))
        rs = rows[o]
        cnt = np.bincount(pi[rs], minlength=S)
        return rs, np.arange(len(rs), dtype=np.int64) - np.repeat(np.cumsum(cnt) - cnt, cnt)

    if b_rows is not None:
        src_rows = np.flatnonzero(np.asarray(b_rows, dtype=bool))             # b only here (e.g. DOWN: mutation nodes)
    else:
        src_rows = np.flatnonzero(np.diff(N.indptr) == 0) if b_sources else None
    x_pos_tab = x_seg = None
    XCOL = S if x_cols in (None, "auto") else int(x_cols)
    assert 1 <= XCOL <= S, x_cols
    if x_homes == "legacy":
        x_pe = (cpos % S) * S + pi
        x_idx = cidx * R + cpos // S
        if b_sources and b_rows is None:
            XC = int(Coff[1].max())                                            # rows without inputs are in round 0
            assert (rnd[src_rows] == 0).all() and (cidx[src_rows] < XC).all()
        elif src_rows is not None:
            XC = int(cidx[src_rows].max()) + 1 if len(src_rows) else 1
        else:
            XC = MAX_CH
        MAX_X = max(1, XC * R)
    else:
        b_list = src_rows if src_rows is not None else np.arange(K, dtype=np.int64)
        brs, rank = _round_robin(b_list)
        if x_cols == "auto" and x_homes == "balanced" and len(brs):
            mc_ = int(np.bincount(pi[brs], minlength=S).max())                 # rows of the busiest class
            XCOL = int(-(-mc_ // (-(-mc_ // S))))                              # fewest columns at ceil(mc_ / S) words
        x_pe = np.zeros(K, dtype=np.int64)                                     # rows without b~ keep 0 (unused)
        x_idx = np.zeros(K, dtype=np.int64)
        if x_homes == "paired":
            # the home of input i is the PE of its output's home: PE row π(i), PE column π(output of i); the
            # classes of the outputs were chosen so that no two samples share a PE (paired_homes)
            inv_ = np.full(K, -1, dtype=np.int64)
            yo_ = np.flatnonzero(np.asarray(y_rows, dtype=bool))
            inv_[np.asarray(y_pair, dtype=np.int64)[yo_]] = yo_
            assert (inv_[brs] >= 0).all(), "paired homes: an input row without an output"
            xcol_ = pi[inv_[brs]]
            # several samples on a PE (paired_homes words > 1): x_local in (chunk, position) order of the inputs;
            # brs is already sorted by (class, chunk, position), so a stable sort by PE keeps that order
            pe_ = xcol_ * S + pi[brs]
            o_ = np.argsort(pe_, kind="stable")
            cnt_ = np.bincount(pe_, minlength=n_pes)
            rk_ = np.empty(len(brs), dtype=np.int64)
            rk_[o_] = np.arange(len(brs), dtype=np.int64) - (np.cumsum(cnt_) - cnt_)[pe_[o_]]
            rank = rk_
            XCOL = S
        else:
            xcol_ = rank % XCOL                                                # PE row π, PE column rank % XCOL
            rank = rank // XCOL
        bpe = xcol_ * S + pi[brs]
        x_pe[brs] = bpe
        x_idx[brs] = rank                                                      # per PE: (chunk, position) order
        MAX_X = int(max(1, rank.max() + 1)) if len(brs) else 1
        assert x_homes != "paired" or int(np.bincount(bpe).max()) == MAX_X, "paired homes: x slots"
        XC = int(cidx[brs].max() + 1) if len(brs) else 1
        x_cnt = np.bincount(bpe * MAX_CH + cidx[brs], minlength=n_pes * MAX_CH).reshape(n_pes, MAX_CH)
        x_seg = np.zeros((n_pes, MAX_CH + 1), dtype=np.int32)
        x_seg[:, 1:] = np.cumsum(x_cnt, axis=1)
        del x_cnt
        x_pos_tab = (cpos[brs].astype(np.int32), bpe, rank)
    # y: the output rows only, per PE in (chunk, position) order: y_seg[pe, c]..y_seg[pe, c + 1] in y_pos / y_local
    y_sel = np.arange(K, dtype=np.int64) if y_rows is None else np.flatnonzero(y_rows)
    if y_homes == "legacy":
        y_pe_sel = pi[y_sel] * S + (cpos[y_sel] % S)
    elif y_homes == "paired":
        y_pe_sel = pi[y_sel] * S + pi[np.asarray(y_pair, dtype=np.int64)[y_sel]]   # PE column π, PE row π(its input)
        # several samples per PE (paired_homes words > 1) are allowed: the y slots are checked below
    elif y_order in ("natural", "xhome"):
        if y_order == "xhome":
            pr_ = np.asarray(y_pair, dtype=np.int64)[y_sel]
            assert (pr_ >= 0).all() and (x_idx[pr_] < MAX_X).all(), "y_order xhome: an output without a paired input"
            # ROW_MAJOR x array: [PE row][x column][word]
            ykey_ = (pi[pr_] * XCOL + x_pe[pr_] // S) * MAX_X + x_idx[pr_]
        else:
            ykey_ = y_sel
        o_ = np.lexsort((ykey_, pi[y_sel]))                                   # by class, then row number (or key)
        y_sel = y_sel[o_]
        ycnt_ = np.bincount(pi[y_sel], minlength=S)
        yrank = np.arange(len(y_sel), dtype=np.int64) - np.repeat(np.cumsum(ycnt_) - ycnt_, ycnt_)
        y_pe_sel = pi[y_sel] * S + (yrank * S) // np.maximum(ycnt_[pi[y_sel]], 1)   # PE row rises with the row number
    else:
        y_sel, yrank = _round_robin(y_sel)
        y_pe_sel = pi[y_sel] * S + (yrank % S)                                # PE column π, PE row rank % S
    yo = np.lexsort((cpos[y_sel], cidx[y_sel], y_pe_sel))
    y_sel = y_sel[yo]
    y_pe = y_pe_sel[yo]
    ny_pe = np.bincount(y_pe, minlength=n_pes)
    MAX_Y = int(max(1, ny_pe.max()))
    y_local_idx = np.arange(len(y_sel), dtype=np.int64) - np.repeat(np.cumsum(ny_pe) - ny_pe, ny_pe)
    # paired homes: the y_local slot of an output is the x_local slot of the same sample's input (kernel YDST when a
    # PE holds more than one sample: the two (chunk, position) orders need not agree)
    y_slot = y_local_idx
    ydst = False
    if y_homes == "paired":
        y_slot = x_idx[np.asarray(y_pair, dtype=np.int64)[y_sel]]
        ydst = MAX_Y > 1
        assert MAX_Y == MAX_X and int(y_slot.max()) < MAX_Y
        assert len(np.unique(y_pe * MAX_Y + y_slot)) == len(y_sel), "paired homes: two outputs in one slot"
    y_cnt = np.bincount(y_pe * MAX_CH + cidx[y_sel], minlength=n_pes * MAX_CH).reshape(n_pes, MAX_CH)
    y_seg = np.zeros((n_pes, MAX_CH + 1), dtype=np.int32)
    y_seg[:, 1:] = np.cumsum(y_cnt, axis=1)
    del y_cnt

    pe_all = np.arange(n_pes)
    pe_px, pe_py = pe_all // S, pe_all % S
    pl = Plan()
    pl.K, pl.NR, pl.S, pl.G, pl.CHUNK, pl.R, pl.n_pes, pl.valued = K, NR, S, G, CHUNK, R, n_pes, bool(valued)
    pl.valp, pl.MAX_VNZ, pl.nz_vseg = valp, MAX_VNZ, nz_vseg
    pl.MAX_NNZ, pl.MAX_SLOTS, pl.MAX_CH, pl.MAX_X, pl.MAX_Y, pl.MAX_LOC = MAX_NNZ, MAX_SLOTS, MAX_CH, MAX_X, MAX_Y, MAX_LOC
    pl.XC, pl.src_rows = XC, src_rows
    pl.pi, pl.rnd, pl.Q, pl.Coff, pl.len_tab, pl.cnt_rv = pi, rnd, Q, Coff, len_tab, cnt_rv
    pl.node_cidx, pl.node_cpos = cidx, cpos
    pl.nnz_pe, pl.nslots_pe, pl.nloc_pe, pl.loc_per_class = nnz_pe, nslots_pe, nloc_pe, loc_per_class
    pl.n_local = int(len(LI))
    pl.nz_slot_tab, pl.nz_pos_tab, pl.nz_val_tab, pl.nz_seg = nz_slot_tab, nz_pos_tab, nz_val_tab, nz_seg
    pl.red_seg, pl.red_pos_slot, pl.slot_pe, pl.slot_local, pl.slot_node = \
        red_seg, cpos32[slot_node], slot_pe, slot_local, slot_node
    pl.need = need
    pl.need_d = need_d
    pl.mirror = bool(mirror)                         # kernel MIRROR: the outputs w_out are at the x homes (DevIO)
    pl.loc_pair_tab, pl.loc_val_tab, pl.loc_seg = loc_pair_tab, loc_val_tab, loc_seg
    pl.len_row, pl.len_col = len_tab[pe_py], len_tab[pe_px]
    pl.q_row, pl.q_col = Q[:, pe_py].T.astype(np.int32), Q[:, pe_px].T.astype(np.int32)
    pl.x_pe, pl.x_idx = x_pe, x_idx
    pl.x_homes, pl.y_homes, pl.xtab = x_homes, y_homes, x_homes != "legacy"     # table homes: balanced, paired
    pl.y_order = y_order
    pl.x_cols = XCOL                                 # b~ homes are in PE columns 0 .. x_cols - 1 (balanced homes)
    pl.packnz = pl.byteoff = True                    # byte offsets, the only form
    pl.map2, pl.n_pad, pl.pad_pe = map2, n_pad, pad_pe   # kernel MAP2: pairs in nz_slot, pads onto z[MAX_SLOTS - 1]
    assert 4 * CHUNK <= 65536 and 4 * MAX_SLOTS <= 65536, (
        f"byte offsets need 4 x CHUNK and 4 x MAX_SLOTS below 65536 (CHUNK {CHUNK}, MAX_SLOTS {MAX_SLOTS}): make the "
        "plan fit (smaller --chunk, other classes); there is no fallback")
    pl.x_pos_tab, pl.x_seg = x_pos_tab, x_seg
    pl.y_sel, pl.y_pe, pl.y_local_idx, pl.y_seg = y_sel, y_pe, y_local_idx, y_seg
    pl.y_slot, pl.ydst = y_slot, ydst              # the y_local slot of each output (= y_local_idx unless paired)
    # per-round statistics for the per-round table and the model
    # (block by block: a per-nonzero array of source rounds and a mask per round were 6 GB on top of the plan for
    # the fused chr1 system)
    cnt_rp = np.zeros(NR * n_pes, dtype=np.int64)
    for a in range(0, len(J), BLK):
        kk = rnd32[J[a:a + BLK]].astype(np.int64)
        kk *= n_pes
        kk += pe[a:a + BLK]
        cnt_rp += np.bincount(kk, minlength=NR * n_pes)
        del kk
    pl.nnz_pe_rnd_max = cnt_rp.reshape(NR, n_pes).max(axis=1).astype(np.int64)
    del cnt_rp
    pl.rows_class_rnd_max = cnt_rv.max(axis=1)
    pl.pieces_rnd_max = Q.max(axis=1)
    pl.loc_rnd = np.bincount(rnd[LI], minlength=NR)
    _log("done", verbose)
    return pl


def bytes_per_pe(pl, ts=64):
    """Device SRAM of the per-PE arrays (bytes), excluding code and memcpy."""
    b = 0
    b += pl.MAX_NNZ * 4                                                  # nz_slot (slot and pos in one word)
    if getattr(pl, "valp", False):
        b += pl.MAX_VNZ * 4 + (pl.MAX_CH + 1) * (2 if getattr(pl, "pt16", False) else 4)   # nz_val (non-unit), nz_vseg
    elif pl.valued:
        b += pl.MAX_NNZ * 4                                              # nz_val
    iw = 2 if getattr(pl, "pt16", False) else 4                          # an index table entry (PT16: u16)
    b += 3 * (pl.MAX_CH + 1) * iw                                        # nz_seg, red_seg, loc_seg
    b += (2 if getattr(pl, "rp16", False) else 4) * pl.MAX_SLOTS + pl.MAX_SLOTS * 4   # red_pos (RP16: u16), z
    b += 3 * pl.MAX_CH * iw                                              # len_row, len_col, need
    b += 2 * pl.NR * iw                                                  # q_row, q_col
    b += (pl.MAX_X + pl.MAX_Y) * 4 + (pl.MAX_Y + pl.MAX_CH + 1) * iw     # x_local, y_local, y_pos, y_seg
    if getattr(pl, "need_d", None) is not None:
        b += pl.MAX_CH * iw                                              # need_d (MIRROR)
    if getattr(pl, "ydst", False):
        b += pl.MAX_Y * iw                                               # y_dst (YDST: same homes, several words)
    if pl.xtab:
        b += (pl.MAX_X + pl.MAX_CH + 1) * iw                             # x_pos, x_seg (balanced b~ homes)
    i16 = int(getattr(pl, "io16", 0))                                    # y_half / x_half (IO16), whole words
    b += (4 * ((pl.MAX_Y + 1) // 2) if i16 & 1 else 4) + (4 * ((pl.MAX_X + 1) // 2) if i16 & 2 else 4)
    yp = 2 if i16 & 4 else (3 if i16 & 8 else 0)                         # y_pack (packed outputs), whole words
    b += 4 * (((yp + 1) * (-(-pl.MAX_Y // yp)) + 1) // 2) if yp else 4
    b += pl.MAX_LOC * 4 * (2 if pl.valued else 1)                        # loc_pair, loc_val
    b += 3 * pl.CHUNK * 4                                                # buffers: 2 row pieces + column receive
    b += 3 * (2 + ts) * 4                                                # time_buf
    nb_ = int(getattr(pl, "NB", 1))
    if getattr(pl, "mirror", False):
        # MIRROR: w_out (NB blocks of MAX_X: the results at the x homes), x_local's NB - 1 more blocks, m_val (D at
        # the y homes); y_local keeps one block (UP's coupling values)
        b += nb_ * pl.MAX_X * 4 + (nb_ - 1) * pl.MAX_X * 4 + (pl.MAX_Y * 4 if getattr(pl, "mval", False) else 4)
    else:
        b += (nb_ - 1) * (pl.MAX_X + pl.MAX_Y) * 4                      # batched launch: NB right-hand sides, results
    return b


def describe(pl):
    nnz = pl.nnz_pe
    return (f"plan (DLD): K={pl.K:,} rounds={pl.NR} S={pl.S} G={pl.G} CHUNK={pl.CHUNK} R={pl.R} "
            f"values={'f32' if pl.valued else 'binary'}\n"
            f"  nnz/PE (reduce path): max={pl.MAX_NNZ} mean={nnz.mean():.1f} "
            f"(imbalance {pl.MAX_NNZ / max(nnz.mean(), 1e-9):.2f}x)\n"
            f"  slots/PE: max={pl.MAX_SLOTS} mean={pl.nslots_pe.mean():.1f}\n"
            f"  intra-chunk edges (diagonal local solve): {pl.n_local:,} total, max {pl.MAX_LOC} per diagonal\n"
            f"  chunks/class: max={pl.MAX_CH} (K/S = {pl.K / pl.S:.0f} rows per class); "
            f"largest (class, round) = {int(pl.cnt_rv.max())} rows\n"
            f"  homes per PE: x {pl.MAX_X} ({pl.x_homes}, {getattr(pl, 'x_cols', pl.S)} PE column(s)), y {pl.MAX_Y} "
            f"({pl.y_homes}{', PE rows in row order' if getattr(pl, 'y_order', 'plan') == 'natural' else ''}; {len(pl.y_sel):,} output rows, mean {len(pl.y_sel) / pl.n_pes:.2f} per PE)\n"
            f"  device bytes/PE (tables+buffers): {bytes_per_pe(pl):,} of 49,152")


def device_params(pl, ts=64):
    return dict(S=pl.S, G=pl.G, CHUNK=pl.CHUNK, R=pl.R, NR=pl.NR, MAX_NNZ=pl.MAX_NNZ,
                MAX_SLOTS=pl.MAX_SLOTS, MAX_CH=pl.MAX_CH, MAX_X=pl.MAX_X, MAX_Y=pl.MAX_Y, XC=pl.XC, MAX_LOC=pl.MAX_LOC,
                VALUED=(2 if getattr(pl, "valp", False) else int(pl.valued)), MAX_TS=ts, XTAB=int(pl.xtab),
                **({"YDST": 1} if getattr(pl, "ydst", False) else {}),
                **({"MAP2": 1} if getattr(pl, "map2", False) else {}))


# ------------------------------------------------------------------------------------------------
# auxiliary-column layout (layout_aux.csl, aux_geom.py): the plan is made for the S classes on a logical S x S grid;
# the device grid is W x S with the class columns in order and the auxiliary columns between them
# ------------------------------------------------------------------------------------------------
def aux_cols(W, g):
    """Class columns of the W-wide auxiliary layout with g class columns per segment: every column except
    0, g + 1, 2 (g + 1), ... and W - 1. Every segment must have at least two class columns (the kernel assumes each
    auxiliary PE has a class chain coming in, whichever class PE of the segment is the diagonal)."""
    aux = sorted(set(range(0, W - 1, g + 1)) | {W - 1})
    assert g >= 2 and all(b - a - 1 >= 2 for a, b in zip(aux[:-1], aux[1:])), \
        f"aux layout W={W} g={g}: a segment has fewer than two class columns (auxiliary columns {aux})"
    s = set(aux)
    return np.array([x for x in range(W) if x not in s], dtype=np.int64)


def aux_width(S, g):
    """PE columns the auxiliary layout needs for S classes (None if S classes do not fill whole segments legally)."""
    for W in range(S + 2, S + S // g + 4):
        try:
            if len(aux_cols(W, g)) == S:
                return W
        except AssertionError:
            pass
    return None


AUX_LANE_TABLES = ("len_row", "q_row")           # the same on every PE of a PE row: auxiliary PEs need them too


def aux_expand(name, flat, L, S, cols, W):
    """A logical per-PE table (L words on each of S x S PEs, flat[j * S * S + px * S + py]) on the W x S device
    grid: class columns keep their tables; auxiliary columns get zeros, except the row tables (AUX_LANE_TABLES)."""
    a = np.asarray(flat).reshape(L, S, S)
    out = np.zeros((L, W, S), dtype=a.dtype)
    out[:, cols, :] = a
    if name in AUX_LANE_TABLES:
        auxc = np.setdiff1d(np.arange(W), cols)
        out[:, auxc, :] = a[:, :1, :]
    return out.reshape(-1)


def aux_contract(flat, L, S, cols, W):
    """The class columns of a device array (L words on each of W x S PEs) as a logical S x S per-PE array."""
    return np.ascontiguousarray(np.asarray(flat).reshape(L, W, S)[:, cols, :]).reshape(-1)


# ------------------------------------------------------------------------------------------------
# memcpy buffers (COL_MAJOR: flat[j * n_pes + pe] = PE[pe][j])
# ------------------------------------------------------------------------------------------------
def _flat_from_tab(tab2d):
    return np.ascontiguousarray(tab2d.T).reshape(-1)


def _flat_from_scatter(values, pe, idx, Lmax, n_pes, dtype):
    flat = np.zeros(Lmax * n_pes, dtype=dtype)
    # block by block: the 64-bit positions of 1.1 B nonzeros at once were 18-26 GB of temporaries (fused chr1)
    BLK = 1 << 25
    for a in range(0, len(values), BLK):
        k = np.asarray(idx[a:a + BLK]).astype(np.int64)
        k *= n_pes
        k += np.asarray(pe[a:a + BLK])
        flat[k] = values[a:a + BLK]
    return flat


def pack_x(pl, bt):
    """Flat x_local buffer for a prescaled right-hand side b~ (float32)."""
    bt = np.asarray(bt, dtype=np.float32)
    if pl.src_rows is None:
        return _flat_from_scatter(bt, pl.x_pe, pl.x_idx, pl.MAX_X, pl.n_pes, np.float32)
    nz = np.flatnonzero(bt)
    assert np.isin(nz, pl.src_rows).all(), "b is nonzero on a row with inputs: plan with b_sources off"
    s = pl.src_rows
    return _flat_from_scatter(bt[s], pl.x_pe[s], pl.x_idx[s], pl.MAX_X, pl.n_pes, np.float32)


# PT16 builds (compile_dld.py --pt16 1, kernel PT16) hold these index tables as u16 on the device
PT16_TABLES = ("nz_seg", "nz_vseg", "red_seg", "len_row", "len_col", "need", "need_d", "q_row", "q_col", "loc_seg",
               "x_pos", "x_seg", "y_pos", "y_seg", "y_dst")


def table_bits(name, cparams):
    """16 or 32: the width on the device of host table `name` for a build with compile params `cparams` (the params
    dict of artifact_path.json). The host arrays stay int32 either way: a 16-bit memcpy sends the low half of each
    word. Builds without RP16 / PT16 in their params are 32-bit (the drivers keep launching older builds).
    The host tables are byte offsets: an older build with element-index tables (PACKNZ in its params
    without BYTEOFF 1) would read them 4x too far, so it is refused."""
    assert "PACKNZ" not in cparams or int(cparams.get("BYTEOFF", 0)) == 1, (
        "a build with element-index tables: the host now writes byte offsets; rebuild it")
    if name == "red_pos" and int(cparams.get("RP16", 0)):
        return 16
    if name in PT16_TABLES and int(cparams.get("PT16", 0)):
        return 16
    return 32


def check_pt16(pl):
    """PT16: every index table value in 0 .. 65535 (raises otherwise)."""
    tabs = {nm: getattr(pl, nm, None) for nm in ("nz_seg", "nz_vseg", "red_seg", "len_row", "len_col", "need", "need_d",
                                                "q_row", "q_col", "loc_seg", "x_seg", "y_seg")}
    tabs["y_pos"] = pl.node_cpos[pl.y_sel]
    if getattr(pl, "xtab", False):
        tabs["x_pos"] = pl.x_pos_tab[0]
    if getattr(pl, "ydst", False):
        tabs["y_dst"] = np.asarray(pl.y_slot)
    for nm, t in tabs.items():
        if t is None or np.size(t) == 0:
            continue
        lo, hi = int(np.min(t)), int(np.max(t))
        assert 0 <= lo and hi <= 0xFFFF, f"PT16: table {nm} has values {lo} .. {hi}, outside 0 .. 65535"


def build_buffers(pl, bt, consume=False):
    """All host->device buffers: name -> (flat array, per-PE length). Order = H2D order.
    bt=None builds only matrix tables for callers that send their own input before solving.
    consume: drop the plan's per-nonzero tables as soon as their buffers exist (the driver: it builds the buffers
    once; with 1.1 B nonzeros the tables and the buffers together do not fit the worker's memory)."""
    n = pl.n_pes
    bufs = {}
    v, pe, loc = pl.nz_slot_tab
    # every index the @maps read is a byte offset (x 4; the only form): one word per nonzero,
    # slot*4 | (pos*4) << 16, a u32's bits in the i32 table
    assert 4 * pl.MAX_SLOTS <= 65536 and 4 * pl.CHUNK <= 65536, "byte offsets below 65536"
    v = ((v.astype(np.uint32) << np.uint32(2)) | (pl.nz_pos_tab[0].astype(np.uint32) << np.uint32(18))).view(np.int32)
    if consume:
        pl.nz_slot_tab = pl.nz_pos_tab = None
    bufs["nz_slot"] = (_flat_from_scatter(v, pe, loc, pl.MAX_NNZ, n, np.int32), pl.MAX_NNZ)
    del v
    if getattr(pl, "valp", False):
        v, pe, loc = pl.nz_val_tab
        bufs["nz_val"] = (_flat_from_scatter(v, pe, loc, pl.MAX_VNZ, n, np.float32), pl.MAX_VNZ)
        bufs["nz_vseg"] = (_flat_from_tab(pl.nz_vseg), pl.MAX_CH + 1)
    elif pl.valued:
        v, pe, loc = pl.nz_val_tab
        bufs["nz_val"] = (_flat_from_scatter(v, pe, loc, pl.MAX_NNZ, n, np.float32), pl.MAX_NNZ)
    if consume:
        pl.nz_val_tab = None
    del pe, loc
    bufs["nz_seg"] = (_flat_from_tab(pl.nz_seg), pl.MAX_CH + 1)
    bufs["red_pos"] = (_flat_from_scatter(pl.red_pos_slot.astype(np.int32) << 2, pl.slot_pe, pl.slot_local,
                                          pl.MAX_SLOTS, n, np.int32), pl.MAX_SLOTS)
    bufs["red_seg"] = (_flat_from_tab(pl.red_seg), pl.MAX_CH + 1)
    bufs["len_row"] = (_flat_from_tab(pl.len_row), pl.MAX_CH)
    bufs["len_col"] = (_flat_from_tab(pl.len_col), pl.MAX_CH)
    bufs["need"] = (_flat_from_tab(pl.need), pl.MAX_CH)
    if getattr(pl, "need_d", None) is not None:
        bufs["need_d"] = (_flat_from_tab(pl.need_d), pl.MAX_CH)
    if getattr(pl, "mval_home", None) is not None:                    # mirror: D at the y homes (kernel m_val)
        bufs["m_val"] = (np.ascontiguousarray(pl.mval_home).reshape(-1), pl.MAX_Y)
    bufs["q_row"] = (_flat_from_tab(pl.q_row), pl.NR)
    bufs["q_col"] = (_flat_from_tab(pl.q_col), pl.NR)
    v, pe, loc = pl.loc_pair_tab
    v = np.asarray(v).astype(np.uint32) << np.uint32(2)    # d | s << 16 -> d*4 | (s*4) << 16 (byte offsets)
    bufs["loc_pair"] = (_flat_from_scatter(v, pe, loc, pl.MAX_LOC, n, np.uint32), pl.MAX_LOC)
    if pl.valued:
        v, pe, loc = pl.loc_val_tab
        bufs["loc_val"] = (_flat_from_scatter(v, pe, loc, pl.MAX_LOC, n, np.float32), pl.MAX_LOC)
    bufs["loc_seg"] = (_flat_from_tab(pl.loc_seg), pl.MAX_CH + 1)
    bufs["y_pos"] = (_flat_from_scatter(pl.node_cpos[pl.y_sel].astype(np.int32), pl.y_pe, pl.y_local_idx, pl.MAX_Y, n,
                                        np.int32), pl.MAX_Y)
    bufs["y_seg"] = (_flat_from_tab(pl.y_seg), pl.MAX_CH + 1)
    if getattr(pl, "ydst", False):                                       # kernel YDST: slot of output yk
        bufs["y_dst"] = (_flat_from_scatter(np.asarray(pl.y_slot).astype(np.int32), pl.y_pe, pl.y_local_idx,
                                            pl.MAX_Y, n, np.int32), pl.MAX_Y)
    if pl.xtab:                                                          # balanced b~ homes (XTAB = 1)
        v, pe, loc = pl.x_pos_tab
        bufs["x_pos"] = (_flat_from_scatter(v, pe, loc, pl.MAX_X, n, np.int32), pl.MAX_X)
        bufs["x_seg"] = (_flat_from_tab(pl.x_seg), pl.MAX_CH + 1)
    if bt is not None:
        bufs["x_local"] = (pack_x(pl, bt), pl.MAX_X)
    return bufs


def gather_y(pl, y_local_flat):
    """x at the output rows pl.y_sel (same order)."""
    return y_local_flat[np.asarray(getattr(pl, "y_slot", pl.y_local_idx)) * pl.n_pes + pl.y_pe]


# ------------------------------------------------------------------------------------------------
# self-checks
# ------------------------------------------------------------------------------------------------
def nz_val_full(pl, bufs):
    """The value of every nonzero as a (MAX_NNZ, n_pes) array, the way the device reads the tables. valp: the
    device has values for the tail of each column-chunk segment only; the others are 1."""
    n = pl.n_pes
    if not getattr(pl, "valp", False):
        return bufs["nz_val"][0].reshape(pl.MAX_NNZ, n)
    part = bufs["nz_val"][0].reshape(pl.MAX_VNZ, n)
    seg = bufs["nz_seg"][0].reshape(pl.MAX_CH + 1, n)
    vseg = bufs["nz_vseg"][0].reshape(pl.MAX_CH + 1, n)
    full = np.ones((pl.MAX_NNZ, n), dtype=np.float32)
    for pe in np.flatnonzero(vseg[pl.MAX_CH] > 0):
        nv = np.diff(vseg[:, pe])
        for c in np.flatnonzero(nv):
            full[seg[c + 1, pe] - nv[c]:seg[c + 1, pe], pe] = part[vseg[c, pe]:vseg[c + 1, pe], pe]
    return full


def nz_tables(pl, bufs):
    """nz_slot as (slot, pos) (MAX_NNZ, n_pes) arrays of element indices, decoded from the byte-offset word the device
    reads (slot*4 | (pos*4) << 16 in a u32's bits)."""
    u = bufs["nz_slot"][0].reshape(pl.MAX_NNZ, pl.n_pes).view(np.uint32)
    return (u & 0xFFFF).astype(np.int64) >> 2, (u >> 16).astype(np.int64) >> 2


def red_pos_table(pl, bufs):
    """red_pos as (MAX_SLOTS, n_pes) element positions (the table holds byte offsets, pos * 4)."""
    return bufs["red_pos"][0].reshape(pl.MAX_SLOTS, pl.n_pes) >> 2


def loc_pair_table(pl, bufs):
    """loc_pair as (MAX_LOC, n_pes) int64 words d | s << 16 in element indices (the table holds d*4 | (s*4) << 16)."""
    return bufs["loc_pair"][0].reshape(pl.MAX_LOC, pl.n_pes).astype(np.int64) >> 2


def reconstruct_N(pl, bufs):
    """Rebuild N (COO) from the per-PE tables exactly as the device reads them."""
    n, S, K = pl.n_pes, pl.S, pl.K
    # (class, chunk, pos) -> node
    lookup = np.full(S * pl.MAX_CH * pl.CHUNK, -1, dtype=np.int64)
    lookup[(pl.pi * pl.MAX_CH + pl.node_cidx) * pl.CHUNK + pl.node_cpos] = np.arange(K)
    nz_slot, nz_pos = nz_tables(pl, bufs)
    nz_seg = bufs["nz_seg"][0].reshape(pl.MAX_CH + 1, n)
    nz_val = nz_val_full(pl, bufs) if pl.valued else None
    red_pos = red_pos_table(pl, bufs)
    red_seg = bufs["red_seg"][0].reshape(pl.MAX_CH + 1, n)
    rows, cols, vals = [], [], []
    for pe in range(n):
        px, py = pe // S, pe % S
        if nz_seg[pl.MAX_CH, pe] == 0:
            continue
        # slot -> node via red_seg/red_pos (row chunk of each slot)
        ns = int(red_seg[pl.MAX_CH, pe])
        slot_chunk = np.repeat(np.arange(pl.MAX_CH), np.diff(red_seg[:, pe]))
        slot_node = lookup[(py * pl.MAX_CH + slot_chunk) * pl.CHUNK + red_pos[:ns, pe]]
        cnt = np.diff(nz_seg[:, pe])
        cc = np.repeat(np.arange(pl.MAX_CH), cnt)
        m = int(nz_seg[pl.MAX_CH, pe])
        if getattr(pl, "map2", False):                              # MAP2: the pads (slot MAX_SLOTS - 1) are not in N
            real = np.flatnonzero(nz_slot[:m, pe] != pl.MAX_SLOTS - 1)
            j = lookup[(px * pl.MAX_CH + cc[real]) * pl.CHUNK + nz_pos[real, pe]]
            rows.append(slot_node[nz_slot[real, pe]]); cols.append(j)
            vals.append(np.ones(len(real), np.float32))
            continue
        j = lookup[(px * pl.MAX_CH + cc) * pl.CHUNK + nz_pos[:m, pe]]
        i = slot_node[nz_slot[:m, pe]]
        rows.append(i); cols.append(j)
        vals.append(nz_val[:m, pe] if pl.valued else np.ones(m, np.float32))
    pair = loc_pair_table(pl, bufs)
    lseg = bufs["loc_seg"][0].reshape(pl.MAX_CH + 1, n)
    lval = bufs["loc_val"][0].reshape(pl.MAX_LOC, n) if pl.valued else None
    for v in range(S):
        pe = v * S + v
        m = int(lseg[pl.MAX_CH, pe])
        if m == 0:
            continue
        cc = np.repeat(np.arange(pl.MAX_CH), np.diff(lseg[:, pe]))
        pr = pair[:m, pe].astype(np.int64)
        i = lookup[(v * pl.MAX_CH + cc) * pl.CHUNK + (pr & 0xFFFF)]
        j = lookup[(v * pl.MAX_CH + cc) * pl.CHUNK + (pr >> 16)]
        rows.append(i); cols.append(j)
        vals.append(lval[:m, pe] if pl.valued else np.ones(m, np.float32))
    rows = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    cols = np.concatenate(cols) if cols else np.zeros(0, np.int64)
    vals = np.concatenate(vals) if vals else np.zeros(0, np.float32)
    assert (rows >= 0).all() and (cols >= 0).all(), "table points at an empty chunk position"
    return sp.coo_matrix((vals.astype(np.float64), (rows, cols)), shape=(K, K)).tocsr()


# ------------------------------------------------------------------------------------------------
# host emulator: device order of float32 operations
# ------------------------------------------------------------------------------------------------
def chain_order(S, G, v):
    """Summation order of row v's two-phase reduce. Returns (east_segments, west_segments): per side, a
    list of segments from the farthest to the nearest, each a list of px from far to near; the last px of
    a segment is its leader."""
    out = []
    for side in (-1, +1):                       # -1: east side px < v (sends EAST), +1: west side px > v
        dmax = v if side < 0 else S - 1 - v
        segs = []
        for k in range((dmax + G - 1) // G - 1, -1, -1) if dmax > 0 else []:
            lo, hi = k * G + 1, min((k + 1) * G, dmax)
            segs.append([v + side * d for d in range(hi, lo - 1, -1)])
        out.append(segs)
    return out


def emulate(pl, bufs):
    """Run the per-PE algorithm with the device's float32 operation order; return flat y_local."""
    n, S, R, MC = pl.n_pes, pl.S, pl.R, pl.MAX_CH
    f32 = np.float32
    nz_slot, nz_pos = nz_tables(pl, bufs)
    nz_val = nz_val_full(pl, bufs) if pl.valued else None
    nz_seg = bufs["nz_seg"][0].reshape(MC + 1, n)
    red_pos = red_pos_table(pl, bufs)
    red_seg = bufs["red_seg"][0].reshape(MC + 1, n)
    need = bufs["need"][0].reshape(MC, n)
    pair = loc_pair_table(pl, bufs)
    lval = bufs["loc_val"][0].reshape(pl.MAX_LOC, n) if pl.valued else None
    lseg = bufs["loc_seg"][0].reshape(MC + 1, n)
    x_local = bufs["x_local"][0].reshape(pl.MAX_X, n)
    if pl.xtab:
        x_pos = bufs["x_pos"][0].reshape(pl.MAX_X, n)
        x_seg = bufs["x_seg"][0].reshape(MC + 1, n)
    y_local = np.zeros((pl.MAX_Y, n), dtype=f32)
    y_pos = bufs["y_pos"][0].reshape(pl.MAX_Y, n)
    y_seg = bufs["y_seg"][0].reshape(MC + 1, n)
    y_dst = bufs["y_dst"][0].reshape(pl.MAX_Y, n).astype(np.int64) if "y_dst" in bufs else None
    z = np.zeros((pl.MAX_SLOTS, n), dtype=f32)
    applied = np.zeros(n, dtype=np.int64)            # column chunks applied per PE
    orders = [chain_order(S, pl.G, v) for v in range(S)]

    def pack(pe, c, ln):
        px = pe // S
        buf = np.zeros(ln, dtype=f32)
        a, b = red_seg[c, pe], red_seg[c + 1, pe]
        if b > a:
            buf[red_pos[a:b, pe]] = z[a:b, pe]
        if pl.xtab:                                  # table homes (kernel XTAB = 1)
            if c < pl.XC:
                a, b = x_seg[c, pe], x_seg[c + 1, pe]
                if b > a:
                    buf[x_pos[a:b, pe]] += x_local[a:b, pe]
        elif ln > px and c < pl.XC:
            nx = (ln - px + S - 1) // S
            buf[px:px + nx * S:S] += x_local[c * R:c * R + nx, pe]
        return buf

    def apply(pe, c, buf):
        a, b = nz_seg[c, pe], nz_seg[c + 1, pe]
        if b > a:
            t = buf[nz_pos[a:b, pe]]
            if pl.valued:
                t = (nz_val[a:b, pe] * t).astype(f32)
            np.add.at(z[:, pe], nz_slot[a:b, pe], t)
        a, b = y_seg[c, pe], y_seg[c + 1, pe]
        if b > a:
            if y_dst is not None:
                y_local[y_dst[a:b, pe], pe] = buf[y_pos[a:b, pe]]
            else:
                y_local[a:b, pe] = buf[y_pos[a:b, pe]]
        applied[pe] += 1

    for r in range(pl.NR):
        for t in range(int(pl.Q[r].max())):
            for v in range(S):
                if t >= pl.Q[r, v]:
                    continue
                c = int(pl.Coff[r, v] + t)
                ln = int(pl.len_tab[v, c])
                for px in range(S):
                    pe = px * S + v
                    assert applied[pe] >= need[c, pe], f"need violated at PE ({px},{v}) chunk {c}"
                halves = []
                for segs in orders[v]:
                    lead = None                              # leader-chain value from the farther leader
                    for seg in segs:
                        acc = None
                        for px in seg[:-1]:                  # members, far to near: out = mine + in
                            mine = pack(px * S + v, c, ln)
                            acc = mine if acc is None else (mine + acc).astype(f32)
                        ldr = seg[-1]
                        mine = pack(ldr * S + v, c, ln)
                        if acc is not None:
                            mine = (mine + acc).astype(f32)  # op A: red += seg_in
                        lead = mine if lead is None else (mine + lead).astype(f32)   # op B
                    halves.append(lead)
                buf = pack(v * S + v, c, ln)
                for h in halves:                             # east half (from px < v) first
                    if h is not None:
                        buf = (buf + h).astype(f32)
                pe = v * S + v
                a, b = lseg[c, pe], lseg[c + 1, pe]
                for k in range(a, b):                        # local solve, row order
                    d, s = int(pair[k, pe] & 0xFFFF), int(pair[k, pe] >> 16)
                    term = f32(lval[k, pe] * buf[s]) if pl.valued else buf[s]
                    buf[d] = f32(buf[d] + term)
                for py in range(S):                          # multicast down column v + apply
                    apply(v * S + py, c, buf)
    return y_local.reshape(-1)


def emulate_aux(pl, bufs, W, g):
    """The auxiliary-column kernel (pe_program_aux.csl, layout_aux.csl) on the plan's tables, with the device's
    float32 operation order; returns the flat y_local of the plan PEs (as emulate()).

    Per row piece of class v (PE row v): the class PEs except the diagonal pack and chain away from R into the
    auxiliary PE at the far end of their segment (out = mine + in); an auxiliary PE sends (chain from further out) +
    (its segment); R sends (east chain) + (west chain) to the diagonal D; D adds its own slots and the b~ homed on
    it, runs the local solve and multicasts; every class PE of the column applies."""
    n, S, R, MC = pl.n_pes, pl.S, pl.R, pl.MAX_CH
    f32 = np.float32
    cols = aux_cols(W, g)
    assert len(cols) == S
    E = sorted(set(range(W)) - set(int(x) for x in cols))
    cls = {int(x): c for c, x in enumerate(cols)}
    nz_slot, nz_pos = nz_tables(pl, bufs)
    nz_val = nz_val_full(pl, bufs) if pl.valued else None
    nz_seg = bufs["nz_seg"][0].reshape(MC + 1, n)
    red_pos = red_pos_table(pl, bufs)
    red_seg = bufs["red_seg"][0].reshape(MC + 1, n)
    need = bufs["need"][0].reshape(MC, n)
    pair = loc_pair_table(pl, bufs)
    lval = bufs["loc_val"][0].reshape(pl.MAX_LOC, n) if pl.valued else None
    lseg = bufs["loc_seg"][0].reshape(MC + 1, n)
    x_local = bufs["x_local"][0].reshape(pl.MAX_X, n)
    if pl.xtab:
        x_pos = bufs["x_pos"][0].reshape(pl.MAX_X, n)
        x_seg = bufs["x_seg"][0].reshape(MC + 1, n)
    y_local = np.zeros((pl.MAX_Y, n), dtype=f32)
    y_pos = bufs["y_pos"][0].reshape(pl.MAX_Y, n)
    y_seg = bufs["y_seg"][0].reshape(MC + 1, n)
    y_dst = bufs["y_dst"][0].reshape(pl.MAX_Y, n).astype(np.int64) if "y_dst" in bufs else None
    z = np.zeros((pl.MAX_SLOTS, n), dtype=f32)
    applied = np.zeros(n, dtype=np.int64)

    def homed(pe, c, ln, buf):
        px = pe // S                                 # the class of the PE's column (the kernel's lpx)
        if pl.xtab:
            if c < pl.XC:
                a, b = x_seg[c, pe], x_seg[c + 1, pe]
                if b > a:
                    buf[x_pos[a:b, pe]] += x_local[a:b, pe]
        elif ln > px and c < pl.XC:
            nx = (ln - px + S - 1) // S
            buf[px:px + nx * S:S] += x_local[c * R:c * R + nx, pe]

    def pack(pe, c, ln):                             # member: cleared buffer, my slots, the b~ homed here
        buf = np.zeros(ln, dtype=f32)
        a, b = red_seg[c, pe], red_seg[c + 1, pe]
        if b > a:
            buf[red_pos[a:b, pe]] = z[a:b, pe]
        homed(pe, c, ln, buf)
        return buf

    def apply(pe, c, buf):
        a, b = nz_seg[c, pe], nz_seg[c + 1, pe]
        if b > a:
            t = buf[nz_pos[a:b, pe]]
            if pl.valued:
                t = (nz_val[a:b, pe] * t).astype(f32)
            np.add.at(z[:, pe], nz_slot[a:b, pe], t)
        a, b = y_seg[c, pe], y_seg[c + 1, pe]
        if b > a:
            if y_dst is not None:
                y_local[y_dst[a:b, pe], pe] = buf[y_pos[a:b, pe]]
            else:
                y_local[a:b, pe] = buf[y_pos[a:b, pe]]
        applied[pe] += 1

    def add(a, b):
        return b if a is None else a if b is None else (a + b).astype(f32)

    for r in range(pl.NR):
        for t in range(int(pl.Q[r].max())):
            for v in range(S):
                if t >= pl.Q[r, v]:
                    continue
                c = int(pl.Coff[r, v] + t)
                ln = int(pl.len_tab[v, c])
                xd = int(cols[v])
                sd = max(k for k in range(len(E)) if E[k] < xd)
                rr = sd if xd - E[sd] <= E[sd + 1] - xd else sd + 1
                for lp in range(S):
                    if lp != v:
                        assert applied[lp * S + v] >= need[c, lp * S + v], f"need violated at class PE ({lp},{v}) chunk {c}"

                def side(ks, west):
                    lead = None
                    for k in ks:                                      # auxiliary PEs, far to near
                        a_, b_ = (E[k], E[k + 1]) if west else (E[k - 1], E[k])
                        xs = range(b_ - 1, a_, -1) if west else range(a_ + 1, b_)   # the chain runs away from R
                        acc = None
                        for x in xs:
                            if x == xd:
                                continue                              # D is not in the chain
                            mine = pack(cls[x] * S + v, c, ln)
                            acc = mine if acc is None else (mine + acc).astype(f32)   # out = buf + in
                        lead = acc if lead is None else add(lead, acc)                # out = chain in + my segment
                    return lead

                west = side(range(0, rr), True)
                east = side(range(len(E) - 1, rr, -1), False)
                piece = add(east, west)                               # R: out = east chain + west chain
                buf = np.zeros(ln, dtype=f32) if piece is None else piece.copy()
                pe = v * S + v
                a, b = red_seg[c, pe], red_seg[c + 1, pe]
                if b > a:                                             # D: my own slots, then the b~ homed here
                    buf[red_pos[a:b, pe]] = (buf[red_pos[a:b, pe]] + z[a:b, pe]).astype(f32)
                homed(pe, c, ln, buf)
                a, b = lseg[c, pe], lseg[c + 1, pe]
                for k in range(a, b):
                    d, s_ = int(pair[k, pe] & 0xFFFF), int(pair[k, pe] >> 16)
                    term = f32(lval[k, pe] * buf[s_]) if pl.valued else buf[s_]
                    buf[d] = f32(buf[d] + term)
                for py in range(S):
                    apply(v * S + py, c, buf)
    return y_local.reshape(-1)
