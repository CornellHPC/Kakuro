#!/usr/bin/env python3
"""
prof_cp.py — the critical path of ONE DLD solve, measured: from the event logs of every PE of an aligned-start --prof
build (square kernel).

Input: prof_buf of the whole S x S grid (kernel PROF > 0: per PE, in the order they happened, (id << 12 | piece, TSC low
32 bits)) and time_buf slots 0 / 1 (the solve's start after the --align wait, and its end). With --align every PE stamps
slot 0 when all PEs start together (to the accuracy of the launch-stagger constants), so the event times, counted from
each PE's slot 0, are on one clock.

Walk (backwards from the PE that finishes last):
  * A PE's log is the serial timeline of its CE. An event emitted inside a task (apply end, pack start / end, issue
    of a reduce op, local solve end, multicast issue, root apply end, receive issue) follows the previous entry of the
    same PE: the interval is CE work, booked by what the later event closes (apply 2 / 12, pack 4, local solve 9;
    anything else is task code: scheduling, issuing ops, the event stamps themselves).
  * An event that starts a task (receive done 1, stage done 6 / 8, multicast done 11) runs when its stream has
    finished AND the CE is free. Every task stamps its end (13), so the previous local entry is when the CE became
    free; a queued task then starts `tail` cycles later (the task switch: the 10th percentile of every gap from a
    task end to the next task start, 39-42 cycles on the simulator, the dominant mode). A gap within tail + margin:
    the CE was busy, follow the local entry (task code). Otherwise the stream bound it: jump to the binding post, the latest post of the PEs whose data the
    stream needs (the stream cannot finish before they posted; the FIFO of the combine ops (32 words) and the router
    queues decouple everything else for short pieces, measured on the simulator):
      - receive done 1 at (x, y), piece k: the diagonal (x, x)'s multicast issue 10 of k, its own receive issue 0,
        and the receive issues of the PEs between them in column x (the multicast passes their routers);
      - multicast done 11 at (x, x): its own issue and the receive issues of every PE of column x;
      - stage done at the diagonal (y, y): stage 2 (8) the reduce-op issues (7, else 5) of k by every PE of row y,
        stage 1 (6) those of the west half;
      - stage done at a member or leader: its own issue and those upstream of it on its side of the row
        (pe_program.csl select_role: leaders at distance d with (d - 1) % G == 0; a member's segment runs out to the
        next multiple of G; a leader's stage 1 = its segment, stage 2 = everything farther out).
    Longer pieces couple more (measured on the CS-3, chr21: every set below has 0 of its completions logged before
    the set's latest post, on a clock with 0 of 12.8 M task starts before a strict source):
      - receive done: + every receiver of the column when the piece has more than 512 words;
      - stage 1 at the diagonal: the whole row when more than 32 words (the FIFO into stage 2 holds 32);
      - stage 1 at a leader: its stage-2 set when more than 32 words;
      - a send (stage 2 off the diagonal): + the next PE down the chain when more than 512 words.
    Beyond these the chain decouples (a send is logged before the diagonal's own post in 30 % of pieces > 512 words).
    The jump is booked as multicast or reduce communication: words + hops + the wait for the latest post.
  * The first entry of a PE is booked as start (from the aligned start), the last as finish (to the end stamp).
The steps add up to the end time exactly (they telescope). Only the cross-PE jumps depend on the common clock; their sum
absorbs its error, the intra-PE steps are exact. Clock shifts of a cycles per PE column and b per PE row (what the
LAUNCH_STAGGER fits leave after the --align wait: 0.3-0.7) re-run the walk to show how the split depends on the clock,
and the grid-wide count of completions logged before their stream's latest post measures the clock's error.

Event-log cost: issue_combine stamps ev 5 and ev 7 back to back, so their difference is the cost of one ev() call; each
in-task step on the path carries one (reported; compare with the same build without --prof for the real total).

    python3 prof_cp.py <prof_events.npz>     # re-run the analysis on a saved log (run_dld_test.py --prof-save)
"""
import sys

import numpy as np

COL_ISSUE, COL_DONE, APPLY_END, PACK_START, PACK_END, S1_ISSUE, S1_DONE, S2_ISSUE, S2_DONE, LOC_END, BC_ISSUE, \
    BC_DONE, ROOT_APPLY_END, TASK_END = range(14)
NAMES = ["col_issue", "col_done", "apply_end", "pack_start", "pack_end", "s1_issue", "s1_done", "s2_issue", "s2_done",
         "loc_end", "bc_issue", "bc_done", "root_apply_end", "task_end"]
NEV = len(NAMES)
TASK_START = (COL_DONE, S1_DONE, S2_DONE, BC_DONE)
CATS = ["start", "multicast", "reduce", "apply", "pack", "local", "task", "finish"]
COMM, COMPUTE = ("multicast", "reduce"), ("apply", "pack", "local")
BOOK = {APPLY_END: "apply", ROOT_APPLY_END: "apply", PACK_END: "pack", LOC_END: "local"}
LOOK = {COL_ISSUE: 0, BC_ISSUE: 1, S1_ISSUE: 2, S2_ISSUE: 3}       # the posts the walk looks up across PEs


def load(pb, ts):
    """pb: (2 * PROF, n) uint32 prof_buf (column index = px * S + py); ts: (4, n) time_buf words 0, 1 (slot 0) and
    3, 4 (slot 1). Returns ids (int16, -1 empty), pcs (int16), t (int32 cycles from the PE's slot 0), n_ev, end."""
    pb = np.asarray(pb, dtype=np.uint32)
    ts = np.asarray(ts, dtype=np.uint32)
    t00 = (ts[0] & 0xFFFF) | ((ts[1] & 0xFFFF) << 16)
    t01 = (ts[2] & 0xFFFF) | ((ts[3] & 0xFFFF) << 16)
    raw_id = pb[0::2]
    valid = (raw_id | pb[1::2]) != 0
    n_ev = valid.sum(axis=0)
    # the log is written in order from entry 0: no valid entry after an empty one
    first_empty = np.where(valid.all(axis=0), valid.shape[0], np.argmin(valid, axis=0))
    assert (first_empty == n_ev).all(), "an event log with a gap"
    t = (pb[1::2] - t00[None, :]).astype(np.int32)              # uint32 arithmetic wraps: cycles since slot 0
    t[~valid] = -1
    ids = (raw_id >> 12).astype(np.int16)
    pcs = (raw_id & 0xFFF).astype(np.int16)
    ids[~valid] = -1
    pcs[~valid] = -1
    end = ((t01 - t00) & 0xFFFFFFFF).astype(np.int64)
    return ids, pcs, t, n_ev, end


# ---------------- phase markers, the compact format, saving ----------------
# Event 14 is a phase marker (pe_program.csl ev): its piece field says which. A log of a MIRROR solve or of a PCA /
# Lanczos step holds several phases one after the other, each with its own piece numbering.
PHASE = 14
PH_SOLVE, PH_DOWN, PH_UPDONE, PH_PASS1, PH_PASS2, PH_PROJ, PH_PROJ_END, PH_STEP, PH_ALIGNED, PH_END = \
    0, 1, 2, 3, 4, 5, 6, 7, 8, 15
PH_NAMES = {PH_SOLVE: "solve_begin", PH_DOWN: "down_begin", PH_UPDONE: "down_done", PH_PASS1: "pass1_begin",
            PH_PASS2: "pass2_begin", PH_PROJ: "proj_begin", PH_PROJ_END: "proj_end", PH_STEP: "step_end",
            PH_ALIGNED: "aligned_start", PH_END: "end"}


def normalize(raw, PROF, PROFW=2):
    """prof_buf of n PEs as read from the device, (words, n) uint32, in either format (kernel PROFW) -> (pb, n_ev,
    complete): pb (2 * nmax, n) uint32 in the two-word format (id << 12 | piece, TSC low 32 bits), n_ev the entries of
    each PE, complete[pe] = its end marker (14, 15) was found. Entries after the end marker are cleared: prof_buf
    keeps what an earlier, longer log left there. A log without the marker (a build before the markers, or a full
    log) keeps every nonzero entry (two words) or all PROF entries (compact)."""
    raw = np.asarray(raw, dtype=np.uint32)
    n = raw.shape[1]
    PROF = int(PROF)
    if int(PROFW) == 1:
        w = raw[1:PROF + 1]
        ids = w >> 28
        pcs = (w >> 20) & 0xFF
        idw = (ids << 12) | pcs
        isend = (ids == PHASE) & (pcs == PH_END)
        has_end = isend.any(axis=0)
        n_ev = np.where(has_end, np.argmax(isend, axis=0) + 1, PROF)
        del ids, pcs, isend
        tt = np.empty(w.shape, dtype=np.uint32)
        prev = raw[0].astype(np.int64)                 # the 32-bit clock at the log's reset
        for k in range(w.shape[0]):                    # 20-bit times, in order: unwrap against the entry before
            prev = prev + ((w[k].astype(np.int64) - prev) & 0xFFFFF)
            tt[k] = (prev & 0xFFFFFFFF).astype(np.uint32)
    else:
        idw = raw[0:2 * PROF:2].copy()
        tt = raw[1:2 * PROF:2].copy()
        isend = ((idw >> 12) == PHASE) & ((idw & 0xFFF) == PH_END)
        has_end = isend.any(axis=0)
        n_ev = np.where(has_end, np.argmax(isend, axis=0) + 1, ((idw | tt) != 0).sum(axis=0))
        del isend
    dead = np.arange(idw.shape[0])[:, None] >= n_ev[None, :]
    idw[dead] = 0
    tt[dead] = 0
    del dead
    nmax = int(n_ev.max()) if n else 0
    pb = np.empty((2 * nmax, n), dtype=np.uint32)
    pb[0::2] = idw[:nmax]
    pb[1::2] = tt[:nmax]
    return pb, n_ev.astype(np.int32), has_end


def strip_markers(pb):
    """pb without its phase markers (the single-solve analysis below knows ids 0 - 13): every PE's other entries in
    their order. Returns pb itself when it has none."""
    pb = np.asarray(pb, dtype=np.uint32)
    idw, tt = pb[0::2], pb[1::2]
    mark = (idw >> 12) == PHASE
    if not mark.any():
        return pb
    valid = ((idw | tt) != 0) & ~mark
    out = np.zeros_like(pb)
    step = 20000
    for c0 in range(0, pb.shape[1], step):             # stable: kept entries first, in order
        v = valid[:, c0:c0 + step]
        o = np.argsort(~v, axis=0, kind="stable")
        out[0::2, c0:c0 + step] = np.where(np.take_along_axis(v, o, 0), np.take_along_axis(idw[:, c0:c0 + step], o, 0), 0)
        out[1::2, c0:c0 + step] = np.where(np.take_along_axis(v, o, 0), np.take_along_axis(tt[:, c0:c0 + step], o, 0), 0)
    nmax = int(valid.sum(axis=0).max())
    return out[:2 * nmax]


def read_device_log(runner, x0, y0, w, h, PROF, PROFW, order, data_type):
    """the whole rectangle's prof_buf, normalized (see normalize); column index = device column-major PE index"""
    words = PROF + 1 if int(PROFW) == 1 else 2 * PROF
    raw = np.zeros(words * w * h, dtype=np.uint32)
    runner.memcpy_d2h(raw, runner.get_id("prof_buf"), x0, y0, w, h, words, streaming=False, order=order,
                      data_type=data_type, nonblock=False)
    return normalize(raw.reshape(words, w * h), PROF, PROFW)


def merge_windows(wins, PROF):
    """One log out of the windows of a step that makes more events per PE than the buffer holds (kernel prof_window:
    launch k stored the events k PROF .. (k + 1) PROF - 1 of every PE). wins[k] = (pb, n_ev, complete, ts) of launch
    k: read_device_log's result and that launch's time_buf rows (0, 1 = slot 0). Returns (pb, n_ev, complete) like
    normalize, times on the clock of launch 0 (every window's times are taken from its own launch's slot 0, the
    aligned start). A PE whose log ended in an earlier window stored nothing in the later ones: what its buffer
    holds there is left over, and is dropped. Launches of one step differ by a few tens of cycles, so two events on
    either side of a window's edge can come out a little out of order."""
    n = wins[0][0].shape[1]
    PROF = int(PROF)
    t00 = (lambda ts: ((ts[0] & 0xFFFF) | ((ts[1] & 0xFFFF) << 16)).astype(np.uint32))
    base = t00(np.asarray(wins[0][3], dtype=np.uint32))
    live = np.ones(n, dtype=bool)
    tot = np.zeros(n, dtype=np.int64)
    done = np.zeros(n, dtype=bool)
    out = np.zeros((2 * PROF * len(wins), n), dtype=np.uint32)
    for k, (pb, nk, dk, ts) in enumerate(wins):
        pb = np.asarray(pb, dtype=np.uint32)
        m = pb.shape[0] // 2
        valid = (np.arange(m)[:, None] < np.asarray(nk)[None, :]) & live[None, :]
        tt = pb[1::2] - t00(np.asarray(ts, dtype=np.uint32))[None, :] + base[None, :]       # modulo 2^32
        out[2 * PROF * k:2 * PROF * k + 2 * m:2] = np.where(valid, pb[0::2], 0)
        out[2 * PROF * k + 1:2 * PROF * k + 2 * m:2] = np.where(valid, tt, 0)
        tot += np.where(live, nk, 0)
        done |= live & np.asarray(dk, dtype=bool)
        live = live & ~np.asarray(dk, dtype=bool) & (np.asarray(nk) >= PROF)
    return out[:2 * int(tot.max())], tot.astype(np.int32), done


def save_log(path, pb, ts, S, G, PROF, len_row=None, len_col=None, **meta):
    """prof_events-style file: pb (two-word format), ts = time_buf words 0, 1 (slot 0) and 3, 4 (slot 1), and what
    the analysis needs of the build; meta: anything else (kind, nf, basis, cycles of the launch, ...)"""
    d = dict(pb=pb, ts=ts, S=S, G=G, PROF=PROF)
    if len_row is not None:
        d["len_row"] = len_row
    if len_col is not None:
        d["len_col"] = len_col
    d.update(meta)
    np.savez_compressed(path, **d)
    return path


def compare_logs(za, zb, log=print):
    """two saved logs of the same step (e.g. one read whole and one put together from windows): PEs whose (id, piece)
    sequences are the same, and how far the times differ (each on its PE's own clock, from time_buf slot 0)."""
    out = []
    for z in (za, zb):
        pb, ts = np.asarray(z["pb"], dtype=np.uint32), np.asarray(z["ts"], dtype=np.uint32)
        t00 = (ts[0] & 0xFFFF) | ((ts[1] & 0xFFFF) << 16)
        idw, tt = pb[0::2], pb[1::2]
        valid = (idw | tt) != 0
        out.append((idw, np.where(valid, (tt - t00[None, :]).astype(np.int32), 0).astype(np.int64), valid.sum(axis=0)))
    (ia, ta, na), (ib, tb_, nb) = out
    m = min(ia.shape[0], ib.shape[0])
    same_n = na == nb
    same_seq = same_n & (ia[:m] == ib[:m]).all(axis=0)
    dt = np.abs(ta[:m] - tb_[:m])[:, same_seq]
    # the same events in another order (two builds, or two launches, do not run cycle for cycle alike): what a log
    # put together from windows must still have. An event stored twice or not at all at a window's edge shows here.
    sa, sb = np.sort(ia, axis=0)[::-1][:m], np.sort(ib, axis=0)[::-1][:m]
    same_set = same_n & (sa == sb).all(axis=0)
    log(f"PROFPH_SAME,pes={ia.shape[1]},same_entry_count={int(same_n.sum())},same_events={int(same_set.sum())},"
        f"same_id_piece_sequence="
        f"{int(same_seq.sum())},entries={int(na.min())}..{int(na.max())}/{int(nb.min())}..{int(nb.max())},"
        f"time_difference_max={int(dt.max()) if dt.size else -1},time_difference_mean="
        f"{float(dt.mean()) if dt.size else -1:.2f}")
    return bool(same_set.all())


def phase_summary(z, log=print):
    """what a saved log holds: entries per PE, the marker sequence of every PE (the distinct ones, with counts), when
    each marker falls on the PE's own clock (cycles from its time_buf slot 0), events per id, and whether every PE's
    times are in order."""
    pb, ts = np.asarray(z["pb"], dtype=np.uint32), np.asarray(z["ts"], dtype=np.uint32)
    idw, tt = pb[0::2], pb[1::2]
    t00 = (ts[0] & 0xFFFF) | ((ts[1] & 0xFFFF) << 16)
    t01 = (ts[2] & 0xFFFF) | ((ts[3] & 0xFFFF) << 16)
    valid = (idw | tt) != 0
    n_ev = valid.sum(axis=0)
    ids, pcs = (idw >> 12).astype(np.int64), (idw & 0xFFF).astype(np.int64)
    t = (tt - t00[None, :]).astype(np.int32).astype(np.int64)
    end = ((t01 - t00) & 0xFFFFFFFF).astype(np.int64)
    mark = valid & (ids == PHASE)
    nm = mark.sum(axis=0)
    log(f"PROFPH_LOG,pes={pb.shape[1]},entries_min={int(n_ev.min())},entries_mean={n_ev.mean():.1f},"
        f"entries_max={int(n_ev.max())},end_max={int(end.max())},end_min={int(end.min())},"
        f"markers_per_pe={int(nm.min())}..{int(nm.max())}")
    code = np.zeros(pb.shape[1], dtype=np.int64)            # the marker sequence as one integer per PE (base 16)
    cnt = np.zeros(pb.shape[1], dtype=np.int64)
    for k in range(idw.shape[0]):
        m = mark[k] & (cnt < 14)
        code[m] = code[m] * 16 + pcs[k][m]
        cnt[m] += 1
    u, c = np.unique(code * 16 + cnt, return_counts=True)
    for v, cc in sorted(zip(u.tolist(), c.tolist()), key=lambda x: -x[1])[:8]:
        n_, cd = v % 16, v // 16
        seq = [(cd >> (4 * (n_ - 1 - i))) & 15 for i in range(n_)]
        log(f"PROFPH_SEQ,pes={cc},markers=" + ">".join(PH_NAMES.get(q, str(q)) for q in seq))
    occ = np.cumsum(mark, axis=0) * mark                    # 1-based rank of a marker within its PE
    for r in range(1, int(occ.max()) + 1):
        sel = occ == r
        if not sel.any():
            continue
        tv, kv = t[sel], pcs[sel]
        log(f"PROFPH_MARK,rank={r},kinds={'/'.join(PH_NAMES.get(int(q), str(int(q))) for q in np.unique(kv))},"
            f"pes={len(tv)},t_min={int(tv.min())},t_median={int(np.median(tv))},t_max={int(tv.max())}")
    for e in range(16):
        m = valid & (ids == e)
        if m.any():
            log(f"PROFPH_EV,id={e},name={NAMES[e] if e < NEV else 'phase'},count={int(m.sum())},"
                f"per_pe_max={int(m.sum(axis=0).max())}")
    dt = np.diff(t, axis=0)
    bad = int((dt[valid[1:]] < 0).sum())
    log(f"PROFPH_ORDER,decreasing_steps={bad}")
    return dict(n_ev=n_ev, end=end, order_bad=bad)


class Log:
    FIFO = 32                 # pe_program.csl fifo_mem: the combine ops' FIFO
    LONG_RECV = 512           # receive done: pieces longer than this couple to the whole column
    LONG_SEND = 512           # a send: pieces longer than this couple to the next PE down the chain
    OFF = 1 << 30             # a threshold that switches its rule off

    def __init__(self, ids, pcs, t, n_ev, end, S, G, PROF, len_row=None, len_col=None):
        self.ids, self.pcs, self.t, self.n_ev, self.end0 = ids, pcs, t, n_ev, end
        self.len_row, self.len_col = len_row, len_col
        self.S, self.G, self.PROF = int(S), int(G), int(PROF)
        n = ids.shape[1]
        self.px = np.arange(n) // self.S
        npc = int(pcs.max()) + 1 if pcs.size else 1
        self.E = np.full((len(LOOK), max(1, npc), n), -1, dtype=np.int32)     # time of the post (event, piece) per PE
        for i in range(ids.shape[0]):
            for e, j in LOOK.items():
                cols = np.flatnonzero(ids[i] == e)
                if cols.size:
                    self.E[j, pcs[i, cols], cols] = t[i, cols]
        self.py = np.arange(n) % self.S
        self.tail = {}
        self.set_shift(0.0, 0.0)

    def set_shift(self, a, b=0.0):
        """every PE (x, y) moved by a * (S - 1 - x) + b * y cycles (what the launch-stagger fit leaves after the wait);
        and the latest post of every (column, piece) multicast and (row, piece) reduce on that clock"""
        S = self.S
        self.shift = (a, b)
        self.off = np.round(a * (S - 1 - self.px) + b * self.py).astype(np.int64)
        self.end = self.end0 + self.off
        big = -(1 << 40)
        off = self.off.reshape(S, S)                                         # [x, y]
        # strict lower bounds of every stream's binding post, for calibrate(): the diagonal's multicast issue of a
        # (column, piece); a PE's own reduce post; the latest reduce post of a (row, piece) for the diagonal's stage 2
        ix = np.arange(S)
        bc = self.E[LOOK[BC_ISSUE]].reshape(-1, S, S)[:, ix, ix].astype(np.int64)     # [k, x] at (x, x)
        self.MC = np.where(bc >= 0, bc + off[ix, ix][None], big)
        a2 = self.E[LOOK[S2_ISSUE]].reshape(-1, S, S).astype(np.int64)
        a1 = self.E[LOOK[S1_ISSUE]].reshape(-1, S, S).astype(np.int64)
        own = np.where(a2 >= 0, a2, a1)
        own = np.where(own >= 0, own + off[None], big)                       # [k, x, y]
        self.OWN = own.reshape(own.shape[0], -1)                             # [k, pe]
        self.RD = own.max(axis=1)                                            # [k, y]

    def tm(self, i, pe):
        return int(self.t[i, pe]) + int(self.off[pe])

    def index(self, pe, e, k):
        w = np.flatnonzero((self.ids[:, pe] == e) & (self.pcs[:, pe] == k))
        return int(w[0]) if len(w) else -1

    def upstream(self, x, y, e):
        """the PE columns of row y whose reduce posts the stage-done event e at (x, y) needs (itself included)"""
        S, G = self.S, self.G
        if x == y:
            return np.arange(S) if e == S2_DONE else np.arange(0, y + 1)    # stage 1 of the diagonal: the west half
        if x < y:
            d, dmax, sign = y - x, y, -1
        else:
            d, dmax, sign = x - y, S - 1 - y, 1
        if (d - 1) % G == 0:                                                  # a leader
            hi = min(d + G - 1, dmax) if e == S1_DONE else dmax
        else:
            hi = min(((d - 2) // G + 1) * G, dmax)                            # a member: out to its segment's end
        return y + sign * np.arange(d, hi + 1)

    def binding_post(self, pe, e, k):
        """(pe2, event2, time2) of the latest post among the PEs whose data the stream that task-start event e of
        piece k at pe waits for needs; None if no post is logged"""
        r = self.binding_set(pe, e, k)
        if r is None:
            return None
        pes, tt, ev = r
        ok = tt >= 0
        if not ok.any():
            return None
        tt = np.where(ok, tt + self.off[pes], -(1 << 40))
        j = int(np.argmax(tt))
        return int(pes[j]), int(ev[j]), int(tt[j])

    def binding_set(self, pe, e, k):
        """the PEs the stream of task-start event e of piece k at pe is coupled to, their posts (own clocks) and
        event ids; None past the logged pieces"""
        S = self.S
        x, y = pe // S, pe % S
        if k >= self.E.shape[1]:
            return None
        if e in (COL_DONE, BC_DONE):
            w = int(self.len_col[k, pe]) if (self.len_col is not None and k < self.len_col.shape[0]) else 1 << 20
            if e == COL_DONE and w <= self.LONG_RECV:
                ys = np.arange(min(x, y), max(x, y) + 1)                     # the diagonal .. this PE
            else:
                ys = np.arange(S)
            pes = x * S + ys
            dg = ys == x
            tt = np.where(dg, self.E[LOOK[BC_ISSUE], k, pes], self.E[LOOK[COL_ISSUE], k, pes]).astype(np.int64)
            ev = np.where(dg, BC_ISSUE, COL_ISSUE)
        else:
            w = int(self.len_row[k, pe]) if (self.len_row is not None and k < self.len_row.shape[0]) else 1 << 20
            e_set = S2_DONE if (e == S1_DONE and w > self.FIFO) else e        # the FIFO couples stage 1 to stage 2
            xs = self.upstream(x, y, e_set)
            if x != y and e == S2_DONE and w > self.LONG_SEND:
                xs = np.append(xs, x - 1 if x > y else x + 1)                 # the next PE down the chain
            pes = xs * S + y
            a = self.E[LOOK[S2_ISSUE], k, pes]
            b = self.E[LOOK[S1_ISSUE], k, pes]
            tt = np.where(a >= 0, a, b).astype(np.int64)
            ev = np.where(a >= 0, S2_ISSUE, S1_ISSUE)
        return pes, tt, ev

    def calibrate(self, len_row=None, len_col=None, clean=300, pct=90.0, cap=400000, sw_pct=10.0):
        """tail[prev event id]: cycles from a PE's previous entry (normally the previous task's end stamp) to the start of
        the next task when the CE, not a stream, held that start (a strict lower bound of the stream's latest post +
        its words < the previous entry - clean). Also counts the completions logged before a strict source's post
        (the clock's error) over the whole grid."""
        S = self.S
        samples = {e: [] for e in range(NEV)}
        sw = []
        nviol, maxviol, nstart = 0, 0, 0
        x, y = self.px, self.py
        rng = np.random.default_rng(0)
        for i in range(1, self.ids.shape[0]):
            e = self.ids[i]
            m = np.isin(e, TASK_START) & (self.ids[i - 1] >= 0)
            if not m.any():
                continue
            cols = np.flatnonzero(m)
            k = self.pcs[i, cols].astype(np.int64)
            ok = k < self.E.shape[1]
            cols, k = cols[ok], k[ok]
            mcast = np.isin(e[cols], (COL_DONE, BC_DONE))
            dg = x[cols] == y[cols]
            post = np.where(mcast, self.MC[k, x[cols]], np.where(dg & (e[cols] == S2_DONE), self.RD[k, y[cols]],
                                                                    self.OWN[k, cols]))
            have = post >= 0
            cols, k, mcast, post = cols[have], k[have], mcast[have], post[have]
            t = self.t[i, cols].astype(np.int64) + self.off[cols]
            tp = self.t[i - 1, cols].astype(np.int64) + self.off[cols]
            nstart += len(cols)
            v = post - t
            nviol += int((v > 0).sum())
            if v.size:
                maxviol = max(maxviol, int(v.max()))
            words = np.zeros(len(cols), dtype=np.int64)
            if len_row is not None and len_col is not None:
                kk = np.minimum(k, len_col.shape[0] - 1)
                words = np.where(mcast, len_col[kk, cols], len_row[np.minimum(k, len_row.shape[0] - 1), cols])
            done = post + words < tp - clean
            prev = self.ids[i - 1, cols]
            g_ = (t - tp)[prev == TASK_END]
            if g_.size:
                sw.append(g_ if g_.size <= cap // 4 else rng.choice(g_, cap // 4, replace=False))
            gap = (t - tp)[done]
            pv = prev[done]
            for pe_ in np.unique(pv):
                g = gap[pv == pe_]
                if len(g) > cap // 4:
                    g = rng.choice(g, cap // 4, replace=False)
                samples[int(pe_)].append(g)
        allg = [np.concatenate(v) for v in samples.values() if v]
        glob = float(np.percentile(np.concatenate(allg), pct)) if allg else 150.0
        tail, cnt = {}, {}
        for e_, v in samples.items():
            g = np.concatenate(v) if v else np.zeros(0)
            cnt[e_] = len(g)
            tail[e_] = float(np.percentile(g, pct)) if len(g) >= 50 else glob
        # after a task-end stamp the gap of a queued task is the switch alone: the low end of ALL such gaps (the
        # clean filter above uses strict lower bounds of the stream's end, so its samples include streams that were
        # still held by PEs outside the strict set)
        g13 = np.concatenate(sw) if sw else np.zeros(0)
        if len(g13) >= 50:
            tail[TASK_END] = float(np.percentile(g13, sw_pct))
            cnt[TASK_END] = len(g13)
            self.switch_pcts = np.percentile(g13, [1, 10, 25, 50, 75]).astype(int).tolist()
        else:
            self.switch_pcts = []
        self.tail, self.tail_n, self.tail_glob = tail, cnt, glob
        return dict(n_start=nstart, n_violation=nviol, max_violation=maxviol)


def walk(L, margin=24):
    """the critical path, last step first: list of dicts (cat, cyc, pe, ev, piece, t[, from_pe, from_ev]); and the
    number of cross-PE jumps that go backwards in time"""
    pe = int(np.argmax(L.end))
    T = int(L.end[pe])
    i = int(L.n_ev[pe]) - 1
    while i > 0 and L.tm(i, pe) > T:                       # the task that stamped the end stamps its own end after it
        i -= 1
    steps = [dict(cat="finish", cyc=T - L.tm(i, pe), pe=pe, ev=-1, piece=-1, t=T)]
    neg = 0
    seen = set()
    while True:
        assert (pe, i) not in seen, f"the walk came back to PE {pe} entry {i}: the common clock is too far off"
        seen.add((pe, i))
        e, k, t = int(L.ids[i, pe]), int(L.pcs[i, pe]), L.tm(i, pe)
        if i == 0:
            steps.append(dict(cat="start", cyc=t, pe=pe, ev=e, piece=k, t=t))
            break
        tp = L.tm(i - 1, pe)
        if e in TASK_START:
            post = L.binding_post(pe, e, k)
            tail = L.tail.get(int(L.ids[i - 1, pe]), 150.0)
            if post is None or t - tp <= tail + margin:
                steps.append(dict(cat="task", cyc=t - tp, pe=pe, ev=e, piece=k, t=t))
                i -= 1
                continue
            pe2, e2, t2 = post
            i2 = L.index(pe2, e2, k)
            assert i2 >= 0, (pe2, e2, k)
            neg += int(t < t2)
            steps.append(dict(cat="multicast" if e in (COL_DONE, BC_DONE) else "reduce", cyc=t - t2, pe=pe, ev=e,
                              piece=k, t=t, from_pe=pe2, from_ev=e2))
            pe, i = pe2, i2
            continue
        steps.append(dict(cat=BOOK.get(e, "task"), cyc=t - tp, pe=pe, ev=e, piece=k, t=t))
        i -= 1
    total = sum(s["cyc"] for s in steps)
    assert total == T, (total, T)
    return steps, neg


def totals(steps):
    tot = dict.fromkeys(CATS, 0)
    for s in steps:
        tot[s["cat"]] += s["cyc"]
    return tot


def ev_cost(L):
    """cycles of one ev() call: issue_combine stamps ev 5 and ev 7 back to back"""
    a, b = L.E[LOOK[S1_ISSUE]], L.E[LOOK[S2_ISSUE]]
    m = (a >= 0) & (b >= 0)
    d = (b - a)[m]
    d = d[(d >= 0) & (d < 200)]
    return (float(np.median(d)) if d.size else float("nan")), int(d.size)


def grid_busy(L):
    """per PE: CE cycles in apply / pack / local solve / other task code (in-task intervals of its own log)"""
    ids, t = L.ids, L.t
    out = {c: np.zeros(ids.shape[1], dtype=np.int64) for c in ("apply", "pack", "local", "task")}
    for i in range(1, ids.shape[0]):
        e = ids[i]
        ok = (e >= 0) & ~np.isin(e, TASK_START)
        if not ok.any():
            continue
        dt = np.where(ok, t[i].astype(np.int64) - t[i - 1], 0)
        ap = np.isin(e, (APPLY_END, ROOT_APPLY_END))
        out["apply"] += np.where(ap, dt, 0)
        out["pack"] += np.where(e == PACK_END, dt, 0)
        out["local"] += np.where(e == LOC_END, dt, 0)
        out["task"] += np.where(ap | (e == PACK_END) | (e == LOC_END), 0, dt)
    return out


C_WORD_MC = 1.0           # multicast: one stream, one wavelet per cycle
C_WORD_RED = 3.16         # reduce: a leader / the diagonal carries three streams on one PE (CS-3 opbench 3.16 per row)
C_ROUTER = 2.07           # CS-3 router hop (hopbench)
C_JOIN = 12.1             # a PE that adds into the reduce chain (hopbench); the chain joins once per segment of G


def comm_detail(L, steps, len_row, len_col, log=print):
    """Each communication step on the path against (a) a lower bound of its uncontended time: words at the CS-3
    opbench stream rate (multicast 1 per word; reduce 3.16, three streams on a leader / the diagonal) + the hops from
    the PE of the latest post (router 2.07 per PE, + 12.1 per segment join on a reduce; far contributors that posted
    just before are not counted, so it is a lower bound), and (b) the CE work during the step of the busiest and of the
    median PE of the stream's coupled set (the busiest is high by selection; the median is the null)."""
    S, G = L.S, L.G
    ids, t = L.ids, L.t
    tot = dict(floor=0.0, excess=0.0, lane_busy=0.0, lane_apply=0.0, med_busy=0.0, cyc=0)
    rows = []
    for st in steps:
        if st["cat"] not in COMM:
            continue
        pe, k, e = st["pe"], st["piece"], st["ev"]
        x, y = pe // S, pe % S
        a, b = st["t"] - st["cyc"], st["t"]
        p2 = st["from_pe"]
        route = L.binding_set(pe, e, k)[0]                            # the stream's coupled set
        if e in (COL_DONE, BC_DONE):
            words = int(len_col[k, pe]) if (len_col is not None and k < len_col.shape[0]) else 0
            hops = abs(p2 % S - y)                                    # from the latest post's PE (same column)
            floor = words * C_WORD_MC + hops * C_ROUTER
        else:
            words = int(len_row[k, pe]) if (len_row is not None and k < len_row.shape[0]) else 0
            hops = abs(p2 // S - x)                                   # from the latest post's PE (same row)
            floor = words * C_WORD_RED + hops * C_ROUTER + (hops / max(1, G)) * C_JOIN
        # CE work of each route PE inside [a, b] (in-task intervals of its own log; times on the common clock)
        busy = np.zeros(len(route))
        appl = np.zeros(len(route))
        off = L.off[route]
        for i in range(1, ids.shape[0]):
            ev_ = ids[i, route]
            ok = (ev_ >= 0) & ~np.isin(ev_, TASK_START) & (ids[i - 1, route] >= 0)
            if not ok.any():
                continue
            lo = np.maximum(t[i - 1, route].astype(np.int64) + off, a)
            hi = np.minimum(t[i, route].astype(np.int64) + off, b)
            ov = np.where(ok, np.maximum(0, hi - lo), 0)
            busy += ov
            appl += np.where(np.isin(ev_, (APPLY_END, ROOT_APPLY_END, PACK_END)), ov, 0)
        j = int(np.argmax(busy))
        med = float(np.median(busy))
        rows.append((st["cat"], st["cyc"], words, hops, floor, busy[j], appl[j], int(route[j]), pe, k, med))
        tot["cyc"] += st["cyc"]
        tot["floor"] += min(floor, st["cyc"])
        tot["excess"] += max(0.0, st["cyc"] - floor)
        tot["lane_busy"] += min(busy[j], max(0.0, st["cyc"] - floor))
        tot["lane_apply"] += min(appl[j], max(0.0, st["cyc"] - floor))
        tot["med_busy"] += min(med, max(0.0, st["cyc"] - floor))
    for (c, cyc, w, h, fl, bz, ap, rp, pe, k, med) in rows:
        log(f"PROFCP_COMM,{c},piece={k},at=({pe // S};{pe % S}),cycles={cyc},words={w},hops={h},floor={fl:.0f},"
            f"busiest_route_pe=({rp // S};{rp % S}),its_ce_busy={bz:.0f},its_apply_pack={ap:.0f},median_pe_busy={med:.0f}")
    T = int(L.end.max())
    log(f"PROFCP_COMMSPLIT,comm_cycles={tot['cyc']},transfer_floor={tot['floor']:.0f},"
        f"floor_pct_of_T={100.0 * tot['floor'] / max(1, T):.1f},above_floor={tot['excess']:.0f},"
        f"above_floor_pct_of_T={100.0 * tot['excess'] / max(1, T):.1f},"
        f"of_which_busiest_route_pe_ce_busy={tot['lane_busy']:.0f},of_which_its_apply_pack={tot['lane_apply']:.0f},"
        f"of_which_median_pe_ce_busy={tot['med_busy']:.0f}")
    return tot


def skew_estimate(L, len_row, len_col, short=16, q=0.5, log=print):
    """A two-sided estimate of what the --align wait leaves of the launch stagger, from the logs themselves.
    Column part a (cycles per PE column, + = a PE farther west started later): a member's send done minus the post of
    the member that feeds it (one PE farther out), short pieces, less the words: the same physical latency on both
    halves of a row, read on clocks a apart in opposite directions -> a = (q_west - q_east) / 2.
    Row part b (per PE row): a receive done minus the diagonal's multicast issue, short pieces, less the words, against
    the distance h: the lower envelope's slope is c - b south of the diagonal and c + b north -> b = (n - s) / 2."""
    S, G = L.S, L.G
    east, west, north, south = [], [], [], []
    for i in range(1, L.ids.shape[0]):
        e = L.ids[i]
        cols = np.flatnonzero(e == S2_DONE)
        if cols.size:
            x, y = cols // S, cols % S
            k = L.pcs[i, cols].astype(np.int64)
            ok = (x != y) & (k < len_row.shape[0])
            cols, x, y, k = cols[ok], x[ok], y[ok], k[ok]
            w = len_row[k, cols]
            d = np.abs(x - y)
            dmax = np.where(x < y, y, S - 1 - y)
            member = ((d - 1) % G != 0) & (d % G != 0) & (d < dmax) & (w <= short)
            xn = np.where(x > y, x + 1, x - 1)                            # the member that feeds it
            m = member & (xn >= 0) & (xn < S)
            if m.any():
                pn = xn[m] * S + y[m]
                a2 = L.E[LOOK[S2_ISSUE], k[m], pn].astype(np.int64)
                ok2 = a2 >= 0
                lat = (L.t[i, cols[m]].astype(np.int64) - a2 - w[m])[ok2]
                side = (x[m] > y[m])[ok2]
                east.append(lat[side])
                west.append(lat[~side])
        cols = np.flatnonzero(e == COL_DONE)
        if cols.size:
            x, y = cols // S, cols % S
            k = L.pcs[i, cols].astype(np.int64)
            ok = k < len_col.shape[0]
            cols, x, y, k = cols[ok], x[ok], y[ok], k[ok]
            w = len_col[k, cols]
            m = w <= short
            if m.any():
                bc = L.E[LOOK[BC_ISSUE], k[m], x[m] * S + x[m]].astype(np.int64)
                ok2 = bc >= 0
                lat = (L.t[i, cols[m]].astype(np.int64) - bc - w[m])[ok2]
                h = (y[m] - x[m])[ok2]
                north.append(np.stack([-h[h < 0], lat[h < 0]]))
                south.append(np.stack([h[h > 0], lat[h > 0]]))
    out = {}
    if east and west:
        ea, we = np.concatenate(east), np.concatenate(west)
        if ea.size > 100 and we.size > 100:
            qe, qw = np.percentile(ea, q), np.percentile(we, q)
            out["a"] = (qw - qe) / 2.0
            log(f"PROFCP_SKEW,column,east_n={ea.size},west_n={we.size},east_q{q}={qe:.0f},west_q{q}={qw:.0f},"
                f"a_per_column={out['a']:.3f}")

    def envelope(parts):
        hv = np.concatenate(parts, axis=1)
        hs, ls = hv[0], hv[1]
        bins = np.arange(0, S + 50, 50)
        xs_, ys_ = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mm = (hs >= lo) & (hs < hi)
            if mm.sum() >= 50:
                xs_.append(hs[mm].mean())
                ys_.append(np.percentile(ls[mm], 1.0))
        if len(xs_) < 3:
            return None, len(hs)
        return float(np.polyfit(xs_, ys_, 1)[0]), len(hs)

    if north and south:
        sn, nn = envelope(north)
        ss, ns = envelope(south)
        if sn is not None and ss is not None:
            out["b"] = (sn - ss) / 2.0
            log(f"PROFCP_SKEW,row,north_n={nn},south_n={ns},north_slope={sn:.3f},south_slope={ss:.3f},"
                f"b_per_row={out['b']:.3f}")
    return out


def summary_line(tag, steps, T, neg, extra=""):
    tot = totals(steps)
    comm = sum(tot[c] for c in COMM)
    comp = sum(tot[c] for c in COMPUTE)
    pct = lambda v: 100.0 * v / max(1, T)                                                            # noqa: E731
    return (f"{tag},T={T},steps={len(steps)},negative_cross_pe={neg}," + ",".join(f"{c}={tot[c]}" for c in CATS)
            + f",communication={comm},compute={comp},communication_pct={pct(comm):.1f},compute_pct={pct(comp):.1f},"
            f"task_pct={pct(tot['task']):.1f},start_pct={pct(tot['start']):.1f},finish_pct={pct(tot['finish']):.1f}"
            + extra)


def analyze(pb, ts, S, G, PROF, len_row=None, len_col=None, log=print, margin=24,
            shifts=((-0.4, 0.0), (0.4, 0.0), (0.0, -0.3), (0.0, 0.3)), margins=(8, 100, 300), pcts=(1.0, 50.0),
            print_steps=True):
    ids, pcs, t, n_ev, end = load(pb, ts)
    full = int((n_ev >= PROF).sum())
    log(f"PROFCP_LOG,pes={ids.shape[1]},events_max={int(n_ev.max())},events_mean={n_ev.mean():.1f},PROF={PROF},"
        f"full_logs={full},empty_logs={int((n_ev == 0).sum())}")
    assert full == 0, f"{full} PE logs are full: events past PROF={PROF} were dropped"
    L = Log(ids, pcs, t, n_ev, end, S, G, PROF, len_row, len_col)
    T = int(L.end.max())
    pe_end = int(np.argmax(L.end))
    cal = L.calibrate(len_row, len_col)
    log(f"PROFCP_CLOCKCHECK,task_starts={cal['n_start']},logged_before_latest_post={cal['n_violation']},"
        f"pct={100.0 * cal['n_violation'] / max(1, cal['n_start']):.3f},max_cycles={cal['max_violation']}")
    log("PROFCP_TAIL,glob=%.0f," % L.tail_glob + ",".join(f"{NAMES[e]}={L.tail[e]:.0f}:{L.tail_n[e]}"
                                                         for e in range(NEV) if L.tail_n[e])
        + ",switch_pcts_1_10_25_50_75=" + "/".join(str(v) for v in L.switch_pcts))
    steps, neg = walk(L, margin)
    tot = totals(steps)
    evc, nevc = ev_cost(L)
    n_in = sum(1 for s in steps if s["cat"] in COMPUTE + ("task",))
    n_x = sum(1 for s in steps if "from_pe" in s and s["from_pe"] != s["pe"])
    pct = lambda v: 100.0 * v / max(1, T)                                                            # noqa: E731
    log(summary_line("PROFCP_SUM", steps, T, neg,
                     f",end_pe=({pe_end // S};{pe_end % S}),cross_pe_jumps={n_x},ev_cost={evc:.1f},ev_cost_n={nevc},"
                     f"path_stamps={n_in},path_stamp_cycles={n_in * evc:.0f},margin={margin}"))
    comm = sum(tot[c] for c in COMM)
    comp = sum(tot[c] for c in COMPUTE)
    # without the event log: each CE step on the path (apply / pack / local / task) holds about one ev() call
    corr = dict(tot)
    for st_ in steps:
        if st_["cat"] in COMPUTE + ("task",):
            corr[st_["cat"]] -= min(st_["cyc"], evc) if evc == evc else 0
    Tc = sum(corr.values())
    log("PROFCP_SUMC,T_without_log=%.0f," % Tc + ",".join(f"{c}={corr[c]:.0f}" for c in CATS)
        + f",communication_pct={100.0 * sum(corr[c] for c in COMM) / max(1, Tc):.1f},"
          f"compute_pct={100.0 * sum(corr[c] for c in COMPUTE) / max(1, Tc):.1f},"
          f"task_pct={100.0 * corr['task'] / max(1, Tc):.1f}")
    for c in CATS:
        log(f"  {c:10s} {tot[c]:9,d} cycles  {pct(tot[c]):5.1f} %   without the log ~{corr[c]:9,.0f}  "
            f"{100.0 * corr[c] / max(1, Tc):5.1f} %")
    log(f"  communication (multicast + reduce streams, incl. waits for a late post) {comm:,d} = {pct(comm):.1f} %; "
        f"compute (apply + pack + local solve) {comp:,d} = {pct(comp):.1f} %; the event log's own cost on the path "
        f"~{n_in * evc:,.0f} cycles ({n_in} stamps x {evc:.1f})")
    # stream segments: words of the piece, cycles per word, and how often the binding post was another PE's
    for c in COMM:
        seg = [s for s in steps if s["cat"] == c]
        if not seg:
            continue
        cyc = np.array([s["cyc"] for s in seg], dtype=np.float64)
        other = sum(1 for s in seg if s["from_pe"] != s["pe"])
        wtxt = ""
        if len_row is not None and len_col is not None:
            w = []
            for s in seg:
                tab = len_col if s["ev"] == COL_DONE else len_row
                w.append(int(tab[s["piece"], s["pe"]]) if s["piece"] < tab.shape[0] else 0)
            w = np.array(w, dtype=np.float64)
            wtxt = f",words={int(w.sum())},cycles_per_word={cyc.sum() / max(1.0, w.sum()):.2f}"
        log(f"PROFCP_STREAM,{c},segments={len(seg)},cycles={int(cyc.sum())}{wtxt},median_segment={np.median(cyc):.0f},"
            f"max_segment={int(cyc.max())},bound_by_other_pe={other}")
    # sensitivity: the common clock (column part of the launch constant) and the CE-busy threshold
    tail0 = dict(L.tail)
    for (sa, sb) in shifts:
        L.set_shift(sa, sb)
        c_ = L.calibrate(len_row, len_col)                     # the tails again on this clock
        try:
            st, ng = walk(L, margin)
            log(summary_line(f"PROFCP_CLOCK,per_column={sa},per_row={sb}", st, int(L.end.max()), ng,
                             f",logged_before_latest_post={c_['n_violation']},max_cycles={c_['max_violation']}"))
        except AssertionError as e_:
            log(f"PROFCP_CLOCK,per_column={sa},per_row={sb},failed={e_}")
    L.set_shift(0.0, 0.0)
    L.tail = dict(tail0)
    if len_row is not None and len_col is not None:
        sk = skew_estimate(L, len_row, len_col, log=log)
        if "a" in sk and "b" in sk:
            L.set_shift(sk["a"], sk["b"])
            c_ = L.calibrate(len_row, len_col)
            try:
                st, ng = walk(L, margin)
                log(summary_line(f"PROFCP_CLOCK,estimated,per_column={sk['a']:.3f},per_row={sk['b']:.3f}", st,
                                 int(L.end.max()), ng,
                                 f",logged_before_latest_post={c_['n_violation']},max_cycles={c_['max_violation']}"))
            except AssertionError as e_:
                log(f"PROFCP_CLOCK,estimated,failed={e_}")
            L.set_shift(0.0, 0.0)
            L.tail = dict(tail0)
    # the widened coupling rules, one at a time and all together switched off (strict sets only)
    for nm, attrs in (("no_fifo", ("FIFO",)), ("no_long_receive", ("LONG_RECV",)), ("no_long_send", ("LONG_SEND",)),
                      ("strict_only", ("FIFO", "LONG_RECV", "LONG_SEND"))):
        keep = {a_: getattr(L, a_) for a_ in attrs}
        for a_ in attrs:
            setattr(L, a_, L.OFF)
        st, ng = walk(L, margin)
        log(summary_line(f"PROFCP_RULES,{nm}", st, T, ng))
        for a_, v_ in keep.items():
            setattr(L, a_, v_)
    for mg in margins:
        st, ng = walk(L, mg)
        log(summary_line(f"PROFCP_MARGIN,margin={mg}", st, T, ng))
    for pc in pcts:
        L.calibrate(len_row, len_col, sw_pct=pc)
        st, ng = walk(L, margin)
        log(summary_line(f"PROFCP_SWITCHPCT,pct={pc},switch={L.tail.get(TASK_END, 0):.0f}", st, T, ng))
    L.tail = dict(tail0)
    # the whole grid: how busy the CEs are (not only on the path)
    gb = grid_busy(L)
    busy = sum(gb[c] for c in gb)
    log(f"PROFCP_GRID,ce_busy_mean_pct={pct(busy.mean()):.1f},ce_busy_max_pct={pct(busy.max()):.1f},"
        + ",".join(f"{c}_mean={gb[c].mean():.0f},{c}_max={int(gb[c].max())}" for c in gb)
        + f",busiest_pe=({int(np.argmax(busy)) // S};{int(np.argmax(busy)) % S}),end_mean={L.end.mean():.0f},"
          f"end_min={int(L.end.min())}")
    comm_detail(L, steps, len_row, len_col, log=log)
    cls = set(s["pe"] % S for s in steps if s["cat"] == "reduce") | set(s["pe"] // S for s in steps
                                                                         if s["cat"] == "multicast")
    log(f"PROFCP_PATH,classes_visited={len(cls)},"
        f"pieces_visited={len(set(s['piece'] for s in steps if s['piece'] >= 0))}")
    if print_steps:
        for j, s in enumerate(reversed(steps)):
            pe = s["pe"]
            extra = ""
            if "from_pe" in s:
                extra = f",from=({s['from_pe'] // S};{s['from_pe'] % S}):{NAMES[s['from_ev']]}"
            log(f"PROFCP_STEP,{j},{s['cat']},{s['cyc']},({pe // S};{pe % S}),"
                f"{NAMES[s['ev']] if s['ev'] >= 0 else 'end'},{s['piece']},{s['t']}{extra}")
    return dict(T=T, totals=tot, steps=steps, ev_cost=evc)


def main():
    if sys.argv[1] == "--same":
        compare_logs(np.load(sys.argv[2]), np.load(sys.argv[3]))
        return
    if sys.argv[1] == "--phases":                      # what saved logs hold (any kind: solve, mirror, pca, lz)
        for fn in sys.argv[2:]:
            print(f"== {fn}")
            phase_summary(np.load(fn))
        return
    z = np.load(sys.argv[1])
    analyze(strip_markers(z["pb"]), z["ts"], int(z["S"]), int(z["G"]), int(z["PROF"]),
            z["len_row"] if "len_row" in z else None, z["len_col"] if "len_col" in z else None)


if __name__ == "__main__":
    main()
