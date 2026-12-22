#!/usr/bin/env python3
"""intervals.py — where a PE's cycles go, from intervals INSIDE one PE's log (exact: no cross-PE clock).

    python3 intervals.py <prof_events.npz> <twin_tables.npz> [--out steps.npz]

Every entry of a PE's log is written by its main thread, so consecutive entries bound a piece of main-thread work:
    ... -> apply_end (2) / root_apply_end (12)   the @map of one column chunk (+ the outputs homed here)
    pack_start (3) -> pack_end (4)               the scatter of one row chunk's slots (+ zeroing, + b~)
    s2_done (8) -> loc_end (9)                   the diagonal's local solve
    s1_issue (5) -> s2_issue (7) back to back    one ev() call (issue_combine): the cost of the log itself
    anything else inside a task                  task code (scheduler, issuing an op, stamps)
    task_end (13) -> a task start (1, 6, 8, 11)  CE idle, or the task switch when the task was already queued
The asynchronous stream ops (column receive, the reduce ops, the multicast) run as microthreads on the same compute
engine. This tool measures what they do to the main thread:
  (1) the uncontended cost of each kind of main-thread work: steps during which no stream op of the PE is in flight;
  (2) the arbitration rule: in col_done(k) the receive of piece k+1 is issued BEFORE the apply of k. When the task
      that follows this task's end is col_done(k+1) and starts within a task switch, the whole piece k+1 was
      received while the apply ran: the apply's time above (1) per word of piece k+1 is what a concurrent stream
      word costs the main thread (0 = they do not share; ~1 = the stream runs first and the main thread waits).
Prints the fits and saves the steps for later use.
"""
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import evlog as E                                                   # noqa: E402

T0 = time.perf_counter()


def log(m):
    print(f"[{time.perf_counter() - T0:6.1f}s] {m}", flush=True)


def lsq(X, y, names, label, w=None):
    """Least squares with a robust second pass (drop |resid| > 4 MAD); prints coefficients and residual quantiles."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    keep = np.ones(len(y), dtype=bool)
    for _ in range(2):
        c, *_r = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        r = y - X @ c
        mad = np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-9
        keep = np.abs(r - np.median(r[keep])) <= 6 * 1.4826 * mad
    q = np.percentile(r, [1, 25, 50, 75, 99])
    print(f"  {label}: n={len(y):,} kept {keep.mean() * 100:.1f} %  " + "  ".join(f"{n_}={v:.3f}" for n_, v in zip(names, c))
          + f"   resid p1/25/50/75/99 = {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}/{q[3]:.0f}/{q[4]:.0f}  sd(kept)={r[keep].std():.1f}")
    return c, r


def main():
    out = None
    if "--out" in sys.argv:
        i = sys.argv.index("--out")
        out = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    L = E.EvLog(sys.argv[1])
    tabs, par = E.load_tables(sys.argv[2])
    S, G, n = L.S, L.G, L.n
    cp = par["cparams"]
    R = E.roles(S, G, combine=int(cp.get("COMBINE", 1)) != 0, autozero=int(cp.get("AUTOZERO", 1)) != 0)
    colbuf = int(cp.get("COLBUF", 2))
    log(f"log: S={S} G={G} PROF={L.PROF} entries/PE mean {L.n_ev.mean():.1f} max {L.n_ev.max()} "
        f"full logs {L.full:,}; events {int(L.n_ev.sum()):,}; end max {int(L.end.max()):,} mean {L.end.mean():.0f}")
    ids, pcs, t = L.ids, L.pcs, L.t
    NE = ids.shape[0]
    pe = np.arange(n)
    nz, red, yc, loc = tabs["nz_cnt"], tabs["red_cnt"], tabs["y_cnt"], tabs["loc_cnt"]
    xc = tabs.get("x_cnt", np.zeros_like(red))
    len_row, len_col = tabs["len_row"], tabs["len_col"]
    MC = len_row.shape[1]

    # ---- state of the PE's stream ops while walking the entries in order ----
    col_act = np.zeros(n, dtype=bool)      # a column receive is issued and its completion task has not started
    col_pc = np.zeros(n, dtype=np.int16)
    s1_act = np.zeros(n, dtype=bool)
    s2_act = np.zeros(n, dtype=bool)
    s_pc = np.zeros(n, dtype=np.int16)
    bc_act = np.zeros(n, dtype=bool)
    steps = {k: [] for k in ("apply", "pack", "local", "ev", "task", "gap")}
    cat_time = np.zeros((14, 14), dtype=np.int64)       # [prev id, id]: total cycles
    cat_cnt = np.zeros((14, 14), dtype=np.int64)
    first_t = t[0].astype(np.int64)                     # start -> first entry
    for i in range(NE):
        cur = ids[i]
        v = cur >= 0
        if not v.any():
            break
        if i > 0:
            prev = ids[i - 1]
            dur = (t[i] - t[i - 1]).astype(np.int64)
            np.add.at(cat_time, (prev[v], cur[v]), dur[v])
            np.add.at(cat_cnt, (prev[v], cur[v]), 1)
            nact = col_act.astype(np.int8) + s1_act + s2_act + bc_act
            flags = col_act.astype(np.uint8) | (s1_act.astype(np.uint8) << 1) | (s2_act.astype(np.uint8) << 2) \
                | (bc_act.astype(np.uint8) << 3)
            # apply: ... -> apply_end / root_apply_end
            m = v & ((cur == E.APPLY_END) | (cur == E.ROOT_APPLY_END))
            if m.any():
                w = np.flatnonzero(m)
                q = pcs[i, w].astype(np.int64)
                steps["apply"].append(np.c_[w, np.full(len(w), i), q, dur[w], prev[w], flags[w], nz[w, q], yc[w, q],
                                            np.where(col_act[w], len_col[w, np.minimum(col_pc[w], MC - 1)], 0),
                                            np.where(s1_act[w] | s2_act[w], len_row[w, np.minimum(s_pc[w], MC - 1)], 0)])
            m = v & (cur == E.PACK_END)
            if m.any():
                w = np.flatnonzero(m)
                q = pcs[i, w].astype(np.int64)
                steps["pack"].append(np.c_[w, np.full(len(w), i), q, dur[w], prev[w], flags[w], red[w, q], xc[w, q],
                                           len_row[w, q],
                                           np.where(col_act[w], len_col[w, np.minimum(col_pc[w], MC - 1)], 0)])
            m = v & (cur == E.LOC_END)
            if m.any():
                w = np.flatnonzero(m)
                q = pcs[i, w].astype(np.int64)
                steps["local"].append(np.c_[w, np.full(len(w), i), q, dur[w], prev[w], flags[w], loc[w, q]])
            m = v & (cur == E.S2_ISSUE) & (prev == E.S1_ISSUE)
            if m.any():
                w = np.flatnonzero(m)
                steps["ev"].append(np.c_[w, np.full(len(w), i), pcs[i, w], dur[w], prev[w], flags[w]])
            # task code: every other step inside a task
            is_ts = (cur == E.COL_DONE) | (cur == E.S1_DONE) | (cur == E.S2_DONE) | (cur == E.BC_DONE)
            m = v & ~is_ts & ~((cur == E.APPLY_END) | (cur == E.ROOT_APPLY_END) | (cur == E.PACK_END) | (cur == E.LOC_END))
            if m.any():
                w = np.flatnonzero(m)
                steps["task"].append(np.c_[w, np.full(len(w), i), pcs[i, w], dur[w], prev[w], flags[w], cur[w]])
            m = v & is_ts
            if m.any():
                w = np.flatnonzero(m)
                steps["gap"].append(np.c_[w, np.full(len(w), i), pcs[i, w], dur[w], prev[w], flags[w], cur[w]])
        # ---- update the op state with entry i ----
        m = cur == E.COL_ISSUE
        col_act[m] = True
        col_pc[m] = pcs[i, m]
        col_act[cur == E.COL_DONE] = False
        m = cur == E.S1_ISSUE
        s1_act[m] = True
        s_pc[m] = pcs[i, m]
        s1_act[cur == E.S1_DONE] = False
        m = cur == E.S2_ISSUE
        s2_act[m] = True
        s_pc[m] = pcs[i, m]
        s2_act[cur == E.S2_DONE] = False
        bc_act[cur == E.BC_ISSUE] = True
        bc_act[cur == E.BC_DONE] = False
    st = {k: (np.concatenate(v_) if v_ else np.zeros((0, 6), dtype=np.int64)) for k, v_ in steps.items()}
    del steps
    log("steps: " + ", ".join(f"{k} {len(v_):,}" for k, v_ in st.items()))

    # ---- the grid's main-thread time by kind of step ----
    last_i = np.maximum(L.n_ev - 1, 0)
    last_t = t[last_i, pe].astype(np.int64)
    tot_pe = L.end.astype(np.int64)
    grid = float(tot_pe.sum())
    print(f"\nGRID: {n:,} PEs, sum of the PEs' own totals {grid:,.0f} cycles (mean {grid / n:,.0f}, max {int(tot_pe.max()):,})")
    print(f"  start -> first entry: {first_t[L.n_ev > 0].sum() / grid * 100:5.2f} %   last entry -> end stamp: "
          f"{(tot_pe - last_t)[L.n_ev > 0].sum() / grid * 100:5.2f} %")
    print("  share of the grid's PE-cycles by step (prev -> event), mean cycles per step, count:")
    order = np.dstack(np.unravel_index(np.argsort(-cat_time, axis=None), cat_time.shape))[0]
    for a, b in order[:40]:
        if cat_cnt[a, b] == 0:
            continue
        print(f"    {E.NAMES[a]:>14s} -> {E.NAMES[b]:<14s} {cat_time[a, b] / grid * 100:6.2f} %  mean {cat_time[a, b] / cat_cnt[a, b]:9.1f}  n {cat_cnt[a, b]:,}")
    is_ts_col = np.isin(np.arange(14), E.TASK_START)
    in_task = cat_time[:, ~is_ts_col].sum()
    print(f"  main thread inside tasks: {in_task / grid * 100:.2f} % of PE-cycles; between tasks (idle or switch): "
          f"{cat_time[:, is_ts_col].sum() / grid * 100:.2f} %")

    # ---- (0) the cost of one ev() ----
    e = st["ev"]
    if len(e):
        d = e[:, 3]
        print(f"\nEV: s1_issue -> s2_issue back to back (one ev() call + the first @fadds issue): n={len(d):,} "
              f"p1/10/50/90/99 = {np.percentile(d, [1, 10, 50, 90, 99]).round(0)}  by ops in flight: "
              + ", ".join(f"{k}:{np.median(d[e[:, 5] == k]):.0f}(n={int((e[:, 5] == k).sum()):,})" for k in np.unique(e[:, 5])[:6]))

    # ---- (1) uncontended costs ----
    a = st["apply"]
    # columns: pe, i, q, dur, prev, flags, nz, y, len of the receive in flight, len of the row op in flight
    quiet = a[:, 5] == 0
    print(f"\nAPPLY: {len(a):,} steps; with no stream op in flight {int(quiet.sum()):,}; prev event: "
          + ", ".join(f"{E.NAMES[k]} {int((a[:, 4] == k).sum()):,}" for k in np.unique(a[:, 4])))
    for nm, sel in (("no op in flight, after col_done", quiet & (a[:, 4] == E.COL_DONE)),
                    ("no op in flight, after col_issue", quiet & (a[:, 4] == E.COL_ISSUE)),
                    ("root (after bc_issue / loc_end)", (a[:, 4] == E.BC_ISSUE) | (a[:, 4] == E.LOC_END))):
        if sel.sum() > 100:
            b = a[sel]
            lsq(np.c_[b[:, 6], b[:, 7], np.ones(len(b)), b[:, 6] > 0], b[:, 3], ["per_nz", "per_y", "fixed", "has_nz"], nm)
    c_q = None
    b = a[quiet & (a[:, 4] == E.COL_DONE)]
    if len(b) > 100:
        c_q, _ = lsq(np.c_[b[:, 6], b[:, 7], np.ones(len(b)), b[:, 6] > 0], b[:, 3], ["per_nz", "per_y", "fixed", "has_nz"],
                     "reference (quiet)")
    p = st["pack"]
    # columns: pe, i, q, dur, prev, flags, red, x, len_row, len of the receive in flight
    pz = R["pack_zero"][p[:, 0]]
    quiet = p[:, 5] == 0
    print(f"\nPACK: {len(p):,} steps; no op in flight {int(quiet.sum()):,}; zeroing roles {int(pz.sum()):,}")
    for nm, sel in (("no op in flight, no zeroing", quiet & ~pz), ("no op in flight, zeroing", quiet & pz)):
        if sel.sum() > 100:
            b = p[sel]
            lsq(np.c_[b[:, 6], b[:, 7], b[:, 8], np.ones(len(b)), b[:, 6] > 0], b[:, 3],
                ["per_slot", "per_x", "per_len", "fixed", "has_slots"], nm)
    lo = st["local"]
    if len(lo):
        print(f"\nLOCAL: {len(lo):,} steps")
        lsq(np.c_[lo[:, 6], np.ones(len(lo)), lo[:, 6] > 0], lo[:, 3], ["per_pair", "fixed", "has_pairs"], "s2_done -> loc_end")

    # ---- (2) arbitration: the apply of piece k while piece k+1 is received ----
    # apply steps whose previous entry is col_issue (the receive of k + 1 was issued just before the apply) and with
    # no row op in flight at the start; then look at what follows this task's end
    sel = (a[:, 4] == E.COL_ISSUE) & ((a[:, 5] & 0b1110) == 0)
    b = a[sel]
    w, i0 = b[:, 0], b[:, 1]
    # walk forward from the apply's entry to the task end, then to the next entry (the next task's start)
    j = i0.copy()
    issued_row = np.zeros(len(b), dtype=bool)
    done_mask = np.zeros(len(b), dtype=bool)
    tend = np.zeros(len(b), dtype=np.int64)
    for _ in range(12):
        j1 = np.minimum(j + 1, NE - 1)
        nxt = ids[j1, w]
        act = ~done_mask
        issued_row |= act & ((nxt == E.S1_ISSUE) | (nxt == E.S2_ISSUE))
        hit = act & (nxt == E.TASK_END)
        tend[hit] = t[j1[hit], w[hit]]
        done_mask |= hit | (nxt < 0)
        j = np.where(act, j1, j)
    j2 = np.minimum(j + 1, NE - 1)
    nxt_id = ids[j2, w]
    nxt_pc = pcs[j2, w]
    gap = t[j2, w].astype(np.int64) - tend
    k = b[:, 2]
    is_next = (nxt_id == E.COL_DONE) & (nxt_pc == k + 1) & (tend > 0)
    queued = is_next & (gap <= 60)
    print(f"\nARBITRATION: applies with the next receive just issued and no row op in flight: {len(b):,}; the next task "
          f"is col_done(k+1): {int(is_next.sum()):,}; of those already queued at the task's end (gap <= 60): "
          f"{int(queued.sum()):,}; gap percentiles of the others p10/50/90 = "
          f"{np.percentile(gap[is_next & ~queued], [10, 50, 90]).round(0) if (is_next & ~queued).any() else 'n/a'}")
    if c_q is not None and queued.sum() > 100:
        bq = b[queued & ~issued_row]
        base = c_q[0] * bq[:, 6] + c_q[1] * bq[:, 7] + c_q[2] + c_q[3] * (bq[:, 6] > 0)
        ex = bq[:, 3] - base
        ln = bq[:, 8]
        print(f"  queued, no row op issued in the task: n={len(bq):,}; apply time above the quiet fit vs the words of piece k+1:")
        for lo_, hi_ in ((1, 32), (32, 128), (128, 256), (256, 512), (512, 768), (768, 1025)):
            m = (ln >= lo_) & (ln < hi_)
            if m.sum() > 20:
                print(f"    len {lo_:4d}-{hi_ - 1:4d}: n={int(m.sum()):7,}  excess p10/50/90 = {np.percentile(ex[m], [10, 50, 90]).round(0)}"
                      f"  excess/len median {np.median(ex[m] / ln[m]):.3f}  apply nz median {np.median(bq[m, 6]):.0f}")
        lsq(np.c_[bq[:, 6], bq[:, 7], np.ones(len(bq)), bq[:, 6] > 0, ln], bq[:, 3],
            ["per_nz", "per_y", "fixed", "has_nz", "per_stream_word"], "apply with piece k+1 received meanwhile")
        # the same applies when the receive was NOT finished at the task's end: only part of k+1 arrived meanwhile
        bn = b[is_next & ~queued & ~issued_row]
        if len(bn) > 100:
            base = c_q[0] * bn[:, 6] + c_q[1] * bn[:, 7] + c_q[2] + c_q[3] * (bn[:, 6] > 0)
            exn = bn[:, 3] - base
            print(f"  not queued (the receive ended after the task): n={len(bn):,}; excess p10/50/90 = "
                  f"{np.percentile(exn, [10, 50, 90]).round(0)}; excess/len median {np.median(exn / np.maximum(bn[:, 8], 1)):.3f}")
    # task switch: task_end -> task start
    g = st["gap"]
    gd = g[:, 3]
    pt = g[:, 4] == E.TASK_END
    print(f"\nGAPS task_end -> task start: n={int(pt.sum()):,}; p1/5/10/25/50/75 = {np.percentile(gd[pt], [1, 5, 10, 25, 50, 75]).round(0)}; "
          f"share within 60 cycles {np.mean(gd[pt] <= 60) * 100:.1f} %; mode of those: "
          f"{np.bincount(gd[pt][gd[pt] <= 60].astype(np.int64)).argmax() if (gd[pt] <= 60).any() else -1}")
    # task code steps by (prev -> cur)
    tk = st["task"]
    print("\nTASK CODE steps (prev -> event): quiet median / all median / p90, n")
    key = tk[:, 4] * 14 + tk[:, 6]
    for kk in np.unique(key):
        m = key == kk
        q = m & (tk[:, 5] == 0)
        if m.sum() < 1000:
            continue
        print(f"    {E.NAMES[kk // 14]:>14s} -> {E.NAMES[kk % 14]:<14s} quiet {np.median(tk[q, 3]) if q.any() else float('nan'):7.0f} (n={int(q.sum()):,})"
              f"  all {np.median(tk[m, 3]):7.0f}  p90 {np.percentile(tk[m, 3], 90):7.0f}  n={int(m.sum()):,}")
    if out:
        np.savez(out, **{k: v_.astype(np.int32) for k, v_ in st.items()})
        log(f"saved {out}")


if __name__ == "__main__":
    main()
