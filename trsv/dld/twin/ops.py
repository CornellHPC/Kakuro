#!/usr/bin/env python3
"""ops.py — every stream op of a logged solve: (kind, PE, piece) -> issue time, completion-task start, whether that
task started on an idle CE, the words; plus the main-thread task intervals of every PE.

    python3 ops.py <prof_events.npz> <twin_tables.npz> --out ops.npz

kinds: 0 column receive (col_issue -> col_done), 1 stage 1 (s1_issue -> s1_done), 2 stage 2 (s2_issue -> s2_done),
       3 multicast (bc_issue -> bc_done).
An op's completion is seen only when its task starts: `t_done`. `t_free` is the previous entry of the PE (the end of
the task before, or the PE's start): when t_done - t_free is a task switch (<= QUEUED cycles) the op had completed
earlier, while the CE was in another task (`queued`); otherwise the CE was idle and t_done = completion + wake-up.
Saved arrays (one row per op): kind, pe, piece, len, t_issue, t_done, t_free, queued; and per PE the entry arrays.
All times are cycles on the PE's own clock, counted from its start stamp.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evlog as E                                                   # noqa: E402

QUEUED = 60
ISSUE = {E.COL_ISSUE: 0, E.S1_ISSUE: 1, E.S2_ISSUE: 2, E.BC_ISSUE: 3}
DONE = {E.COL_DONE: 0, E.S1_DONE: 1, E.S2_DONE: 2, E.BC_DONE: 3}


def build(L, tabs):
    """Returns a dict of op arrays. Per (kind, PE) the ops are issued and completed in piece order."""
    ids, pcs, t = L.ids, L.pcs, L.t
    NE, n = ids.shape
    MC = tabs["len_row"].shape[1]
    t_issue = np.full((4, MC + 2, n), -1, dtype=np.int32)
    t_done = np.full((4, MC + 2, n), -1, dtype=np.int32)
    t_free = np.full((4, MC + 2, n), -1, dtype=np.int32)
    # the multicast's bc_done is logged with bc_done_n (its count), s1_done with s1_fin: both = the piece index
    for i in range(NE):
        cur = ids[i]
        if not (cur >= 0).any():
            break
        for e, k in ISSUE.items():
            w = np.flatnonzero(cur == e)
            if w.size:
                t_issue[k, pcs[i, w], w] = t[i, w]
        for e, k in DONE.items():
            w = np.flatnonzero(cur == e)
            if w.size:
                t_done[k, pcs[i, w], w] = t[i, w]
                t_free[k, pcs[i, w], w] = t[i - 1, w] if i > 0 else 0
    k_, p_, w_ = np.nonzero(t_issue >= 0)
    ti = t_issue[k_, p_, w_]
    td = t_done[k_, p_, w_]
    tf = t_free[k_, p_, w_]
    assert (td >= 0).all(), f"{int((td < 0).sum())} ops issued and not completed in the log"
    ln = np.where(k_ == 0, tabs["len_col"][w_, np.minimum(p_, MC - 1)], tabs["len_row"][w_, np.minimum(p_, MC - 1)])
    return dict(kind=k_.astype(np.int8), piece=p_.astype(np.int16), pe=w_.astype(np.int32), len=ln.astype(np.int32),
                t_issue=ti, t_done=td, t_free=tf, queued=(td - tf) <= QUEUED)


def main():
    out = None
    if "--out" in sys.argv:
        i = sys.argv.index("--out")
        out = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    t0 = time.perf_counter()
    L = E.EvLog(sys.argv[1])
    tabs, par = E.load_tables(sys.argv[2])
    S, G = L.S, L.G
    R = E.roles(S, G)
    O = build(L, tabs)
    print(f"ops: {len(O['kind']):,} ({time.perf_counter() - t0:.1f} s); by kind: "
          + ", ".join(f"{nm} {int((O['kind'] == k).sum()):,}" for k, nm in enumerate(("receive", "stage1", "stage2", "multicast"))))
    pe, kind, ln = O["pe"], O["kind"], O["len"]
    dur = (O["t_done"] - O["t_issue"]).astype(np.int64)
    idle = ~O["queued"]
    role = np.where(R["root"][pe], 0, np.where(R["leader"][pe], 1, 2))
    sub = np.where(R["chain_start"][pe], 1, 0)
    print("op duration (issue -> completion task on an idle CE) against the words, by kind and role:")
    print("  [role: 0 diagonal, 1 leader, 2 member; cs = starts a chain (no fabric input)]")
    for k, nm in enumerate(("receive", "stage1", "stage2", "multicast")):
        for r_ in (0, 1, 2):
            for cs in (0, 1):
                m = (kind == k) & (role == r_) & (sub == cs)
                if m.sum() < 300:
                    continue
                mi = m & idle & (ln > 0)
                line = f"  {nm:9s} role {r_} cs {cs}: n={int(m.sum()):9,} idle-start {idle[m].mean() * 100:5.1f} %"
                if mi.sum() > 300:
                    x, y = ln[mi].astype(np.float64), dur[mi].astype(np.float64)
                    # lower envelope: the fastest ops per length bin (the op alone on a ready path)
                    bins = np.array([1, 16, 64, 128, 256, 384, 512, 640, 768, 896, 1025])
                    env = []
                    for a, b in zip(bins[:-1], bins[1:]):
                        mm = (x >= a) & (x < b)
                        if mm.sum() >= 50:
                            env.append((np.median(x[mm]), np.percentile(y[mm], 1), np.percentile(y[mm], 10), np.median(y[mm])))
                    if len(env) >= 2:
                        ev = np.array(env)
                        s1 = np.polyfit(ev[:, 0], ev[:, 1], 1)
                        s10 = np.polyfit(ev[:, 0], ev[:, 2], 1)
                        s50 = np.polyfit(ev[:, 0], ev[:, 3], 1)
                        line += (f"  p1: {s1[0]:.3f}/word + {s1[1]:.0f}   p10: {s10[0]:.3f} + {s10[1]:.0f}   "
                                 f"median: {s50[0]:.3f} + {s50[1]:.0f}")
                print(line)
    if out:
        np.savez(out, **O)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
