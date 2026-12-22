#!/usr/bin/env python3
"""
npz_split.py — split the single-step launches of the profiled stored-once builds into their parts, per PE, from the
small arrays of prof_{op_0,pca_30,lz_8,lz_64,lz_120}.npz (ts = each PE's start / end stamps, pca_cyc = each PE's four
slot counters); the event array pb (1.6-4.2 GB uncompressed) is not read.

    python3 npz_split.py $WORK/bounds/hw/dld_S755_c21_mirp $WORK/bounds/hw/dld_S755_c1_mirp > npz_split.txt

An aligned build (ALIGN, ALIGNX > 0) starts every PE together and stamps slot 0 after the wait, so a PE's
dur = (end - start) is the wall time of its end. Its slots after the solve end at that same instant, so
    solve end on the PE (wall) = dur - (pass 1 + pass 2 + projection slots)          (pca and lz)
    pass 1 end = dur - (pass 2 + projection), pass 2 end = dur - projection          (pca: each part runs once)
pca_t is set before the align wait, so slot 0 holds the wait: sum of slots - dur = wait - ~260 (checked below).
PE index = device column-major: x * S + y.
"""
import json
import os
import sys

import numpy as np

ALIGN, ALIGNX = 34, 41


def load(path):
    d = np.load(path)
    S = int(d["S"])
    ts = d["ts"].astype(np.int64)
    t0 = (ts[0] & 0xFFFF) | ((ts[1] & 0xFFFF) << 16)
    t1 = (ts[2] & 0xFFFF) | ((ts[3] & 0xFFFF) << 16)
    dur = (t1 - t0) & 0xFFFFFFFF
    cyc = d["pca_cyc"].astype(np.int64)
    return S, dur, cyc, int(d["launch_total"]), str(d["kind"]), int(d["nf"])


def q(a):
    return [int(v) for v in np.percentile(a, [0, 1, 50, 99, 100])]


def amax(a, px, py):
    i = int(np.argmax(a))
    return [int(a[i]), int(px[i]), int(py[i])]


for bdir in sys.argv[1:]:
    for name in ("op_0", "pca_30", "lz_8", "lz_64", "lz_120"):
        p = os.path.join(bdir, f"prof_{name}.npz")
        if not os.path.exists(p):
            continue
        S, dur, cyc, tot, kind, nf = load(p)
        n = S * S
        idx = np.arange(n)
        px, py = idx // S, idx % S
        wait = ((S - 1 - px) * ALIGNX + py * ALIGN) >> 4
        r = dict(build=os.path.basename(bdir).replace("dld_S755_", ""), step=name, launch_total=tot,
                 end_max_pe=amax(dur, px, py), end_q=q(dur))
        # the end of the launch on a PE against its place: the start pattern of the next step of a multi-step launch
        dist = np.abs(px - py)
        A = np.column_stack([np.ones(n), dist, px, py])
        co, *_ = np.linalg.lstsq(A, dur.astype(float), rcond=None)
        r["end_fit_const_dist_x_y"] = [round(float(v), 3) for v in co]
        r["end_fit_rms"] = round(float(np.sqrt(np.mean((A @ co - dur) ** 2))), 1)
        if kind != "op":
            ssum = cyc.sum(axis=0)
            r["slots_minus_dur_minus_wait_q"] = q(ssum - dur - wait)
            c = int(dur.argmax())
            r["crit_pe_slots"] = [int(v) for v in cyc[:, c]]
            r["crit_pe_wait"] = int(wait[c])
            r["slot_max"] = [int(v) for v in cyc.max(axis=1)]
            e0 = dur - cyc[1] - cyc[2] - cyc[3]
            r["solve_end_max_pe"], r["solve_end_q"] = amax(e0, px, py), q(e0)
            r["crit_pe_solve_end"] = int(e0[c])
            r["proj_slot_q"] = q(cyc[3])
            if kind == "pca":
                e1 = dur - cyc[2] - cyc[3]
                e2 = dur - cyc[3]
                r["pass1_end_max_pe"], r["pass1_end_q"] = amax(e1, px, py), q(e1)
                r["pass2_end_max_pe"], r["pass2_end_q"] = amax(e2, px, py), q(e2)
                r["wall_split_solve_pass1_pass2_proj"] = [int(e0.max()), int(e1.max() - e0.max()),
                                                          int(e2.max() - e1.max()), int(dur.max() - e2.max())]
        print(json.dumps(r), flush=True)
