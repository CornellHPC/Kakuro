#!/usr/bin/env python3
"""
io_model.py — per-solve host I/O of a DLD build: words on the link for each layout option, and the time the CS-3
link needs for them (host only, no plan needed: only the class of every b row and output row).

  python3 io_model.py --build <build dir>                      # artifact_path.json + schedule.npz of a build
  python3 io_model.py --file A.npz --cutoffs c.npy --outputs o.npy --schedule s.npz [--S 755] [--down]
  python3 io_model.py --file ... --classes tail                # no schedule: the planner's class map

Layouts (what compile_dld.py builds):
  legacy        r3 homes: the whole rectangle, MAX_X / MAX_Y words per PE from the build's params (--build only)
  balanced      --x-homes balanced --y-homes balanced: ceil(busiest class / S) words on every PE
  + x-cols k    b~ in the first k PE columns: ceil(busiest class / k) words on k * S PEs
  + balance-io  class swaps (dld_plan.balance_sched): the busiest class comes down to the even split's cap
  + io16 y|xy   half precision: two values per word for that vector
Link (CS-3, docs/io_optimization.md; MB = 1e6 bytes). Fits of the DLD runs on the CS-3 (chr21 and chr1 builds, five
runs each at 16 and 48 channels, 5.4 to 91 MB per solve; the kernel is inside A1); 8 channels: streambench only;
32: one DLD size with streambench's slopes. The fits hold within 9 % (one solve) and 11 % (queued).
  one solve at a time   t = A1 + (x + y) / R1                  x in, launch, y out: nothing can overlap
  K queued solves       t = AQ + max(x, y) / RQ               independent right-hand sides: the y of one solve drains
                                                              while the x of the next lands and the wafer computes
  channels   R1 GB/s   A1 ms    RQ GB/s   AQ ms
     8        3.84     0.10      3.88     0.11      (16 is the SDK's limit; 32 and 48 need the derived front end,
    16        8.21     0.59      7.85     0.15       streambench/mk_cslc_x.sh, an unsupported configuration that
    32        9.08     0.29     11.0      0.07       ran on the CS-3 with every transfer checked)
    48        9.54     0.33     11.18     0.07
A1 is mostly the fixed part of one D2H (0.2-0.3 ms) plus the kernel; the rate is per channel (0.45-0.59 GB/s) up to
16 channels and then bends towards a ceiling of 11-11.6 GB/s per direction whose cause is not established.
"""
import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE)); sys.path.insert(0, _HERE)

# channels -> (R1 GB/s, A1 ms, RQ GB/s, AQ ms): see the docstring (DLD runs; 8 channels: streambench).
# Fitted on COL_MAJOR host arrays with one y read. ROW_MAJOR arrays (DevIO(order="row")) read about 10 % faster for
# one solve (16 channels: 9-17 %) and a large read in column ranges another 8-18 % at 48 channels: not in the fit.
LINK = {8: (3.84, 0.10, 3.88, 0.11), 16: (8.21, 0.59, 7.85, 0.15), 32: (9.08, 0.29, 11.0, 0.07), 48: (9.54, 0.33, 11.18, 0.07)}


def t_single(x_mb, y_mb, ch, solve_ms=0.0):
    """solve_ms: kernel time BEYOND the 0.06-0.15 ms of the fitted runs (those are inside A1)"""
    r1, a1, _rq, _aq = LINK[ch]
    return a1 + (x_mb + y_mb) / r1 + solve_ms


def t_queued(x_mb, y_mb, ch):
    _r1, _a1, rq, aq = LINK[ch]
    return aq + max(x_mb, y_mb) / rq


def class_counts(args):
    """(S, b rows per class, output rows per class, legacy words (x, y) or None, device PEs, label)"""
    legacy = None
    if args.build:
        a = json.load(open(os.path.join(args.build, "artifact_path.json")))
        m, p, prm = a["matrix"], a["plan"], a["params"]
        S, W = int(p["S"]), int(p.get("W", p["S"]))
        file, outputs = m["file"], m.get("outputs")
        sched = os.path.join(args.build, "schedule.npz") if p.get("schedule") else None
        down = bool(m.get("down"))
        legacy = (int(prm["MAX_X"]), int(prm["MAX_Y"])) if p.get("x_homes") == "legacy" else None
        label = os.path.basename(os.path.normpath(args.build))
    else:
        S = W = args.S
        file, outputs, sched, down = args.file, args.outputs, args.schedule, args.down
        label = os.path.basename(file)
    z = np.load(file, allow_pickle=False)
    indptr = z["indptr"]
    K = len(indptr) - 1
    src = np.diff(indptr) == 0
    ym = np.ones(K, dtype=bool)
    if outputs:
        rows = np.load(outputs).astype(np.int64)
        ym = np.zeros(K, dtype=bool)
        ym[rows[rows >= 0]] = True
    if sched:
        pi = np.load(sched)["pi"].astype(np.int64)
        assert not down, "a schedule is for one direction: give the DOWN schedule and its own matrix"
    else:
        from compile_dld import make_plan  # noqa: F401  (imports scipy only when a class map has to be planned)
        from dld_matrix import build_system
        from dld_plan import classes_for
        cfg = dict(preset=None, K=None, levels=None, leaves=None, b1=28.0, file=file, cutoffs=args.cutoffs, seed=0,
                   val_seed=None, general=None, contract=False, outputs=outputs, down=down,
                   val_lo=0.5, val_hi=1.5, diag_lo=1.0, diag_hi=2.0)
        sysd = build_system(cfg)
        pi, _ = classes_for(sysd["N"], sysd["height"], S, args.classes)
        if down:
            src, ym = np.asarray(sysd["b_rows"], dtype=bool), np.asarray(sysd["y_rows"], dtype=bool)
    return S, np.bincount(pi[src], minlength=S), np.bincount(pi[ym], minlength=S), legacy, W * S, label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default=None, help="build dir with artifact_path.json (and schedule.npz)")
    ap.add_argument("--file"); ap.add_argument("--cutoffs"); ap.add_argument("--outputs"); ap.add_argument("--schedule")
    ap.add_argument("--S", type=int, default=755)
    ap.add_argument("--classes", default="tail", choices=["cyclic", "tail"])
    ap.add_argument("--down", action="store_true")
    ap.add_argument("--x-cols", type=int, default=16)
    ap.add_argument("--solve-ms", type=float, default=0.0,
                    help="kernel time beyond the fitted runs' (their 0.06-0.15 ms is inside the fitted constant)")
    ap.add_argument("--channels", default="16,32,48")
    args = ap.parse_args()
    S, cx, cy, legacy, n_dev, label = class_counts(args)
    nx, ny = int(cx.sum()), int(cy.sum())
    n = S * S
    k = args.x_cols
    chs = [int(c) for c in args.channels.split(",")]
    print(f"io_model: {label}: S={S}, {nx:,} b rows (per class max {cx.max():,} mean {cx.mean():.0f}), {ny:,} output "
          f"rows (per class max {cy.max():,} mean {cy.mean():.0f}); useful {4e-6 * nx:.2f} + {4e-6 * ny:.2f} MB; "
          f"solve {args.solve_ms} ms")
    rows = []
    if legacy:
        rows.append(("legacy homes (as built)", legacy[0] * n_dev, legacy[1] * n_dev))
    xw = -(-int(cx.max()) // S); yw = -(-int(cy.max()) // S)
    rows.append((f"balanced homes (x {xw}, y {yw})", xw * n, yw * n))
    xk = -(-int(cx.max()) // k)
    rows.append((f"+ x-cols {k} (x {xk})", xk * k * S, yw * n))
    capx = -(-nx // (S * k)); capy = -(-ny // (S * S))
    rows.append((f"+ balance-io (x {capx}, y {capy})", capx * k * S, capy * n))
    # half precision: two values per word. The swaps then aim at an even number of values per PE, so the words are
    # those of the even split (or of the busiest class when that already fits)
    x16 = -(-(-(-nx // (S * k))) // 2)
    y16 = -(-(-(-ny // (S * S))) // 2)
    rows.append((f"+ io16 y (y {y16} words of 2 values)", capx * k * S, y16 * n))
    rows.append((f"+ io16 xy (x {x16}, y {y16})", x16 * k * S, y16 * n))
    hdr = "".join(f"{f'{c} ch: one / queued':>22}" for c in chs)
    print(f"  {'layout':36s} {'x MB':>7} {'y MB':>7} {'pad':>5} {hdr}   (ms per solve, model)")
    for lab, xwords, ywords in rows:
        xm, ym_ = 4e-6 * xwords, 4e-6 * ywords
        pad = (xm + ym_) / (4e-6 * (nx + ny))
        cells = "".join(f"{t_single(xm, ym_, c, args.solve_ms):11.3f} /{t_queued(xm, ym_, c):8.3f} " for c in chs)
        print(f"  {lab:36s} {xm:7.2f} {ym_:7.2f} {pad:5.2f} {cells}")
        print("RESULT_IOMODEL," + ",".join([label, lab.replace(",", ";"), f"{xm:.3f}", f"{ym_:.3f}"] +
                                           [f"{c}:{t_single(xm, ym_, c, args.solve_ms):.3f}:{t_queued(xm, ym_, c):.3f}"
                                            for c in chs]))


if __name__ == "__main__":
    main()
