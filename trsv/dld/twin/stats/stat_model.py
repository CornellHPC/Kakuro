#!/usr/bin/env python3
"""stat_model.py — the statistics-only cycle model of the DLD square solve (S x S PEs, CHUNK-row pieces).

Input: the levels of the system the kernel solves, the rows of every level n_l and the nonzeros whose COLUMN is in
the level e_l (out-edges of the level). Nothing else: no placement, no schedule, no matrix.

    w_l = n_l / S          rows of the level on one lane (a lane = the S PEs of one row class). The placement of
                           record balances the lanes to 1 % (stat_features.py: lane_max / lane_mean), so this is
                           what every lane streams in round l; with the schedules of record a round is a level.
    a_l = e_l / S^2        nonzeros a PE applies when the level's values arrive (mean over PEs)

    T   = sum_l [ t0 + c1 min(w_l, w0) + c2 max(w_l - w0, 0) + cA a_l ]  -  (cA - cA0) a_0  +  t_end

    t0     per level: a piece's fixed work on the path (task switches, the diagonal's turn-around, the first hops)
    c1     cycles per row while a level's rows on a lane are fewer than w0: pack, reduce, local solve, multicast and
           the next level's receive follow each other, each over the same rows
    c2     cycles per row past w0: the stages overlap, the lane runs at its cycle time
    cA     cycles per nonzero of the MEAN PE for the levels >= 1: the applies run under the streams and the round
           waits for its busiest PE (2-5 x the mean nonzeros in those rounds), so cA is several times the apply cost
    cA0    level 0 (the inputs: no stream runs yet, every PE applies alone): the apply cost itself, MEASURED, not
           fitted: round 0 of chr1 against chr21 = (18,588 - 9,772) / (720.5 - 191.5) = 16.67 cycles per nonzero
           (lane model C_MAP 16.08; SpMV @map 16-18)
    t_end  max over PEs of the end minus the mean over PEs (the per-round data is a mean over PEs): MEASURED, the
           median over the runs with stamps (chr21 1,220, chr1 1,599)
    w0     512 rows (CHUNK / 2), chosen by a scan (256 ... 1024), not fitted with the rest

Four fitted constants (t0, c1, c2, cA), least squares on relative errors of (a) the round lengths of the runs that
saved per-PE round stamps and (b) the totals of all builds (weight 3). stat_fit.py fits, validates leave-one-genome-out
and writes stat_fit.json; `constants()` reads it (the defaults below are a fit on the records).

What it is not: the rows per level stand for the lanes only because the placement balances them, cA holds the
imbalance of the nonzeros over PEs as one number, and levels become rounds only with the schedules of record. A
graph whose nonzeros sit on few PEs, or a schedule that splits or merges levels, is outside it.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CA0 = 16.67
DEFAULT = dict(form="knee", w0=512.0, t0=1051.7, c1=9.986, c2=2.070, cA=69.64, cA0=CA0, t_end=1400.0)


def constants(path=None):
    p = path or f"{HERE}/stat_fit.json"
    if os.path.exists(p):
        j = json.load(open(p))
        if "model" in j:
            return j["model"]
    return dict(DEFAULT)


def basis(w, a, form="knee", w0=512.0):
    """Per-level columns of the fitted constants: [1, word term 1, word term 2, a_l for l >= 1]."""
    w = np.asarray(w, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    a1 = a.copy()
    if len(a1):
        a1[0] = 0.0
    one = np.ones_like(w)
    if form == "knee":
        return np.c_[one, np.minimum(w, w0), np.maximum(w - w0, 0.0), a1]
    if form == "log":
        return np.c_[one, np.log1p(w / w0), w, a1]
    raise ValueError(form)


def level_cycles(rows_lvl, oute_lvl, S=755, c=None):
    """Cycles of every level (the round's length, mean over PEs)."""
    c = c or constants()
    w = np.asarray(rows_lvl, dtype=np.float64) / S
    a = np.asarray(oute_lvl, dtype=np.float64) / S ** 2
    t = basis(w, a, c["form"], c["w0"]) @ np.array([c["t0"], c["c1"], c["c2"], c["cA"]])
    if len(t):
        t[0] += c["cA0"] * a[0]
    return t


def predict(rows_lvl, oute_lvl, S=755, c=None):
    """Cycles of one solve (max over PEs, from the aligned start)."""
    c = c or constants()
    return float(level_cycles(rows_lvl, oute_lvl, S, c).sum() + c["t_end"])


def fit(builds, rounds, form="knee", w0=512.0, t_end=1400.0, wt=3.0, cA0=CA0):
    """builds: [{name, w (per level), a (per level), y (chip total)}], rounds: {name: round lengths} for builds in
    `builds` (or others given as dicts with w, a). Returns the constants dict."""
    X, y = [], []
    by = {b["name"]: b for b in builds}
    for n, rl in rounds.items():
        b = by[n] if n in by else None
        if b is None:
            continue
        B = basis(b["w"], b["a"], form, w0)
        for r in range(min(len(rl), len(B))):
            fixed = cA0 * b["a"][0] if r == 0 else 0.0
            X.append(B[r] / rl[r])
            y.append((rl[r] - fixed) / rl[r])
    for b in builds:
        if b.get("y") is None:
            continue
        B = basis(b["w"], b["a"], form, w0).sum(axis=0)
        X.append(wt * B / b["y"])
        y.append(wt * (b["y"] - cA0 * b["a"][0] - t_end) / b["y"])
    c, *_ = np.linalg.lstsq(np.array(X), np.array(y), rcond=None)
    return dict(form=form, w0=float(w0), t0=float(c[0]), c1=float(c[1]), c2=float(c[2]), cA=float(c[3]), cA0=float(cA0),
                t_end=float(t_end))


def predict_build(b, c):
    t = basis(b["w"], b["a"], c["form"], c["w0"]) @ np.array([c["t0"], c["c1"], c["c2"], c["cA"]])
    t[0] += c["cA0"] * b["a"][0]
    return float(t.sum() + c["t_end"]), t


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("usage: stat_model.py <rows per level, comma separated> <out-edges per level, comma separated> [S]")
        sys.exit(1)
    rl = [float(x) for x in sys.argv[1].split(",")]
    el = [float(x) for x in sys.argv[2].split(",")]
    S_ = int(sys.argv[3]) if len(sys.argv) > 3 else 755
    c_ = constants()
    t_ = level_cycles(rl, el, S_, c_)
    print("constants:", c_)
    print("cycles per level:", [round(float(x)) for x in t_])
    T_ = predict(rl, el, S_, c_)
    print(f"total {T_:,.0f} cycles = {T_ / 737e6 * 1e3:.4f} ms at the measured 737 MHz ({T_ / 850e6 * 1e3:.4f} ms at the nominal 850 MHz)")
