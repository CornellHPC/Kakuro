#!/usr/bin/env python3
"""Model against chip on every lane: when does the root PE of each class end each round?

usage: root_cmp.py <A.npz> <cutoffs.npy> <spec> <chip log> [--layout square:755 | aux:755:28 | auxr:810:14]
                   [--stagger a,b | --skew 7.6] [--L0 1.1 --o 883.4 --cs 1.29] [--chunk 1024] [--top 12] [--save f.npz]
                   [--emit f.log: write the model's own field in the log format instead (self-test: comparing it
                    gives zero residuals)]
       spec: tail | center:... | file:<schedule.npz>   (sched_study specs)

The driver prints ROUNDS_ROOT lines (run_dld_test.py: the end of every round on the root PE of every class, on the
root's own clock). The per-round table of a run follows one PE, the slowest; this follows all 755 lanes, so it shows
in which rounds, on which lanes and by how much the model leaves the chip.

Model side, per class c and round r: the latest of its pieces of that round,
    reduce done (the model's piece end) + local solve + 128 + the root's own apply of the piece (257 + C_MAP per
    nonzero of the piece on the diagonal block, when it has any): what the kernel has done when it stamps the round,
moved to the root's clock: minus the launch time of the root PE (--stagger a,b: a per PE column, b per PE row; 0,0 for
a build that waits; --skew: the row-only form). Classes without a piece in a round are left out of that round.

Printed: per round the residual chip - model (median, 10th and 90th percentile over the classes), the residual of
the round's own duration, the same by distance of the class from the grid centre; then a least-squares fit of the
per-round residual on what the lane does in that round (rows, pieces, nonzeros the root applies), for fat, middle
and thin rounds separately; then the largest single deviations.
"""
import base64
import os
import re
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
import sched_study as ss                                            # noqa: E402


def opt(name, default, typ=float):
    return typ(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def read_log(fn, S):
    rounds, total = {}, None
    for line in open(fn, errors="replace"):
        line = line.strip()
        if line.startswith("ROUNDS_ROOT,"):
            _, r, b = line.split(",", 2)
            v = np.frombuffer(base64.b64decode(b), dtype=np.int32)
            if len(v) == S:
                rounds[int(r)] = v.astype(np.float64)       # the last solve's stamps win (one dump per run)
        m = re.search(r"cycles_max=(\d+)", line)
        if m and line.startswith("RESULT,"):
            total = int(m.group(1))
    if not rounds:
        sys.exit(f"{fn}: no ROUNDS_ROOT lines (run with the current run_dld_test.py)")
    n = max(rounds) + 1
    C = np.full((S, n), np.nan)
    for r, v in rounds.items():
        C[:, r] = v
    return C, total


def main():
    _vals = {sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a.startswith("--")}
    args = [a for a in sys.argv[1:] if not a.startswith("--") and a not in _vals]
    file, cut, spec, logf = args[:4]
    chunk = opt("--chunk", 1024, int)
    _pc = ss.PLACER_CONSTS[opt("--consts", "sdk210", str)]  # the placer's constant set (dld_place.py --consts)
    L0, o, cs = opt("--L0", _pc["L0"]), opt("--o", _pc["o"]), opt("--cs", _pc["cs"])
    layout = opt("--layout", "square:755", str)
    stag = tuple(float(v) for v in opt("--stagger", "", str).split(",")) if "--stagger" in sys.argv else None
    skew = opt("--skew", 7.6)
    top = opt("--top", 12, int)
    c1 = ss.C1[_pc["c1"]]
    ss.C_MAP = _pc["c_map"]
    N, height = ss.load(file, cut)
    NT = N.T.tocsr()
    dst, src = ss.edges(N)
    lay = ss.make_layout(layout)
    pi, g, r, info, fch = ss.schedule(N, NT, height, lay, spec)
    P = ss.build_pieces(N, dst, src, pi, g, lay, chunk, fch)
    T, start, fin, avail = ss.simulate(P, lay, L0, o, c1, cs=cs, skew=stag if stag is not None else skew,
                                       want_times="avail")
    piece = P.piece_of_row
    pd, ps = piece[dst], piece[src]
    own = (P.cls[pd] == P.cls[ps]) & (pd != ps)
    app_own = np.bincount(ps[own], minlength=P.n).astype(np.float64)
    del pd, ps, own
    # what the kernel stamps as the end of a round on a root: reduce done, local solve, 128 cycles to the multicast,
    # and the root's own apply of the piece when it has nonzeros on the diagonal PE (257 + C_MAP per nonzero); the
    # same definition as lane_fit.py (ROOT_FIX, APP_FIX)
    end_p = fin + 20.0 * P.loc + 128.0 + np.where(app_own > 0, 257.0 + ss.C_MAP * app_own, 0.0)
    S = lay.n_classes
    rnd = (P.grp // 2).astype(np.int64)
    nr = int(rnd.max()) + 1
    M = np.full((S, nr), -np.inf)
    np.maximum.at(M, (P.cls, rnd), end_p)
    M[~np.isfinite(M)] = np.nan
    rows = np.zeros((S, nr))
    np.add.at(rows, (P.cls, rnd), P.rows)
    pieces = np.zeros((S, nr))
    np.add.at(pieces, (P.cls, rnd), 1)
    appo = np.zeros((S, nr))
    np.add.at(appo, (P.cls, rnd), app_own)
    # the root's clock starts at its own launch
    cl = np.arange(S)
    if stag is not None:
        sa, sb = stag
        if getattr(lay, "turned", False):
            off = sa * lay.lane[cl] + sb * (lay.C - 1 - lay.gamma[cl])
        else:
            off = sa * lay.gamma[cl] + sb * (lay.R - 1 - lay.rho[cl])
        how = f"start form {stag}"
    else:
        off = skew * (lay.R - 1 - lay.lane[cl])
        how = f"row-only skew {skew:g}"
    M = M - off[:, None]
    if "--emit" in sys.argv:                                     # self-test: write the model's field as a log
        with open(opt("--emit", "", str), "w") as f:
            for k in range(nr):
                v = np.where(np.isfinite(M[:, k]), M[:, k], 0.0).astype(np.int32)
                f.write(f"ROUNDS_ROOT,{k},{base64.b64encode(v.tobytes()).decode()}\n")
            f.write(f"RESULT,solver=dld,cycles_max={int(T)},status=MODEL\n")
        print(f"wrote the model's field to {opt('--emit', '', str)}")
        return
    C, total = read_log(logf, S)
    n = min(nr, C.shape[1])
    C, M, rows, pieces, appo = C[:, :n], M[:, :n], rows[:, :n], pieces[:, :n], appo[:, :n]
    R = C - M                                                    # residual of the round's end, per class
    prevC = np.concatenate([np.zeros((S, 1)), C[:, :-1]], axis=1)
    prevM = np.concatenate([np.zeros((S, 1)), M[:, :-1]], axis=1)
    dC, dM = C - prevC, M - prevM                                # the round's own duration on that root
    dR = dC - dM
    dR[:, 1:][np.isnan(M[:, :-1])] = np.nan                      # no piece in the previous round: no clean duration
    cen = np.abs(cl - (S - 1) / 2.0)
    bands = [("centre", cen < S / 6), ("middle", (cen >= S / 6) & (cen < S / 3)), ("edge", cen >= S / 3)]
    print(f"{os.path.basename(file)} {spec.split('/')[-1]} on {layout}, {how}: model T {T:,.0f}"
          + (f", chip {total:,} (model / chip {T / total:.3f})" if total else ""))
    print("  residual = chip - model at the end of the round on each class's root (its own clock); 'dur' = the same for the "
          "round's own duration")
    print(f"  {'round':>5} {'classes':>7} {'rows/class':>10} | {'model med':>9} {'chip med':>9} | {'resid med':>9} {'p10':>7} {'p90':>7} |"
          f" {'dur med':>8} {'p10':>7} {'p90':>7} | " + " ".join(f"{b[0] + ' resid':>12}" for b in bands))
    q = lambda v, p: float(np.nanpercentile(v, p)) if np.isfinite(v).any() else float("nan")
    for k in range(n):
        ok = np.isfinite(R[:, k])
        if not ok.any():
            continue
        line = (f"  {k:5d} {int(ok.sum()):7d} {rows[ok, k].mean():10,.0f} | {q(M[ok, k], 50):9,.0f} {q(C[ok, k], 50):9,.0f} | "
                f"{q(R[ok, k], 50):+9,.0f} {q(R[ok, k], 10):+7,.0f} {q(R[ok, k], 90):+7,.0f} | "
                f"{q(dR[ok, k], 50):+8,.0f} {q(dR[ok, k], 10):+7,.0f} {q(dR[ok, k], 90):+7,.0f} | ")
        line += " ".join(f"{q(R[ok & b[1], k], 50):+12,.0f}" if (ok & b[1]).any() else f"{'-':>12}" for b in bands)
        print(line)
    last = np.array([np.flatnonzero(np.isfinite(R[c]))[-1] if np.isfinite(R[c]).any() else -1 for c in range(S)])
    okc = last >= 0
    fr = R[cl[okc], last[okc]]
    print(f"  at each class's last round: residual median {np.median(fr):+,.0f}, p10 {np.percentile(fr, 10):+,.0f}, "
          f"p90 {np.percentile(fr, 90):+,.0f}; the model's last root {np.nanmax(M):,.0f}, the chip's {np.nanmax(C[np.isfinite(M)]):,.0f}")
    # what the per-round residual goes with
    print("  fit of the round's residual duration on what the lane does in that round (least squares; cycles):")
    print(f"    {'rounds':28s} {'n':>7} {'const':>8} {'per row':>8} {'per piece':>9} {'per root nnz':>12} {'sd before':>9} {'after':>7}")
    mx = np.nanmax(rows, axis=0)
    groups = [("fat (> 1 piece per class)", mx > chunk), ("middle (100 .. 1 piece)", (mx <= chunk) & (mx >= 100)),
              ("thin (< 100 rows)", mx < 100)]
    for name, gm in groups:
        sel = np.isfinite(dR) & gm[None, :]
        sel[:, 0] = False                                        # round 0 is the start, treated above
        if sel.sum() < 20:
            continue
        y = dR[sel]
        X = np.stack([np.ones(sel.sum()), rows[sel], pieces[sel], appo[sel]], axis=1)
        keep = np.abs(y - np.median(y)) < 5 * (np.percentile(y, 84) - np.percentile(y, 16) + 1)
        co, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        res = y[keep] - X[keep] @ co
        print(f"    {name:28s} {int(keep.sum()):7,d} {co[0]:+8.0f} {co[1]:+8.3f} {co[2]:+9.0f} {co[3]:+12.2f} {y[keep].std():9.0f} {res.std():7.0f}")
    # which term of the chain is short: the residual against the model's own terms for the piece that ends the round
    # on that lane. The model charges c_lane per row of the piece, c_out per row of the binding input piece, C_MAP
    # per nonzero the binding PE applies and 1 per cycle of distance; a coefficient here is the correction to that.
    dlat = P.dep_lat + ss.C_MAP * P.dep_app
    val = avail[P.dep_q] + dlat
    ptr = P.dep_ptr
    bq = np.full(P.n, -1, dtype=np.int64)
    bapp, blat, ready = np.zeros(P.n), np.zeros(P.n), np.zeros(P.n)
    for p_ in range(P.n):
        a_, b_ = ptr[p_], ptr[p_ + 1]
        if b_ > a_:
            k_ = a_ + int(np.argmax(val[a_:b_]))
            bq[p_], bapp[p_], blat[p_], ready[p_] = P.dep_q[k_], P.dep_app[k_], P.dep_lat[k_], val[k_] + L0
    depb = (bq >= 0) & (ready >= start - 0.5)                    # the piece started when its input was ready
    lastp = np.full((S, nr), -1, dtype=np.int64)
    best = np.full((S, nr), -np.inf)
    for p_ in np.argsort(end_p):
        lastp[P.cls[p_], rnd[p_]] = p_                           # ascending end: the last write is the latest piece
    lp = lastp[:, :n]
    okl = lp >= 0
    f_np = np.where(okl, P.rows[np.maximum(lp, 0)], 0).astype(np.float64)
    f_nq = np.where(okl & (bq[np.maximum(lp, 0)] >= 0), P.rows[np.maximum(bq[np.maximum(lp, 0)], 0)], 0).astype(np.float64)
    f_app = np.where(okl, bapp[np.maximum(lp, 0)], 0.0)
    f_lat = np.where(okl, blat[np.maximum(lp, 0)], 0.0)
    f_dep = np.where(okl, depb[np.maximum(lp, 0)], False)
    print("  the same residual against the model's own terms for the piece that ends the round on the lane (corrections to")
    print(f"  c_lane {c1 * lay.load * cs:.2f} per row, c_out 1.10 per input row, C_MAP {ss.C_MAP:.2f} per applied nonzero, 1 per cycle of distance):")
    print(f"    {'rounds, how the last piece started':44s} {'n':>7} {'const':>8} {'per row':>8} {'per input row':>13} {'per nonzero':>11} {'per dist':>8} {'sd before':>9} {'after':>7}")
    for name, gm in groups:
        for hname, hm in (("waited for an input", f_dep), ("waited for its lane", ~f_dep)):
            sel = np.isfinite(dR) & gm[None, :] & hm & okl
            sel[:, 0] = False
            if sel.sum() < 50:
                continue
            y = dR[sel]
            X = np.stack([np.ones(sel.sum()), f_np[sel], f_nq[sel], f_app[sel], f_lat[sel]], axis=1)
            keep = np.abs(y - np.median(y)) < 5 * (np.percentile(y, 84) - np.percentile(y, 16) + 1)
            co, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
            res = y[keep] - X[keep] @ co
            print(f"    {name.split(' (')[0] + ', ' + hname:44s} {int(keep.sum()):7,d} {co[0]:+8.0f} {co[1]:+8.3f} {co[2]:+13.3f} {co[3]:+11.2f} {co[4]:+8.3f} "
                  f"{y[keep].std():9.0f} {res.std():7.0f}   (means: rows {f_np[sel].mean():.0f}, input rows {f_nq[sel].mean():.0f}, nonzeros {f_app[sel].mean():.0f}, dist {f_lat[sel].mean():.0f})")
    d = np.where(np.isfinite(dR), dR, 0.0)
    d[:, 0] = 0.0
    flat = np.argsort(-np.abs(d), axis=None)[:top]
    print(f"  the {top} largest single deviations of a round's duration (class, round: chip, model; rows, pieces, root nnz):")
    for f_ in flat:
        c, k = divmod(int(f_), n)
        print(f"    class {c:3d} round {k:2d}: chip {dC[c, k]:8,.0f} model {dM[c, k]:8,.0f} ({dR[c, k]:+,.0f}); "
              f"rows {rows[c, k]:,.0f}, pieces {pieces[c, k]:.0f}, root nnz {appo[c, k]:,.0f}")
    if "--save" in sys.argv:
        np.savez_compressed(opt("--save", "", str), chip=C, model=M, rows=rows, pieces=pieces, root_nnz=appo, off=off)


if __name__ == "__main__":
    main()
