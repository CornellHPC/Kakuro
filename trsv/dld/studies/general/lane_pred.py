#!/usr/bin/env python3
"""lane_pred.py <name> --sched <sched.npz> --chunk <CHUNK> [--check] [--bound] — the lane model (trsv/dld/lane_fit.py)
and the latency bounds (bound_study.py) for a general system and the schedule gate.py wrote. Host only.

Lane model: lane_fit.sim with the frozen byte-offset constants (BUILD sdk210bo = CS3_SQUARE_210_BO), layout
square:755, host launch (default stagger), spec filer:<schedule> (its classes AND rounds), --chunk = the plan's CHUNK:
what `lane_fit.py predict <A> <cutoffs> filer:<sched> --chunk C --build sdk210bo` prints.
lane_fit._prep builds work[rounds, S, S] in float64 (4.6 MB per round at S = 755: 3,000 rounds = 14 GB), so a deep
factor is prepared by prep_sparse() below: the same code with that one table kept sparse (the round's busiest leader /
other PE of each lane taken from the (round, class, lane) entries that exist). --check runs lane_fit._prep as well
(only when its table fits) and requires the same T to the last bit.

CAVEATS the numbers carry (also printed): sched_study.load makes the matrix binary and every constant was fitted on
binary GRG kernels (VALUED = 0). A general factor needs VALUED = 1 (an FMA per nonzero and per local edge, 4 more
bytes per nonzero), which no fitted run had: the prediction is an extrapolation and most likely low.

--bound: bound_study.py --modes solve --floors cs3:a=15:p=6,physical on the same schedule (as for the ablation predictions):
P1 path, P2 busiest PE, P3 kernel events, P = max; U over all placements. Its piece tables are (pieces, S) dense, so
it runs only when pieces x S x ~60 B fits; P1 (path) and the chain are computed here for every case.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

import gen_lib as g

sys.argv, _ARGV = sys.argv[:1], sys.argv          # lane_fit reads its own options from sys.argv at import
import lane_fit as lf                             # noqa: E402
import sched_study as ss                          # noqa: E402
import bound_study as bs                          # noqa: E402
sys.argv = _ARGV


def prep_sparse(r):
    """lane_fit._prep for APPLY_RULE 'round', a square layout, no log: identical arithmetic, work[] kept sparse."""
    assert lf.APPLY_RULE == "round"
    ss.C_MAP = float(os.environ.get("LF_CMAP", 16.08))
    N, height = ss.load(r["A"], r["cutoffs"])
    NT = N.T.tocsr()
    dst, src = ss.edges(N)
    lay = ss.make_layout(r.get("layout", "square:755"))
    assert lay.name.startswith("square")
    pi, gq, _r, info, fch = ss.schedule(N, NT, height, lay, r["spec"])
    del NT
    P = ss.build_pieces(N, dst, src, pi, gq, lay, int(r.get("chunk", 1024)), fch)
    piece = P.piece_of_row
    pd, ps = piece[dst], piece[src]
    nl = pd != ps
    own = (P.cls[pd] == P.cls[ps]) & nl
    app_own = np.bincount(ps[own], minlength=P.n).astype(np.float64)
    rnd = (P.grp // 2).astype(np.int64)
    nr = int(rnd.max()) + 1
    S, nL = lay.n_classes, lay.n_lanes
    G = int(r.get("G", 27))
    key = ps[nl].astype(np.int64) * nL + P.lane[pd[nl]]
    del pd, ps, nl, own
    pk, pc = np.unique(key, return_counts=True)
    del key
    kq = (rnd[pk // nL] * S + P.cls[pk // nL]) * nL + pk % nL
    w = ss.C_MAP * pc + lf.APP_FIX
    del pk, pc
    # work[r, u, v] = sum of w over the entries of (r, u, v): sparse
    o = np.argsort(kq, kind="stable")
    kq, w = kq[o], w[o]
    del o
    first = np.ones(len(kq), dtype=bool)
    if len(kq) > 1:
        np.not_equal(kq[1:], kq[:-1], out=first[1:])
    # summed in the order np.bincount(kq, weights) takes them (the stable sort keeps it): the same float sums
    wk = np.bincount(np.cumsum(first) - 1, weights=w) if len(kq) else np.zeros(0)
    kk = kq[first]
    del kq, w, first
    v = kk % nL
    u = (kk // nL) % S
    rr = kk // (nL * S)
    d = np.abs(u - v)
    lead = (d % G == 1) | (d == 0)
    busyL, busyM = np.zeros((nr, nL)), np.zeros((nr, nL))
    np.maximum.at(busyL, (rr[lead], v[lead]), wk[lead])
    np.maximum.at(busyM, (rr[~lead], v[~lead]), wk[~lead])
    del kk, u, v, rr, d, lead, wk
    rows_lr = np.zeros((nr, nL))
    np.add.at(rows_lr, (rnd, P.lane), P.rows)
    frac = P.rows / np.maximum(rows_lr[rnd, P.lane], 1)
    shareL, shareM = busyL[rnd, P.lane] * frac, busyM[rnd, P.lane] * frac
    cl = np.arange(S)
    sa, sb = r.get("stagger", list(ss.CS3_STAGGER))
    off = sa * lay.gamma[cl] + sb * (lay.R - 1 - lay.rho[cl])
    gl = np.zeros(nL)
    gl[lay.lane] = lay.gamma
    ln_i = np.arange(nL, dtype=np.float64)
    tr = lay.h_red
    lane0 = sb * (lay.R - 1 - ln_i) + np.maximum(sa * (lay.C - 1) + tr * (lay.C - 1 - gl), tr * gl)
    offp = sa * lay.gamma.astype(np.float64)
    tot_c = np.bincount(P.cls, minlength=S)
    lastq = np.cumsum(tot_c) - 1
    has = tot_c > 0
    rho, gam, hm = lay.rho[cl].astype(np.float64), lay.gamma[cl].astype(np.float64), lay.h_mc
    e0 = hm * rho - sb * (lay.R - 1) - sa * gam
    e1 = hm * (lay.R - 1 - rho) - sa * gam
    finc = np.maximum(e0, e1) + lf.APP_FIX
    R = dict(name=r["name"], set="fit", n=P.n, ptr=P.dep_ptr, dq=P.dep_q, lastq=lastq[has], finc=finc[has],
             dlat=(P.dep_lat + ss.C_MAP * P.dep_app).astype(np.float64), dlat_d=P.dep_lat.astype(np.float32),
             lane=P.lane, rows=P.rows.astype(np.float64), loc=P.loc.astype(np.float64), order=P.order, cls=P.cls,
             rnd=rnd, nr=nr, S=S, app_own=app_own, shareL=shareL, shareM=shareM, off=off, offp=offp[P.cls],
             lane0=lane0, C=None, total=1, square=True, trim=float(r.get("trim", 0)))
    extra = dict(pieces=int(P.n), rounds=nr, local_edges=int(P.n_local), rows_piece_max=int(P.rows.max()),
                 loc_piece_max=int(P.loc.max()), deps=int(len(P.dep_q)))
    return R, extra


def sim_total(R, consts):
    """lane_fit.sim's total only (the per-lane field M is (S, rounds) and not needed here)."""
    T, _M = lf.sim(R, tuple(consts))
    return float(T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--sched", required=True)
    ap.add_argument("--chunk", type=int, required=True)
    ap.add_argument("--S", type=int, default=755)
    ap.add_argument("--build", default="sdk210bo")
    ap.add_argument("--check", action="store_true", help="also lane_fit._prep (dense), and compare")
    ap.add_argument("--bound", action="store_true")
    ap.add_argument("--bound-gb", type=float, default=6.0)
    ap.add_argument("--no-lane", action="store_true")
    ap.add_argument("--mem-gb", type=float, default=12.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--stagger", default=None, help="launch stagger a,b in cycles per PE column, row (default: the "
                    "host launch, 2.55,2.15). A build with --align / --go-start starts aligned: 0,0, as "
                    "lane_fit.py predict --stagger 0,0 in the sealed predictions")
    args = ap.parse_args()
    g.watchdog(args.mem_gb)
    p = g.prefix(args.name)
    A, cut = p + "_A.npz", p + "_cutoffs.npy"
    lf.BUILD = args.build
    consts = lf.BUILDS[args.build] + lf.CS3_AUX
    out = dict(name=args.name, sched=args.sched, chunk=args.chunk, build=args.build, consts=list(consts), S=args.S)
    r = dict(name="predict", A=A, cutoffs=cut, spec="filer:" + args.sched, layout=f"square:{args.S}",
             stagger=[float(x) for x in args.stagger.split(",")] if args.stagger else list(ss.CS3_STAGGER), hw=1,
             chunk=args.chunk, trim=0.0)
    out["stagger"] = r["stagger"]
    if args.S != 755:
        from dld_plan import default_G
        r["G"] = default_G(args.S)                 # lane_fit.predict keeps 27 (the S = 755 segment): no --check then
    sch = np.load(args.sched)
    nr = int(sch["rnd"].max()) + 1
    if not args.no_lane:
        t0 = time.perf_counter()
        R, extra = prep_sparse(r)
        T = sim_total(R, consts)
        out.update(extra, lane_T=T, lane_s=round(time.perf_counter() - t0, 1),
                   lane_ms_750MHz=T / 750e3, lane_per_round=T / nr)
        g.log(f"LANE_MODEL_T {T:.0f} ({args.build}; {extra['pieces']:,} pieces, {nr} rounds, "
              f"{T / nr:,.0f} cycles per round, {T / 750e3:.3f} ms at 750 MHz)")
        if args.check:
            dense_gb = nr * args.S * args.S * 8 / 2 ** 30
            if dense_gb > 4:
                out["check"] = f"lane_fit._prep needs a {dense_gb:.0f} GB table: not run"
            else:
                del R
                T2 = lf.predict(A, cut, "filer:" + args.sched, layout=f"square:{args.S}", chunk=args.chunk)
                out["check"] = dict(lane_fit_predict=float(T2), equal=bool(T2 == T))
            g.log(f"check against lane_fit.predict: {out['check']}")
    # P1 and the chain for every case (cheap); the whole bound tool when its piece tables fit
    N, height = ss.load(A, cut)
    pi = sch["pi"].astype(np.int64)
    chain, _, _ = bs.path_bound(N, height, pi, 0.0, 1.0)
    P1, _, info = bs.path_bound(N, height, pi, 1.0, 1.0, want_path=True)          # cs3 / physical: min(a, loc) = 1
    P1h, _, _ = bs.path_bound(N, height, pi, 1.0, 0.0)
    out.update(chain=int(round(chain)), P1_path=float(P1), P1_travel_only=float(P1h), P1_edges=info["edges"],
               P1_class_distance=info["class_distance"])
    g.log(f"P1 path {P1:,.0f} (chain {int(round(chain))} edges; travel alone {P1h:,.0f})")
    del N
    if args.bound:
        npieces = out.get("pieces")
        if npieces is None:
            lay = ss.make_layout(f"square:{args.S}")
            N, height = ss.load(A, cut)
            dst, src = ss.edges(N)
            npieces = ss.build_pieces(N, dst, src, pi, 2 * sch["rnd"].astype(np.int64), lay, args.chunk).n
            del N, dst, src
        est = npieces * args.S * 60 / 2 ** 30
        if est > args.bound_gb:
            out["bound"] = f"bound_study.piece_tables: {npieces:,} pieces x S dense tables ~{est:.0f} GB: not run"
            g.log(out["bound"])
        else:
            js = f"{p}_S{args.S}{args.tag}_bound.json"
            cmd = [sys.executable, os.path.join(g.DLD, "bound_study.py"), "--file", A, "--cutoffs", cut, "--schedule",
                   args.sched, "--S", str(args.S), "--chunk", str(args.chunk), "--modes", "solve", "--floors",
                   "cs3:a=15:p=6,physical", "--json", js, "--tag", args.name]
            pr = subprocess.run(cmd, capture_output=True, text=True)
            if pr.returncode != 0:
                out["bound"] = "bound_study.py failed: " + (pr.stderr.strip().splitlines() or ["?"])[-1]
            else:
                b = json.load(open(js))
                out["bound"] = {s: {k: b["sets"][s]["modes"]["solve"][k] for k in
                                    ("P", "P1", "P2", "P3", "U", "U_diag", "U_stream", "U_main", "U_depth", "U_dist",
                                     "M_work", "M_depth", "P2_stream", "P2_main")} for s in b["sets"]}
                for s, v in out["bound"].items():
                    g.log(f"BOUND {s}: P {v['P']:,.0f} (P1 {v['P1']:,.0f}, P2 {v['P2']:,.0f}, P3 {v['P3']:,.0f}), "
                          f"U {v['U']:,.0f}")
    out["peak_rss_gb"] = round(g.rss_gb(), 2)
    with open(f"{p}_S{args.S}{args.tag}_model.json", "w") as f:
        json.dump(out, f, indent=1, default=float)
    print("MODEL," + json.dumps(out, default=float))


if __name__ == "__main__":
    main()
