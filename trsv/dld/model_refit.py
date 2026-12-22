#!/usr/bin/env python3
"""model_refit.py — fit or check the event model's kernel constants (L0, o, cs) against CS-3 runs that vary the
piece size, the rounds, the grid and the matrix; prints every residual. Fit set and test set are separate so a
matrix can be held out. This produced the defaults of dld_place.py (SDK 1.4.0 runs, --c1 r3_140
--cmap 16.08: 1.1, 883.4, 1.2900 with --skew 7.6) and later the SDK 2.10 set (--c1 r3_210, @map 18.08,
model_refit_runs_210.json).

    DATA=<dir with *_red8_A.npz> BUILDS=<dir with dld_S755_*/schedule.npz> SCHED=<dir with place_*.npz> \\
        python3 model_refit.py fit|eval model_refit_runs.json [L0 o cs] [--skew 7.6 [--fit-skew]] [--occ | --occ-multi] [--sq-path] [--bc 3.16] [--c1=r3_210] [--cmap 18.08] [--gate [--afix 257] | --block]

The json: {"matrices": {name: [A.npz, cutoffs.npy]},
           "runs": [{"name", "matrix", "S", "spec", "chunk", "hw", "set": "fit" | "test", "B": column buffers}]}
with $DATA, $BUILDS, $SCHED, $WORK, $LOGS in the paths. 'fit' builds every run's pieces once, fits on set == "fit" (Nelder-Mead on
the sum of |ln(model / chip)|, three starts) and prints all residuals for the old and the new constants; 'eval' only
evaluates the given constants.

Two extensions of the model that were tried against the chip and rejected (kept so the result can be repeated):
  --gate   a PE applies the pieces of its column one after the other and holds B of them, so the diagonal can
           multicast piece k of its class only when every PE of the column has applied piece k - B; a lane keeps two
           row buffers. Changes nothing with B = 2 and gives +1.8 % for B = 1 on the chr1 placement (chip: +6.1 %).
  --block  additionally, a row piece that would run during an apply on any PE of its row waits for it. 50-90 % too
           slow on chr21: false as stated (the stream ops run beside the apply).
"""
import json, sys, time
import numpy as np

import os

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
import sched_study as ss                                            # noqa: E402

OLD = (1.1, 883.4, 1.2900)   # the placer's SDK 1.4.0 set, the reference and first start of a fit
BLOCK = "--block" in sys.argv
GATE = "--gate" in sys.argv or BLOCK
FITSKEW = "--fit-skew" in sys.argv       # fit the launch skew as a fourth constant (start value: --skew)
ss.SQ_PATH = "--sq-path" in sys.argv     # the square's real reduce path instead of the linear rule (sched_study)
OCC_MULTI = "--occ-multi" in sys.argv    # the same, only on the pieces of a (PE row, round) with several pieces
OCC = "--occ" in sys.argv or OCC_MULTI   # apply work as occupancy (sched_study.occupancy, simulate(occ=))
ARGV = [a for a in sys.argv if a not in ("--gate", "--block", "--fit-skew", "--occ", "--occ-multi", "--sq-path")]


def _flag(name, default):
    """--name value, removed from ARGV."""
    if name in ARGV:
        i = ARGV.index(name)
        v = float(ARGV[i + 1])
        del ARGV[i:i + 2]
        return v
    return default


SKEW = _flag("--skew", 0.0)       # launch skew, cycles per PE row (sched_study.LAUNCH_SKEW; CS-3 event logs: 7.6)
_st = [a for a in sys.argv if a.startswith("--stagger=")]          # --stagger=a,b: the measured launch stagger
STAGGER = tuple(float(v) for v in _st[0].split("=")[1].split(",")) if _st else None
ARGV = [a for a in ARGV if not a.startswith("--stagger=")]
BCB = _flag("--bc", 0.0)          # cycles per row of a multicast beside the next reduce (sched_study.BC_BUSY); 0: off
AFIX = _flag("--afix", 0.0)       # --gate: fixed cycles of one apply (a received piece with nonzeros on the PE);
#                                   CS-3 event log: 16.4 cycles per nonzero + 257
_c1 = [a for a in sys.argv if a.startswith("--c1=")]
C1KEY = _c1[0].split("=")[1] if _c1 else "r3_210"   # --c1=KEY: opbench stream rate (sched_study.C1); SDK 2.10 default
ARGV = [a for a in ARGV if not a.startswith("--c1=")]
CMAP = _flag("--cmap", 18.08 if C1KEY == "r3_210" else 16.08)   # cycles per applied nonzero (opbench, per SDK)
t0 = time.perf_counter()


def log(m):
    print(f"[{time.perf_counter() - t0:6.1f}s] {m}", flush=True)


def app_table(P, lay, dst, src):
    """(producer piece, lane) pairs with nonzeros, sorted by piece: counts, lanes, and for every dependency of P the
    index of its (last needed piece, consumer lane) pair."""
    piece = P.piece_of_row
    pd, ps = piece[dst], piece[src]
    nl = pd != ps
    key = ps[nl].astype(np.int64) * lay.n_lanes + P.lane[pd[nl]]
    del pd, ps, nl
    akey, acnt = np.unique(key, return_counts=True)
    del key
    dep_p = np.repeat(np.arange(P.n), np.diff(P.dep_ptr))
    k = P.dep_q.astype(np.int64) * lay.n_lanes + P.lane[dep_p]
    ix = np.searchsorted(akey, k).astype(np.int32)
    assert (akey[ix] == k).all()
    red = (lay.h_red * np.abs(lay.gamma[P.cls[P.dep_q]] - lay.gamma[P.cls[dep_p]])).astype(np.float32)
    aq = akey // lay.n_lanes
    return dict(alane=(akey % lay.n_lanes).astype(np.int32), capp=(ss.C_MAP * acnt + AFIX).astype(np.float32),
                aptr=np.searchsorted(aq, np.arange(P.n + 1)), ix=ix, red=red)


def simulate_gate(P, lay, L0, o, c1, A, B=2, c_loc=20.0, c_out=1.1, cs=1.0):
    c_lane = c1 * lay.load * cs
    lane_free = ss.LAUNCH_SKEW * (lay.R - 1 - np.arange(lay.n_lanes, dtype=np.float64))
    lane_bc = np.zeros((lay.n_lanes, 2))             # multicast end of the last two pieces of each lane
    pe_free = np.zeros((lay.C, lay.n_lanes))
    gate = np.zeros((lay.C, B))                      # apply-complete time of the last B pieces of each column
    fin = np.zeros(len(A["capp"]))
    ptr, ix, red, aptr, alane, capp = P.dep_ptr, A["ix"], A["red"], A["aptr"], A["alane"], A["capp"]
    lane, rows, loc, cls = P.lane, P.rows, P.loc, P.cls
    gam, rho, h_mc = lay.gamma, lay.rho, lay.h_mc
    Tm = 0.0
    for p in P.order:
        a, b = ptr[p], ptr[p + 1]
        ready = (fin[ix[a:b]] + red[a:b]).max() + L0 if b > a else 0.0
        ln = lane[p]
        st = max(ready, lane_free[ln], lane_bc[ln, 0])
        done = st + c_lane * rows[p] + o
        lane_free[ln] = done
        col = gam[cls[p]]
        bend = max(done + c_loc * loc[p], gate[col, 0]) + c_out * rows[p]
        lane_bc[ln, 0] = lane_bc[ln, 1]
        lane_bc[ln, 1] = bend
        g = bend
        s, e = aptr[p], aptr[p + 1]
        if e > s:
            lv = alane[s:e]
            f = np.maximum(bend + h_mc * np.abs(rho[cls[p]] - lv), pe_free[col, lv]) + capp[s:e]
            fin[s:e] = f
            pe_free[col, lv] = f
            g = max(g, float(f.max()))
        if B > 1:
            gate[col, :-1] = gate[col, 1:]
        gate[col, -1] = g
        if g > Tm:
            Tm = g
    return Tm


def simulate_block(P, lay, L0, o, c1, A, B=2, c_loc=20.0, c_out=1.1, cs=1.0, iters=3):
    """simulate_gate plus: a PE cannot serve its row while it applies a column piece. A row piece of lane v that
    would run during an apply on any PE of row v starts when that apply ends. Applies of the previous round and of
    the same round (other classes; two passes per round) are considered. No constant beyond C_MAP."""
    c_lane = c1 * lay.load * cs
    nl = lay.n_lanes
    lane_free = np.zeros(nl)
    lane_bc = np.zeros((nl, 2))
    pe_free = np.zeros((lay.C, nl))
    gate = np.zeros((lay.C, B))
    fin = np.zeros(len(A["capp"]))
    ptr, ix, red, aptr, alane, capp = P.dep_ptr, A["ix"], A["red"], A["aptr"], A["alane"], A["capp"]
    lane, rows, loc, cls = P.lane, P.rows, P.loc, P.cls
    gam, rho, h_mc = lay.gamma, lay.rho, lay.h_mc
    order = P.order
    grp = P.grp[order]
    bounds = np.r_[0, np.flatnonzero(grp[1:] != grp[:-1]) + 1, len(order)]
    prevS = prevF = None
    Tm = 0.0
    for bi in range(len(bounds) - 1):
        idx = order[bounds[bi]:bounds[bi + 1]]
        n = len(idx)
        curS = curF = None
        save = (lane_free.copy(), lane_bc.copy(), pe_free.copy(), gate.copy())
        for pas in range(2):
            if pas == 1:
                lane_free, lane_bc, pe_free, gate = (x.copy() for x in save)
            S = np.zeros((nl, n))
            F = np.zeros((nl, n))
            Tr = 0.0
            for j, p in enumerate(idx):
                a, b = ptr[p], ptr[p + 1]
                ready = (fin[ix[a:b]] + red[a:b]).max() + L0 if b > a else 0.0
                ln = lane[p]
                st = max(ready, lane_free[ln], lane_bc[ln, 0])
                dur = c_lane * rows[p] + o
                for _ in range(iters):
                    lim = st + dur
                    m = 0.0
                    if prevF is not None:
                        f = prevF[ln]
                        k = (prevS[ln] < lim) & (f > st)
                        if k.any():
                            m = float(f[k].max())
                    if curF is not None:
                        f = curF[ln]
                        k = (curS[ln] < lim) & (f > st)
                        if k.any():
                            m = max(m, float(f[k].max()))
                    if m > st:
                        st = m
                    else:
                        break
                done = st + dur
                lane_free[ln] = done
                col = gam[cls[p]]
                bend = max(done + c_loc * loc[p], gate[col, 0]) + c_out * rows[p]
                lane_bc[ln, 0] = lane_bc[ln, 1]
                lane_bc[ln, 1] = bend
                g = bend
                s, e = aptr[p], aptr[p + 1]
                if e > s:
                    lv = alane[s:e]
                    st_a = np.maximum(bend + h_mc * np.abs(rho[cls[p]] - lv), pe_free[col, lv])
                    f = st_a + capp[s:e]
                    fin[s:e] = f
                    pe_free[col, lv] = f
                    S[lv, j] = st_a
                    F[lv, j] = f
                    g = max(g, float(f.max()))
                if B > 1:
                    gate[col, :-1] = gate[col, 1:]
                gate[col, -1] = g
                if g > Tr:
                    Tr = g
            curS, curF = S, F
        prevS, prevF = curS, curF
        if Tr > Tm:
            Tm = Tr
    return Tm


def slim(P):
    """Keep only what the models read."""
    for k in ("piece_of_row",):
        if hasattr(P, k):
            delattr(P, k)
    return P


RUNS, C1 = None, None


def _one(a):
    i, L0, o, cs, skew = a
    r, P, lay, A = RUNS[i]
    if BLOCK:
        return simulate_block(P, lay, L0, o, C1, A, B=int(r.get("B", 2)), cs=cs)
    if GATE:
        return simulate_gate(P, lay, L0, o, C1, A, B=int(r.get("B", 2)), cs=cs)
    return ss.simulate(P, lay, L0, o, C1, cs=cs, skew=skew, occ=A if OCC else None)


def main():
    mode, cfg = ARGV[1], json.loads(os.path.expandvars(open(ARGV[2]).read()))
    x_given = tuple(float(v) for v in ARGV[3:6]) if len(ARGV) >= 6 else None
    ss.C_MAP = CMAP
    ss.LAUNCH_SKEW = SKEW
    ss.LAUNCH_STAGGER = STAGGER
    if STAGGER:
        log(f"launch stagger {STAGGER[0]} cycles per PE column (east), {STAGGER[1]} per PE row (up): replaces the skew")
    ss.BC_BUSY = BCB if BCB > 0 else None
    log(f"launch skew {SKEW} cycles per PE row, {CMAP} cycles per applied nonzero, busy multicast {ss.BC_BUSY} per row")
    c1 = ss.C1[C1KEY]
    log(f"stream rate {C1KEY} ({3 * c1:.2f} per row on a leader), @map {CMAP}")
    runs = []
    for mname, (file, cut) in cfg["matrices"].items():
        mine = [r for r in cfg["runs"] if r["matrix"] == mname]
        if not mine:
            continue
        N, height = ss.load(file, cut)
        NT = N.T.tocsr()
        dst, src = ss.edges(N)
        log(f"{mname}: {N.shape[0]:,} rows, {N.nnz:,} nnz")
        cache, pcache = {}, {}
        for r in mine:
            lay = ss.make_layout(f"square:{r['S']}")
            key = (r["S"], r["spec"])
            if key not in cache:
                cache[key] = ss.schedule(N, NT, height, lay, r["spec"])
            pi, g, rr, info, fch = cache[key]
            pk = (r["S"], r["spec"], r["chunk"])
            if pk not in pcache:
                P = ss.build_pieces(N, dst, src, pi, g, lay, r["chunk"], fch)
                A = app_table(P, lay, dst, src) if GATE else (ss.occupancy(P, lay, dst, src, multi=OCC_MULTI) if OCC else None)
                pcache[pk] = (slim(P), lay, A)
            P, lay, A = pcache[pk]
            runs.append((r, P, lay, A))
            log(f"  {r['name']:34s} pieces {P.n:7,d} rounds {int(P.grp.max()) // 2 + 1}")
        del N, NT, dst, src, cache, pcache

    # the pieces are built; evaluate the runs in parallel in forked workers (they share the arrays copy-on-write)
    import multiprocessing as mp
    global RUNS, C1
    RUNS, C1 = runs, c1
    pool = mp.get_context("fork").Pool(min(len(runs), 10))

    def model_all(x, idx):
        sk = float(x[3]) if len(x) > 3 else (STAGGER if STAGGER else SKEW)
        return pool.map(_one, [(i, float(x[0]), float(x[1]), float(x[2]), sk) for i in idx])

    def table(x, label):
        print(f"\n{label}{' + column gate + apply blocks the row' if BLOCK else ' + column gate' if GATE else ''}: L0 {x[0]:.0f}  o {x[1]:.0f}  cs {x[2]:.3f}  "
              f"(c_lane {c1 * 3.0 * x[2]:.3f} per row)" + (f"  launch skew {x[3]:.2f} per PE row" if len(x) > 3 else ""))
        print(f"  {'run':34s} {'set':5s} {'chunk':>5s} {'B':>2s} {'chip':>9s} {'model':>9s} {'model/chip':>10s}")
        errs = {"fit": [], "test": []}
        Ts = model_all(x, range(len(runs)))
        for (r, P, lay, A), Tm in zip(runs, Ts):
            e = Tm / r["hw"] - 1
            errs[r.get("set", "fit")].append(e)
            print(f"  {r['name']:34s} {r.get('set', 'fit'):5s} {r['chunk']:5d} {int(r.get('B', 2)):2d} {r['hw']:9,.0f} "
                  f"{Tm:9,.0f} {Tm / r['hw']:10.3f}")
        for k, v in errs.items():
            if v:
                v = np.abs(np.array(v))
                print(f"  {k}: mean |err| {100 * v.mean():.1f} %, max {100 * v.max():.1f} %  ({len(v)} runs)")
        sys.stdout.flush()

    table(OLD, "old constants")
    if x_given:
        table(x_given, "given constants")
    if mode == "eval":
        return
    from scipy.optimize import minimize
    fit_idx = [i for i, run in enumerate(runs) if run[0].get("set", "fit") == "fit"]
    hw = np.array([runs[i][0]["hw"] for i in fit_idx])

    def obj(x):
        if x[0] < 0 or x[1] < 0 or x[2] < 0.3 or (len(x) > 3 and x[3] < 0):
            return 1e9
        return float(np.abs(np.log(np.array(model_all(x, fit_idx)) / hw)).sum())

    best = None
    starts = ((x_given or OLD), (600.0, 800.0, 1.3), (1000.0, 500.0, 1.4))
    if FITSKEW:                               # the skew as a fourth constant, from two different starts
        starts = (tuple(x_given or OLD) + (SKEW,), (300.0, 800.0, 1.3, 0.0), (100.0, 900.0, 1.25, 15.0))
    for x0 in starts:
        res = minimize(obj, np.array(x0), method="Nelder-Mead", options=dict(xatol=1.0, fatol=2e-4, maxiter=260 if FITSKEW else 160))
        log(f"start {x0}: -> L0 {res.x[0]:.0f} o {res.x[1]:.0f} cs {res.x[2]:.3f}" + (f" skew {res.x[3]:.2f}" if FITSKEW else "")
            + f"  objective {res.fun:.4f} ({res.nfev} evals)")
        if best is None or res.fun < best.fun:
            best = res
    table(tuple(best.x), "refit")
    print(f"\nREFIT {best.x[0]:.1f} {best.x[1]:.1f} {best.x[2]:.4f}" + (f" skew {best.x[3]:.2f}" if FITSKEW else ""))


if __name__ == "__main__":
    main()
