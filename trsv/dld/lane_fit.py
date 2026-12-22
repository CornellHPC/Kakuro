#!/usr/bin/env python3
"""lane_fit.py — fit the lane model on every lane and round of chip runs, not on their totals.

    DATA=<dir with the matrices> SCHED=<dir with place_*.npz> LOGS=<dir with the run logs> \\
        python3 lane_fit.py fit|check lane_fit_runs.json [L0 c_thr o_thr c_lat o_lat t_start c_app [c_aux l_aux o_aux]]
                            [--no-app] [--free 7,8,9] [--jobs 4]    (LF_CACHE=<dir>: keep the prepared runs)
    python3 lane_fit.py predict <A.npz> <cutoffs.npy> <schedule.npz | tail> [--layout square:755] [--stagger a,b]
                            [--chunk 1024] [--trim 656] [--build sdk210|sdk210bo|sdk14]   (the frozen constants: CS3_SQUARE_210
                            for SDK 2.10 builds, the default; CS3_SQUARE for legacy SDK 1.4.0 builds, only when named)

Why. model_refit.py fits three constants (L0, o, cs) to the totals of runs. The per-lane fields (run_dld_test.py prints
ROUNDS_ROOT: the end of every round on the root of every class; root_cmp.py compares one run) show that a total hides
errors that cancel on the matrices of the fit set and do not cancel on denser ones: on every run the model is
  about 1.1k cycles early at the end of round 0 (0.66k of it the clears a --trim build saves),
  too slow in the fat rounds (a lane that streams piece after piece), by 0.3 to 1.3 cycles per row,
  too fast in the rounds after them (100 to 1,500 rows per class, nonzeros still arriving),
  slightly too slow in the thin rounds.
The model has one rate for a row piece (c_lane = 4.08 per row + o). That rate is not a stream rate: the streams of a
busy lane cost 3.08 per row (three streams on one PE; opbench 3.16) and the rest is the apply work of the lane's
busiest PE, which the one rate holds as a constant per row. This tool charges that work where it occurs, and keeps
the time between two pieces that follow each other (cycle time) apart from the time a single piece needs once its
inputs are there (latency). The apply term is what matters: fitted without it (--no-app) the two rates come back
to the one-rate model. The form:

    done(p) = max( ready(p) + c_lat * rows + o_lat ,                        the piece waited for an input (latency)
                   done(previous piece of the lane) + o_thr + cycle(p) )    the lane was busy          (cycle time)
    cycle(p) = max( c_thr * rows + c_app * A_lead(p) ,                      a segment leader or the diagonal
                    (c_thr - 1.04) * rows + c_app * A_other(p) )            any other class PE of the lane

ready(p) as in sched_study.simulate (multicast, distance, apply of the binding input, + L0).
The cycle time is the compute of the lane's busiest PE: its streams (a leader or the diagonal of the square runs three,
every other class PE two: one stream less is 1.04 cycles per row, CS-3 opbench 3.16 against 2.12) plus the column
pieces it applies meanwhile. A_lead / A_other: the apply cycles (C_MAP per nonzero + 257 per piece) of the round's
column pieces on the busiest leader / the busiest other class PE of the lane, shared over the lane's pieces of that
round by rows; c_app scales them (an apply beside running streams is slower than alone; --no-app: left out). This is
what makes a denser matrix slower in the fat rounds. The auxiliary layouts have no three-stream PE: only the second
line applies to them. With the square's constants unchanged that line is too slow for them (CS-3: 5 to 11 % on two
runs) and the old rule (both rates times 2/3) too fast (14 %), so they have constants of their own, fitted with
everything else frozen (--free 7,8,9): c_aux per row and o_aux per piece in the cycle time, l_aux per row in the
latency. (Two rates alone, fitted on the two chr21 runs, left chr1 8 % low: its lanes have ten times the pieces.)
t_start: cycles before the first piece of any lane can start (clears and set-up of a solve; a --trim build and the
auxiliary kernels do not clear, "trim" in the run list takes that off).
The model's end of a round on a root is what the kernel stamps: reduce done + local solve + 128 + the root's own
apply of the piece (257 + c_app * C_MAP per nonzero, when it has nonzeros on the diagonal PE).

The json: {"runs": [{"name", "A", "cutoffs", "spec", "layout", "stagger": [a, b], "log", "set": "fit" | "test",
                     "chunk", "trim": cycles a --trim build saves at the start, "hw": chip total for a run without a
                     per-lane dump (then only its total is compared)}]}
with $DATA, $SCHED, $LOGS, $WORK in the paths. Objective: over the fit runs, the mean over lanes and rounds of
|chip - model| at the end of the round on the lane's root, relative to the run's total (a drift in any round counts;
errors cannot cancel). The totals are not in the objective: they are a check. o_thr is fixed at 0 (three starts gave
99, 0 and 4: not identified, and consecutive pieces of a lane overlap their fixed work). Nelder-Mead, three starts.
Prints, for the constants in use and the fitted ones, per run: total model / chip and the median residual per round.
"""
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
import sched_study as ss                                            # noqa: E402
from root_cmp import read_log                                       # noqa: E402

C_OUT, C_LOC = 1.1, 20.0
# Frozen (CS-3). Square: fitted on the per-lane fields of four placements (chr21 fill 8 and 128, chr1
# fill 8 and 32) and the totals of the two chunk-256 runs of chr21 (they tell the per-piece part of the cycle time
# from the per-row part), with the finish term in the total. (L0, c_thr, o_thr, c_lat, o_lat, t_start, c_app)
# The first frozen set, without the finish term, was (97.0115, 3.0768, 607.3873, 4.2211, 783.3506, 0, 1.1995): the
# three earlier predictions were made with it.
CS3_SQUARE = (43.6449, 3.1799, 511.3539, 4.2440, 832.9403, 0.0, 1.1987)
# The same kernel built by the appliance's compiler (SDK 2.10) runs 2 to 6 % faster than the SDK 1.4.0 builds the set
# above was fitted on: the per-piece part of the cycle time and the apply factor are smaller, the per-element rates
# are not (opbench). Frozen: five constants (L0 kept) fitted on the per-lane fields of four
# appliance runs (chr21 fill 8 at CHUNK 1024 and 256, chr1 fill 32 at window scales 2 and 4; three starts, one
# optimum). Eighteen other square appliance runs (with chr3 and chr4: -1.5 %, -0.1 %): within 5.6 %, mean 1.8 %.
# The first sixteen: totals within 5.6 %, mean 2.0 % (twelve on schedules no fit had
# seen: chr1 fills 32 and 64 at both windows, collapsed, aligned start; chr2 fills 8 and 64; chr21 fills 32 and 128
# collapsed; four fit-run schedules at another piece size or start: within 4.1 %). Four of the sixteen were written
# down before their run: -1.4 %, -1.8 %, +3.7 %, +5.6 %. The set above on appliance runs: 3.9 to 8.5 % high.
CS3_SQUARE_210 = (43.6449, 3.3060, 314.3321, 3.8489, 901.5409, 0.0, 0.9465)
# The byte-offset kernel (the final square kernel; SDK 2.10). Frozen: five constants (L0 kept)
# fitted on the per-lane fields of four runs of that kernel with a dump (chr21 fill 8 at CHUNK 1024 and 256, chr1 fill
# 32 at window scales 2 and 4: the schedules of the sdk210 fit; three starts, one optimum, objective 0.0383;
# twin/frozen/consts_fit5.txt). The apply unit stays 16.08: the factor 0.5186
# holds the cheaper apply (15 per nonzero, and less beside a stream). Sixteen no-log 400k builds, none in the fit:
# totals mean |err| 2.57 %, largest 5.62 %, the model low on 15 (dense placed builds at fill 128, chr9 / chr11 / chr5,
# 5 % low; an 8-run fit that holds two of them leaves them there). This is the set of every prediction of the final
# kernel (--build sdk210bo, or --consts with these numbers). NOT the default: the schedules of the sealed sets were
# chosen with sdk210 (dld_autofill.py --build sdk210), and redone with this set they gain < 1 %.
CS3_SQUARE_210_BO = (43.6449, 3.5602, 429.4761, 3.5866, 911.1802, 0.0, 0.5186)
BUILDS = {"sdk14": CS3_SQUARE, "sdk210": CS3_SQUARE_210, "sdk210bo": CS3_SQUARE_210_BO}


def default_build(env=None):
    """The build path predict() models when none is named: $LF_BUILD if set, otherwise SDK 2.10 (sdk210).
    Every build is SDK 2.10 (appliance 2.10.0 or the usernode 2.10.1 container: one compiler line).
    Earlier a shell with $CSLC set got the SDK 1.4.0 constants; the usernode's 2.10.1 wrappers set $CSLC too, so
    such shells were scored with the wrong set. sdk14 stays for reproducing old numbers and must be named."""
    env = os.environ if env is None else env
    return env.get("LF_BUILD") or "sdk210"


BUILD = default_build()                               # sdk210 (default) | sdk14 (legacy); --build / $LF_BUILD
# What an auxiliary lane's latency per row is below the square's: one stream (1.04) on both build paths.
# Appliance builds: the first auxiliary run (chr1 fill 64 collapsed, auxiliary rows, window 4) came in
# 9.9 % above the derived rule and 2.8 % above it with the 1.04 left on; chr21 on auxiliary rows was then predicted
# with both forms before it ran: 59,305 (derived) and 63,927 (1.04 left on); chip 59,301. The derived rule stays;
# the chr1 run is what AUX_APP below was fitted on.
AUX_LAT_DROP = {"sdk14": 1.04, "sdk210": 1.04, "sdk210bo": 1.04}   # sdk210bo: sdk210's (no auxiliary run of that kernel)
# The apply factor of an auxiliary lane (its binding PE runs two streams and the applies), 0 = the square's.
# Appliance builds: 1.299, fitted on the per-lane fields of the 17 auxiliary-rows runs on that build path together
# (twelve genomes, fills 8 to 128, collapsed and not; 783 / 810 / 864 PE rows): totals mean |err| 4.0 %,
# max 8.0 %, the model low on 14 of 17 (with the square's 0.947 far lower still). History: 1.414 from the first chr1
# run alone, 1.233 from five runs of three genomes (the value behind every prediction written before this fit;
# with it the 17 totals are 4.6 % / 8.9 %). Four constants of their own for auxiliary lanes (cycle and
# latency per row, fixed part, apply: --free 7,8,9,12) fit 3.3 % / 6.9 % but come out different on each half of the
# genomes (latency 3.1 / 4.5 per row, apply 1.25 / 0.82) and are no better on the held-out half (3.2 % / 11.1 %
# against 3.7 % / 7.0 %; 5.1 % / 8.1 % against 5.6 % / 8.9 %): not adopted.
# SDK 1.4.0 builds keep the square's factor (eight runs within 5.2 %; the one dense auxiliary run on that path,
# 123,416, is 7.6 % above it).
AUX_APP = {"sdk14": 0.0, "sdk210": 1.299, "sdk210bo": 1.299}       # sdk210bo: not refitted (square builds only)
# Auxiliary layouts: no constant fitted except AUX_APP above. Theirs are the square's with one stream less (sim()): cycle time
# c_thr - 1.04 per row + 2/3 o_thr per piece, latency c_lat - 1.04 per row. On the eight aux runs with a per-lane
# dump (four on auxiliary rows, four on auxiliary columns; chr21 and chr1, fills 8 and 32, a tail) the total is
# within 5.2 % (mean 3.0 %); three constants fitted on seven and scored on the eighth do no better (mean 3.0 %,
# largest 5.7 %); the one-rate model with the 2/3 rule: mean 5.2 %, largest 16.9 %. One choice was made on those
# eight runs, the factor 2/3 on the per-piece part (0 gives a largest error of 10.1 %, 1 gives 5.9 %): the eight
# numbers are not predictions.
CS3_AUX = ()
S_EXTRA = 1.04        # one stream more or less on a PE, cycles per row (CS-3 opbench: 3.16 for three, 2.12 for two)
ROOT_FIX, APP_FIX = 128.0, 257.0   # event log: reduce done -> multicast issued; fixed part of an apply
# Which lane piece a column piece's apply is charged to ($LF_APPLY):
#   round a round's applies on the lane's busiest PE, shared over the lane's pieces of that round by rows. (default)
#   lag1  the lane piece that streams when the column piece arrives: piece k of n of class x in round r goes to the
#         lane's piece after position k / n of its own round r, the last pieces of a round to the lane's first piece
#         of its next round; the busiest PE is then taken per lane piece.
#   lag0  the lane piece at the same position of the same round.
# lag1 and lag0 were tried because the residuals of "round" are negative in the fat rounds and positive after them,
# as if the applies were charged a piece too early. Refitted on the same runs, lag1 is worse per lane and round
# (1.23 % of the total against 0.75 %) and wants an apply factor below 1: kept so that it can be repeated.
APPLY_RULE = os.environ.get("LF_APPLY", "round")
FINISH = os.environ.get("LF_FINISH", "1") == "1"   # the total includes the last multicast's way to the far PE + its apply
NOAPP = "--no-app" in sys.argv


def _popopt(name, default):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


FREE = _popopt("--free", None)
JOBS = int(_popopt("--jobs", 4))
ARGV = [a for a in sys.argv if a != "--no-app"]
t00 = time.perf_counter()


def log(m):
    print(f"[{time.perf_counter() - t00:6.1f}s] {m}", flush=True)


def prep(r):
    """One run, prepared (pieces, apply work per lane and round, the chip's field); kept in $LF_CACHE if set."""
    import hashlib
    import pickle
    cdir = os.environ.get("LF_CACHE")
    key = lambda v: os.path.join(cdir, hashlib.md5((json.dumps(r, sort_keys=True) + f"|{v}|" + APPLY_RULE).encode()).hexdigest() + ".pkl")
    cf = key("v4") if cdir else None
    # v4 keeps the distance part of the input latency apart (dlat_d); a v3 file serves when that is not asked for
    for c in ((cf, key("v3")) if cdir else ()):
        if os.path.exists(c) and (c == cf or os.environ.get("LF_NEED_DIST") != "1"):
            with open(c, "rb") as f:
                return pickle.load(f)
    R = _prep(r)
    if cf:
        os.makedirs(cdir, exist_ok=True)
        with open(cf, "wb") as f:
            pickle.dump(R, f, protocol=4)
    return R


def _prep(r):
    # 16.08 is the apply unit BOTH frozen sets were fitted with (the sdk210 fit too: its c_app 0.9465 holds the 2.10
    # compiler's slower @map, opbench 18.08). Not the opbench rate of the build: do not change it without a refit.
    ss.C_MAP = float(os.environ.get("LF_CMAP", 16.08))   # LF_CMAP: what-if for the apply cost per nonzero
    N, height = ss.load(r["A"], r["cutoffs"])
    NT = N.T.tocsr()
    dst, src = ss.edges(N)
    lay = ss.make_layout(r.get("layout", "square:755"))
    pi, g, _r, info, fch = ss.schedule(N, NT, height, lay, r["spec"])
    P = ss.build_pieces(N, dst, src, pi, g, lay, int(r.get("chunk", 1024)), fch)
    piece = P.piece_of_row
    pd, ps = piece[dst], piece[src]
    nl = pd != ps
    own = (P.cls[pd] == P.cls[ps]) & nl
    app_own = np.bincount(ps[own], minlength=P.n).astype(np.float64)
    rnd = (P.grp // 2).astype(np.int64)
    nr = int(rnd.max()) + 1
    S, nL = lay.n_classes, lay.n_lanes
    square = lay.name.startswith("square")
    G = int(r.get("G", 27))
    key = ps[nl].astype(np.int64) * nL + P.lane[pd[nl]]         # (producer piece, lane) of every nonzero
    del pd, ps, nl, own
    if APPLY_RULE == "round":
        # a round's applies on the lane's busiest PE, shared over the lane's pieces of that round by rows.
        # PE (column class u, lane v) applies the pieces of class u: work[r, u, v] = cycles of the round-r pieces
        # of class u on lane v (C_MAP per nonzero + 257 per piece that puts a nonzero there).
        pk, pc = np.unique(key, return_counts=True)
        kq = (rnd[pk // nL] * S + P.cls[pk // nL]) * nL + pk % nL
        work = np.bincount(kq, weights=ss.C_MAP * pc + APP_FIX, minlength=nr * S * nL).reshape(nr, S, nL)
        del pk, pc, kq, key
        busyL, busyM = np.zeros((nr, nL)), np.zeros((nr, nL))
        for v in range(nL):
            if square:
                d = np.abs(np.arange(S) - v)
                lead = (d % G == 1) | (d == 0)                   # segment leaders (d = 1 mod G) and the diagonal
                busyL[:, v] = work[:, lead, v].max(axis=1)
                busyM[:, v] = work[:, ~lead, v].max(axis=1)
            else:
                busyM[:, v] = work[:, :, v].max(axis=1)          # no three-stream PE: every class PE of the lane
        del work
        rows_lr = np.zeros((nr, nL))
        np.add.at(rows_lr, (rnd, P.lane), P.rows)
        frac = P.rows / np.maximum(rows_lr[rnd, P.lane], 1)      # per piece, by rows
        shareL, shareM = busyL[rnd, P.lane] * frac, busyM[rnd, P.lane] * frac
    else:
        # every (column piece q, lane v) apply goes to ONE lane piece: the one that streams when q arrives.
        lag = 1 if APPLY_RULE == "lag1" else 0
        assert (np.diff(P.cls) >= 0).all() and (lay.lane[np.arange(S)] == np.arange(S)).all(), \
            "pieces are expected class by class, and lane = class"
        akey, acnt = np.unique(key, return_counts=True)
        del key
        q, v = akey // nL, akey % nL
        W = ss.C_MAP * acnt + APP_FIX
        tot = np.bincount(P.cls, minlength=S)                    # pieces of a class: contiguous, in (round, t) order
        fpc = np.r_[0, np.cumsum(tot)][:-1]
        n_cr = np.zeros((S, nr), dtype=np.int64)
        np.add.at(n_cr, (P.cls, rnd), 1)
        cum = np.cumsum(n_cr, axis=1) - n_cr                     # pieces of the class in earlier rounds
        x, rq = P.cls[q], rnd[q]
        k = q - (fpc[x] + cum[x, rq])                            # position of q among its class's pieces of the round
        tl = cum[v, rq] + ((k + lag) * n_cr[v, rq]) // np.maximum(n_cr[x, rq], 1)
        ok = tl < tot[v]                                         # after the lane's last piece: only the finish sees it
        load = np.bincount((fpc[v[ok]] + tl[ok]) * S + x[ok], weights=W[ok], minlength=P.n * S).reshape(P.n, S)
        del akey, acnt, q, v, W, x, rq, k, tl, ok
        if square:
            d = np.abs(np.arange(S)[None, :] - P.lane[:, None].astype(np.int64))
            lead = (d % G == 1) | (d == 0)
            del d
            shareL = np.where(lead, load, 0.0).max(axis=1)
            shareM = np.where(lead, 0.0, load).max(axis=1)
            del lead
        else:
            shareL, shareM = np.zeros(P.n), load.max(axis=1)
        del load
    cl = np.arange(S)
    sa, sb = r.get("stagger", list(ss.CS3_STAGGER))
    turned = bool(getattr(lay, "turned", False))
    off = (sa * lay.lane[cl] + sb * (lay.C - 1 - lay.gamma[cl])) if turned else (sa * lay.gamma[cl] + sb * (lay.R - 1 - lay.rho[cl]))
    if r.get("log"):
        C, total = read_log(r["log"], S)
    else:
        C, total = None, int(r["hw"])                           # a run without the per-lane dump: its total only
    gl = np.zeros(nL)
    gl[lay.lane] = lay.gamma
    ln_i = np.arange(nL, dtype=np.float64)
    tr = lay.h_red
    if turned:
        lane0 = sa * ln_i + np.maximum(sb * (lay.C - 1) + tr * gl, tr * (lay.C - 1 - gl))
        offp = sb * (lay.C - 1 - lay.gamma.astype(np.float64))
    else:
        lane0 = sb * (lay.R - 1 - ln_i) + np.maximum(sa * (lay.C - 1) + tr * (lay.C - 1 - gl), tr * gl)
        offp = sa * lay.gamma.astype(np.float64)
    # The finish. The chip's total is the last PE's finish on its own clock. The last piece of class c travels its
    # column at h_mc per PE and is applied; the PE that reads the largest time is at one end of the column (the
    # far end, or the end that was launched first). Its clock started at its own launch.
    tot_c = np.bincount(P.cls, minlength=S)
    lastq = np.cumsum(tot_c) - 1                                 # last piece of each class (pieces are class by class)
    has = tot_c > 0
    rho, gam, hm = lay.rho[cl].astype(np.float64), lay.gamma[cl].astype(np.float64), lay.h_mc
    if turned:      # the column of class c crosses the lanes at position gamma_c; PE (lane l, pos) launched at sa l + sb (C-1-pos)
        e0 = hm * rho - sb * (lay.C - 1 - gam)
        e1 = hm * (nL - 1 - rho) - sa * (nL - 1) - sb * (lay.C - 1 - gam)
    else:           # PE (column gamma_c, PE row y) launched at sa gamma_c + sb (R - 1 - y)
        e0 = hm * rho - sb * (lay.R - 1) - sa * gam
        e1 = hm * (lay.R - 1 - rho) - sa * gam
    finc = np.maximum(e0, e1) + APP_FIX
    return dict(name=r["name"], set=r.get("set", "fit"), n=P.n, ptr=P.dep_ptr, dq=P.dep_q, lastq=lastq[has], finc=finc[has],
                dlat=(P.dep_lat + ss.C_MAP * P.dep_app).astype(np.float64), dlat_d=P.dep_lat.astype(np.float32),
                lane=P.lane, rows=P.rows.astype(np.float64),
                loc=P.loc.astype(np.float64), order=P.order, cls=P.cls, rnd=rnd, nr=nr, S=S, app_own=app_own,
                shareL=shareL, shareM=shareM, off=off, offp=offp[P.cls], lane0=lane0, C=C, total=total,
                square=square, trim=float(r.get("trim", 0)))


def sim(R, x):
    L0, c_thr, o_thr, c_lat, o_lat, t_start, c_app = x[:7]
    square = R["square"]
    c_mem = c_thr - S_EXTRA
    if not square:
        if len(x) > 8 and x[7] > 0:
            c_mem, c_lat = x[7], x[8]                            # explicit auxiliary constants (--free 7,8,9)
            if len(x) > 9:
                o_thr = x[9]
        else:
            # derived: every PE of an auxiliary lane runs two streams where the square's leaders run three, so
            # one stream less per row in the cycle time AND in the latency, and two stream operations per piece
            # instead of three in the fixed part
            c_lat = c_lat - AUX_LAT_DROP[BUILD]
            o_thr = o_thr * 2.0 / 3.0
    t0 = max(t_start - R["trim"], 0.0)
    lane_free = R["lane0"] + t0
    first = np.ones(len(lane_free), dtype=bool)
    ptr, dq, dlat, lane, rows = R["ptr"], R["dq"], R["dlat"], R["lane"], R["rows"]
    c_dist = x[11] if len(x) > 11 and x[11] > 0 else 1.0        # factor on the distance part of the input latency
    if c_dist != 1.0:
        assert "dlat_d" in R, "this run was prepared before the distance part was kept apart: LF_NEED_DIST=1"
        dlat = dlat + (c_dist - 1.0) * R["dlat_d"]
    cycL = c_thr * rows + c_app * R["shareL"]                    # a leader or the diagonal sets the pace
    # auxiliary lanes: the binding PE runs two streams and the applies; its apply factor may differ from the one
    # fitted on the square, where a three-stream PE binds (constant 12; 0 = the square's)
    c_app_m = c_app
    if not square:
        if len(x) > 12 and x[12] > 0:
            c_app_m = x[12]
        elif AUX_APP[BUILD] > 0:
            c_app_m = AUX_APP[BUILD]
    cycM = c_mem * rows + c_app_m * R["shareM"]                  # another class PE does
    cyc = np.maximum(cycL, cycM) if square else cycM
    avail = np.zeros(R["n"])
    fin = np.zeros(R["n"])
    c_out = x[10] if len(x) > 10 and x[10] > 0 else C_OUT
    out = C_LOC * R["loc"] + c_out * rows
    for p in R["order"]:
        a, b = ptr[p], ptr[p + 1]
        ln = lane[p]
        lf = lane_free[ln]
        n = rows[p]
        ready = (avail[dq[a:b]] + dlat[a:b]).max() + L0 if b > a else -1.0
        if first[ln]:                                            # the lane's first piece: nothing is in flight yet
            first[ln] = False
            done = (ready if ready > lf else lf) + c_lat * n + o_lat
        else:
            t1 = ready + c_lat * n + o_lat
            t2 = lf + o_thr + cyc[p]
            done = t1 if t1 > t2 else t2
        lane_free[ln] = done
        fin[p] = done
        avail[p] = done + out[p]
    T = float((avail - R["offp"]).max())
    if FINISH:
        T = max(T, float((avail[R["lastq"]] + R["finc"]).max()))        # (the finish keeps the measured hop: c_dist is
                                                                        #  about a piece's inputs, not the multicast)
    M = np.full((R["S"], R["nr"]), -np.inf)
    ao = R["app_own"]
    np.maximum.at(M, (R["cls"], R["rnd"]), fin + C_LOC * R["loc"] + ROOT_FIX
                  + np.where(ao > 0, APP_FIX + max(c_app, 1.0) * ss.C_MAP * ao, 0.0))
    M[~np.isfinite(M)] = np.nan
    return T, M - R["off"][:, None]


def predict(A, cutoffs, spec, layout="square:755", stagger=None, chunk=1024, trim=0.0, const=None):
    """Model time of one solve with the frozen constants: spec is a schedule file or a sched_study spec (tail, ...)."""
    r = dict(name="predict", A=A, cutoffs=cutoffs, spec=spec if (spec == "tail" or ":" in spec) else "file:" + spec,
             layout=layout, stagger=list(stagger if stagger is not None else ss.CS3_STAGGER), hw=1, chunk=int(chunk),
             trim=float(trim))
    R = _prep(r)
    if const is not None and len(const) and isinstance(const[0], (list, tuple)):
        return [sim(R, tuple(c))[0] for c in const]              # several constant sets on one preparation
    T, _M = sim(R, tuple(const) if const is not None else BUILDS[BUILD] + CS3_AUX)
    return T


RUNS = None


def _one(a):
    i, x = a
    R = RUNS[i]
    T, M = sim(R, x)
    if R["C"] is None:
        return T, 0.0, np.zeros(0)
    n = min(M.shape[1], R["C"].shape[1])
    res = R["C"][:, :n] - M[:, :n]
    ok = np.isfinite(res)
    return T, float(np.abs(res[ok]).mean()), np.array([np.nanmedian(res[:, k]) if ok[:, k].any() else np.nan for k in range(n)])


def main():
    if ARGV[1] == "predict":
        lay = _popopt("--layout", "square:755")
        st = _popopt("--stagger", None)
        global BUILD
        BUILD = _popopt("--build", BUILD)       # sdk210 (default) | sdk210bo (the byte-offset kernel's fit) | sdk14 (legacy)
        assert BUILD in BUILDS, f"--build {BUILD}: one of {sorted(BUILDS)}"
        cs = _popopt("--consts", None)          # "a,b,c,d,e,f,g;a,b,...": other constant sets
        consts = [[float(v) for v in c.split(",")] for c in cs.split(";")] if cs else None
        T = predict(sys.argv[2], sys.argv[3], sys.argv[4], layout=lay, chunk=int(_popopt("--chunk", 1024)),
                    stagger=[float(v) for v in st.split(",")] if st else None, trim=float(_popopt("--trim", 0)),
                    const=consts)
        if consts:
            for c, t in zip(cs.split(";"), T):
                print(f"LANE_MODEL_T {t:.0f} consts {c}")
        else:
            print(f"LANE_MODEL_T {T:.0f} exact {T!r}")
        return
    mode, cfg = ARGV[1], json.loads(os.path.expandvars(open(ARGV[2]).read()))
    ss.C_MAP = float(os.environ.get("LF_CMAP", 16.08))   # LF_CMAP: what-if for the apply cost per nonzero
    global RUNS
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(len(cfg["runs"]), JOBS)) as pp:      # the big matrices: a few at a time
        RUNS = pp.map(prep, cfg["runs"], chunksize=1)
    for R in RUNS:
        log(f"{R['name']:28s} pieces {R['n']:7,d} rounds {R['nr']} chip {R['total']:,}")
    pool = mp.get_context("fork").Pool(min(len(RUNS), 12))
    fit_idx = [i for i, R in enumerate(RUNS) if R["set"] == "fit"]
    if os.environ.get("LF_FIT_ALL") == "1":                      # fit every run of the list (the cache keys hold "set")
        fit_idx = list(range(len(RUNS)))

    def table(x, label):
        print(f"\n{label}: L0 {x[0]:.1f}  cycle time {x[1]:.3f} per row + {x[2]:.0f}  latency {x[3]:.3f} per row + {x[4]:.0f}  "
              f"start {x[5]:.0f}  apply at the busiest PE x {x[6]:.2f}"
              + (f"  auxiliary layouts: cycle {x[7]:.3f} per row + {x[9] if len(x) > 9 else 0:.0f}, latency {x[8]:.3f} per row"
                 if len(x) > 8 and x[7] > 0 else "")
              + (f"  multicast {x[10]:.3f} per row" if len(x) > 10 and x[10] > 0 else "")
              + (f"  distance x {x[11]:.3f}" if len(x) > 11 and x[11] > 0 else "")
              + (f"  apply on auxiliary lanes x {x[12]:.3f}" if len(x) > 12 and x[12] > 0 else ""))
        out = pool.map(_one, [(i, tuple(x)) for i in range(len(RUNS))])
        print(f"  {'run':28s} {'set':5s} {'chip':>9s} {'model':>9s} {'model/chip':>10s} {'mean |resid|':>12s}   median residual chip - model at the end of each round")
        errs = {"fit": [], "test": []}
        for R, (T, mr, med) in zip(RUNS, out):
            errs[R["set"]].append((T / R["total"] - 1, mr / R["total"] if R["C"] is not None else np.nan))
            print(f"  {R['name']:28s} {R['set']:5s} {R['total']:9,d} {T:9,.0f} {T / R['total']:10.3f} {mr:12,.0f}   "
                  + " ".join(f"{m:+.0f}" for m in med[:14]))
        for k_, v in errs.items():
            if v:
                v = np.abs(np.array(v))
                print(f"  {k_}: total mean |err| {100 * v[:, 0].mean():.1f} %, max {100 * v[:, 0].max():.1f} %; per lane and round "
                      f"mean |resid| {100 * np.nanmean(v[:, 1]) if np.isfinite(v[:, 1]).any() else float('nan'):.2f} % of the total  ({len(v)} runs)")
        sys.stdout.flush()

    OLD = (1.1, 4.076, 883.4, 4.076, 883.4, 0.0, 0.0)            # the model in use (one rate), in this form
    table(OLD, "constants in use (one rate for a piece)")
    x_given = tuple(float(v) for v in ARGV[3:]) if len(ARGV) >= 10 else None
    if x_given:
        table(x_given, "given constants")
    if mode in ("eval", "check"):
        return
    from scipy.optimize import minimize
    # o_thr (index 2) and t_start (index 5) stay at their given values: the fit cannot tell o_thr from nothing, nor
    # t_start from the fixed part of the first piece (three starts: 317 / 304 / 3,939 and 0 / 801)
    free = [int(v) for v in FREE.split(",")] if FREE else [0, 1, 3, 4] + ([] if NOAPP else [6])

    def full(z):
        x = list((1.1, 4.076, 0.0, 4.076, 883.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0) if x_given is None else x_given)
        while len(x) < 13:
            x.append(0.0)
        for j, i in enumerate(free):
            x[i] = abs(z[j])
        if NOAPP:
            x[6] = 0.0
        return tuple(x)

    def obj(z):
        x = full(z)
        out = pool.map(_one, [(i, x) for i in fit_idx])
        return sum((mr / RUNS[i]["total"] if RUNS[i]["C"] is not None else abs(np.log(T / RUNS[i]["total"])))
                   for i, (T, mr, _m) in zip(fit_idx, out))

    # three starts around the given constants (or the defaults): as given, the free ones x 0.7, x 1.4. A start at 0
    # would pin a constant there (the simplex gets no width in that direction), so a free constant given as 0 starts
    # at a small positive value instead.
    base = list((100, 3.3, 400, 4.3, 750, 0, 1.3, 2.6, 4.3, 300, 1.1, 1.0, 1.3) if x_given is None else x_given)
    while len(base) < 13:
        base.append((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.6, 4.3, 300.0, 1.1, 1.0, 1.3)[len(base)])
    best = None
    for f_ in (1.0, 0.7, 1.4):
        z0 = [(base[i] if base[i] > 0 else 50.0) * f_ for i in free]
        res = minimize(obj, z0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-5, maxiter=900))
        log(f"start {[round(v, 2) for v in z0]}: objective {res.fun:.4f} at {[round(abs(v), 3) for v in res.x]} ({res.nit} iterations)")
        if best is None or res.fun < best.fun:
            best = res
    x = full(best.x)
    print(f"\nobjective (per lane and round only): fitted {best.fun:.4f}")
    table(x, "fitted (cycle time and latency separate)")
    print("FIT," + ",".join(f"{v:.4f}" for v in x))


if __name__ == "__main__":
    main()
