#!/usr/bin/env python3
"""twin.py — the word-level twin of the DLD square kernel (twin_sim.c): run it, compare it with the chip.

    python3 twin.py <twin_tables.npz> --costs costs.npz [--log prof_events.npz] [--nolog] [--set k=v,...]
                    [--tilt cx,cy] [--offsets o.npy] [--save cmp.npz] [--save-log simlog.npz] [--threads 16]

--log       the chip's event log of the same build: totals, per-PE ends, every event's time, every op's duration
--nolog     simulate the build without the event log (ev() costs nothing): what a production run prints
--jitter J,seed   shift every PE row's start by a random amount in [-J, J] cycles and every PE by -1 / 0 / +1
--times <dld_times.npz>   compare with the per-PE stamps of a run (run_dld_test.py --save-times): end and round ends
--save-times <npz>        save the twin's per-PE end and round ends
--set       constants of the Par struct (see PAR below), e.g. --set i_off=28,w_idle=55,prio=4:2:0:3:1
--tilt      start offsets o(px, py) = cx * px + cy * py cycles, default 0,0
--offsets   the start of every PE on one clock (start_model.py field, or chip_offsets.py: its "o"), added to the tilt
--save-log  the twin's event log (evlog.SimLog; twin_replay.py scores it like the chip's)
The printed total is the chip's statistic: max over PEs of the PE's own (end stamp - start stamp).
"""
import ctypes
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evlog as E                                                   # noqa: E402
import twin_replay as TR                                            # noqa: E402

C = ctypes
D4 = C.c_double * 4


class Par(C.Structure):
    _fields_ = [("d_idle", D4), ("d_busy", D4), ("kappa", D4), ("ev_log", C.c_double), ("ev_sim", C.c_double),
                ("ev_head", C.c_double), ("g_sw", C.c_double), ("w_idle", C.c_double), ("i_off", C.c_double),
                ("hb", C.c_double), ("hop", C.c_double), ("lat_adj", C.c_int), ("lat_hop_x100", C.c_int),
                ("bc_off", C.c_int), ("cap_extra", C.c_int), ("q_in", C.c_int), ("fifo_cap", C.c_int),
                ("prio", C.c_int * 5), ("fifo", C.c_int), ("threads", C.c_int), ("t_max", C.c_int64),
                ("d1_plain", C.c_double), ("d1b_plain", C.c_double), ("cap0", C.c_int), ("cap_hop_x100", C.c_int),
                ("lat_back", C.c_int), ("col_plain", C.c_int), ("use_cls", C.c_int), ("db_cls", C.c_double * 16),
                ("kp_cls", C.c_double * 16), ("d1b_cls", D4), ("k1p_cls", D4), ("mc_cap_x100", C.c_int), ("eng", C.c_int),
                ("a_busy", C.c_double), ("a_send", C.c_double), ("c2_busy", C.c_double), ("c3_busy", C.c_double),
                ("s_idle", C.c_double),
                ("p_own", C.c_double), ("p_own_send", C.c_double), ("burst", C.c_double), ("kap_m", C.c_double),
                ("kap_c", C.c_double), ("kap_c3", C.c_double), ("ds_sh", C.c_double), ("k_send", C.c_double),
                ("die_x100", C.c_int), ("die_cap", C.c_int), ("a_cls", D4), ("c2_cls", D4), ("c3_cls", D4),
                ("km_cls", D4), ("kc_cls", D4), ("kc3_cls", D4), ("as_cls", D4), ("ks_cls", D4), ("share", C.c_double),
                ("ks_bp", C.c_double), ("bc_free", C.c_double), ("multi", C.c_double),
                ("start_frac", C.c_double), ("fin_frac", C.c_double)]


class Model(C.Structure):
    _fields_ = [("nd", C.c_int), ("nw", C.c_int), ("di", C.c_void_p), ("wi", C.c_void_p), ("npath", C.c_int),
                ("ppair", C.c_void_p), ("pkey", C.c_void_p), ("pbase", C.c_void_p), ("coef", C.c_void_p),
                ("add", C.c_void_p)]


class SimOut(C.Structure):
    _fields_ = [("cycles", C.c_int64), ("words", C.c_int64 * 4), ("unseen", C.c_int64), ("events", C.c_int64),
                ("cell_moves", C.c_int64), ("deadlock", C.c_int64), ("n_finished", C.c_int64),
                ("t_end_max", C.c_double), ("unseen_pair", C.c_int64 * 256)]


# The constants. Source: CS-3 opbench modes 40-47 for the CE's sharing; the chip's event logs for the
# rest (calibrated on single-PE and neighbour statistics, never on a solve's total).
PAR = dict(
    d_idle=(0, 1.125, 1.0025, 1.0017),    # cycles per op-word, 1 / 2 / 3 ops that can move, CE not in task code
    d_busy=(0, 1.80, 1.26, 1.047),        # ... while task code runs
    kappa=(0, 0.258, 0.125, 0.150),       # cycles the task code loses per op-word moved meanwhile
    ev_log=37.0, ev_sim=37.0, ev_head=10.0,   # what an ev() of the logged build costs where it runs (--nolog takes it
                                          # out of every path): 31-32 cycles back to back (opbench; s1_issue ->
                                          # s2_issue in the kernel's log), but the same build with and without the
                                          # log (per-PE round stamps, run_dld_test.py --save-times): chr21 4,284
                                          # cycles for the log against 3,693 at 32 (every round 34-39.5, every
                                          # role), chr1's first three rounds 36.9
    g_sw=39.0, w_idle=53.0, i_off=30.0, hb=20.0,
    hop=2.0, lat_adj=12, lat_hop_x100=215, bc_off=8, cap_extra=12, q_in=4, fifo_cap=32,
    prio=(4, 2, 0, 3, 1),                 # TASK_*: progress, col_done (id 11), s1_done (13), s2_done (10), bc_done
                                          # (12): the higher task id first
    fifo=0, threads=16, t_max=2_000_000,
    d1_plain=1.0, d1b_plain=1.47,         # a lone plain send / receive (multicast, chain start): 1 word per cycle
                                          # (opbench); in task code from the first multicast of chr21 (871 cycles
                                          # from the issue to the first receiver's done, 530 words)
    lat_back=10, col_plain=0,             # lat_back: a taken word frees the sender's slot this much later; a lone
                                          # column receive at the fadds rates (opbench: receive 1.125 per word)
    use_cls=0,                            # 1: the sharing in task code by the kind of code (rows: @map add, @map
    db_cls=(0, 1.80, 1.26, 1.047) * 4,    # store, scalar, zeroing; columns: ops that can move), a lone plain send
    kp_cls=(0, 0.258, 0.125, 0.150) * 4,  # (d1b_cls / k1p_cls)
    d1b_cls=(1.47,) * 4, k1p_cls=(0.258,) * 4,
    cap0=16, cap_hop_x100=425,            # row channel capacity = cap0 + routers * cap_hop / 100 words: from the
                                          # last word's steps along a backed-up chain in piece 0 (members 15 words,
                                          # leader links 100)
    mc_cap_x100=425,                      # words a column holds per PE passed (multicast), as a row link; 0: one per cell (~2.07)
    eng=2,                                # 0: rate by the number of ops that can move (the first rule: d_idle / d_busy
                                          # / kappa above). 1: sharing by rounds (opbench modes 40-53). Task code: a
    a_busy=1.78, a_send=1.47,             # round serves each op that can move once: first word a (lone receive / pass
                                          # (c3 0.50 = 3.02 per round, opbench run 2, is not used: chr21 -0.26 %,
                                          # chr1 +2.1 % by a different task order in its last pieces)
    c2_busy=0.74, c3_busy=0.62,           # 1.73-1.80, lone send 1.47), second c2 (pair 2.52), third c3 (triple 3.14);
    s_idle=1.0025, p_own=1.125,           # a backlogged receive beside a pass fed every 3.3 cycles: 2.15-2.2 measured.
    p_own_send=1.0, burst=4.0,            # No task code: the CE one op-word per s_idle, each op one per p_own (lone
    kap_m=0.25, kap_c=0.04, kap_c3=0.24,  # 1.125, pair 2.005, triple 3.005, receive beside a slow pass 1.46, beside a
                                          # slow leader pair 2.62-3.03); the task code loses per round 0.25 (one op),
                                          # 0.29 (two), 0.53 (three): kap by the op-word's place in the round
                                          # 2: + plain sends on their own clock (opbench modes 55, 58): the receive
    ds_sh=1.2, k_send=0.25,               # ops limit each other through the fabric input, a send has none
    die_x100=1750, die_cap=35,            # a link across a die boundary of the wafer: + 17.5 cycles each way (rows and
                                          # columns; start_model.DIE_X / DIE_Y; the chip's logs, both sides of every
                                          # diagonal: 18.5 / 17.5 / 17.0 / 16.5 at the four row boundaries, chr21 and
                                          # chr1 the same to 0.5); die_cap: words a row link holds more per crossing
    # eng >= 1 with use_cls: the round's costs by the kind of task code that runs (0 @map add: apply / local solve,
    # 1 @map store: pack, 2 scalar code and ev(), 3 zeroing: the pack of a PE that zeroes there, use_cls 2). CS-3
    # opbench run 2 ("work kinds"): one op 1.77 / 1.76-1.99 / 1.85-2.04 / 1.92-2.03; a pair
    # 2.50 / 2.04 / 2.33-2.50 / 2.4; three 3.02 / 3.02 / 3.02-3.05 / 3.0-3.1; the code's loss per round 0.245 /
    # 0.02-0.24 / 0.18-0.20 / 0.36-0.55 (one), 0.27 / 0.27 / 0.29-0.48 / 0.94 (two), 0.50 / 0.43 / 0.39-0.56 / 1.4
    # (three); a lone send 1.53 / 1.42 / 1.40 / -, loss 0.247 / 0.20 / 0.135-0.16 / 0.37
    a_cls=(1.78, 1.85, 1.90, 1.97), c2_cls=(0.72, 0.20, 0.50, 0.43), c3_cls=(0.52, 0.97, 0.63, 0.65),
    km_cls=(0.245, 0.13, 0.19, 0.45), kc_cls=(0.025, 0.14, 0.19, 0.50), kc3_cls=(0.23, 0.16, 0.09, 0.45),
    as_cls=(1.53, 1.42, 1.40, 1.47), ks_cls=(0.247, 0.20, 0.15, 0.37),
    start_frac=-1.0, fin_frac=-1.0,       # twin_mir: see twin_sim.c (mir_run.py sets them per half)
    multi=0.0,                            # 1: sub-cycle costs keep their carry (twin_sim.c Par; the parent's fix,
                                          # ported); 0: the engine of every run before it
    ks_bp=1.0, bc_free=0.0,               # the multicast against the diagonal's own task code (twin_sim.c Par)
    share=0.85,                           # a leader's word against the member words on the row links under its link:
                                          # cycles later per member word per cycle on the G - 1 links it runs over.
                                          # With it the latencies are the fabric's own: a member hop 12 (hopbench
                                          # 12.1), a router 2.15 (2.07), a die boundary 17.5; without it the chip's
                                          # leader hop is 69 for short streams and 80 for long ones (26 links x a
                                          # word every 2 cycles), which the twin had as one latency of 80 (lat_adj
                                          # 13, lat_hop 2.57): late rounds 2 % slow, and 3.14 had to stay
)
INT_KEYS = ("lat_adj", "lat_hop_x100", "bc_off", "cap_extra", "q_in", "fifo_cap", "fifo", "threads", "t_max", "cap0",
            "cap_hop_x100", "lat_back", "col_plain", "use_cls", "mc_cap_x100", "eng", "die_x100", "die_cap")


def make_par(over=None):
    v = dict(PAR)
    v.update(over or {})
    p = Par()
    for k, x in v.items():
        if isinstance(x, (tuple, list)):
            arr = getattr(p, k)
            for i, xi in enumerate(x):
                arr[i] = xi
        else:
            setattr(p, k, int(x) if k in INT_KEYS else float(x))
    return p, v


def additive(M):
    """Per pair: base ~ b0 + sum_j w_j f_j over its paths (weights n): the cost of a path the chip never took."""
    nd = len(TR.DI)
    add = np.full((256, 1 + nd), np.nan)
    for pr in np.unique(M["pair"]):
        m = M["pair"] == pr
        keys, base, n = M["key"][m], M["base"][m], M["n"][m].astype(np.float64)
        F = np.stack([(keys >> np.uint64(2 * j)) & np.uint64(3) for j in range(nd)], axis=1).astype(np.float64)
        A = np.c_[np.ones(len(base)), F] * np.sqrt(n)[:, None]
        c, *_r = np.linalg.lstsq(A, base * np.sqrt(n), rcond=None)
        add[pr] = c
    return add


def simulate(tabs, par, M, over=None, o=None, prof=0, log=print):
    lib = TR.build("twin_sim", ["twin_sim.c", "twin_logic.h"], extra=("-fopenmp",))
    assert lib.twin_sim_nfeat() == len(TR.FEAT) and lib.twin_sim_par_size() == C.sizeof(Par)
    S, G, MC, NR = par["S"], par["G"], par["MAX_CH"], par["NR"]
    TR.check_build(par)
    n = S * S
    n_row, n_col = TR.pe_counts(tabs, S)
    T = TR.tab_arrays(tabs)
    P, vals = make_par(over)
    di = np.array(TR.DI, dtype=np.int32)
    wi = np.array(TR.WI, dtype=np.int32)
    ppair = np.ascontiguousarray(M["pair"], dtype=np.uint8)
    pkey = np.ascontiguousarray(M["key"], dtype=np.uint64)
    pbase = np.ascontiguousarray(M["base"], dtype=np.float64)
    coef = np.ascontiguousarray(M["coef"], dtype=np.float64)
    add = np.ascontiguousarray(additive(M))
    mod = Model(len(di), len(wi), TR.ptr(di), TR.ptr(wi), len(ppair), TR.ptr(ppair), TR.ptr(pkey), TR.ptr(pbase),
                TR.ptr(coef), TR.ptr(add))
    o = np.zeros(n) if o is None else np.ascontiguousarray(o, dtype=np.float64)
    o = o - o.min() + 8.0
    end_t = np.full(n, np.nan)
    if prof:
        l_ids = np.full((n, prof), -1, dtype=np.int8)
        l_pcs = np.full((n, prof), -1, dtype=np.int16)
        l_t = np.full((n, prof), -1, dtype=np.int32)
        l_n = np.zeros(n, dtype=np.int32)
        lp = [TR.ptr(l_ids), TR.ptr(l_pcs), TR.ptr(l_t), TR.ptr(l_n)]
    else:
        l_ids = l_pcs = l_t = l_n = None
        lp = [None] * 4
    out = SimOut()
    round_t = np.full((n, NR), np.nan, dtype=np.float32)
    lib.twin_set_rounds(TR.ptr(round_t), NR)
    import start_model as SM
    bx, by = SM.die_bounds(S)
    mode = int(par.get("mode", 0))
    if mode >= 2:                                   # the transposed frame: rows are the chip's PE columns
        bx, by = by, bx
    lib.twin_set_die(TR.ptr(bx), len(bx), TR.ptr(by), len(by))
    t0 = time.perf_counter()
    lib.twin_sim(S, G, MC, NR, int(par.get("XC", par["cparams"].get("XC", 1))), *[TR.ptr(a) for a in T], TR.ptr(n_row),
                 TR.ptr(n_col), mode, 2 * int(par["cparams"]["CHUNK"]), TR.ptr(o), C.byref(P), C.byref(mod), prof, *lp,
                 TR.ptr(end_t), C.byref(out))
    wall = time.perf_counter() - t0
    res = dict(total=float(np.nanmax(end_t)) if np.isfinite(end_t).any() else float("nan"), end=end_t, o=o,
               cycles=int(out.cycles), words=list(out.words), unseen=int(out.unseen), events=int(out.events),
               deadlock=int(out.deadlock), n_finished=int(out.n_finished), wall=wall, par=vals,
               ids=l_ids, pcs=l_pcs, t=l_t, n_ev=l_n, S=S, G=G, rounds=round_t)
    log(f"twin: total {res['total']:,.0f} cycles (max over PEs of end - start; mean {np.nanmean(end_t):,.0f}, min "
        f"{np.nanmin(end_t):,.0f}); {res['n_finished']:,} of {n:,} PEs "
        f"finished; words col/s1/s2/bc = {res['words']}; events {res['events']:,}; segments on unseen paths "
        f"{res['unseen']:,}; {'STOPPED ' + str(res['deadlock']) if res['deadlock'] else 'ok'}; {wall:.0f} s")
    up = np.array(out.unseen_pair[:])
    for pr in np.argsort(-up)[:8]:
        if up[pr]:
            log(f"    unseen paths: {TR.EVN[pr >> 4]:>14s} -> {TR.EVN[pr & 15]:14s} {int(up[pr]):,}")
    return res


def save_log(path, res):
    end = np.where(np.isfinite(res["end"]), np.round(res["end"]), -1).astype(np.int64)
    np.savez(path, ids=res["ids"], pcs=res["pcs"], t=res["t"], n_ev=res["n_ev"], end=end, S=res["S"], G=res["G"],
             par=json.dumps(res["par"]))


def keyed(ids, pcs, t, pe_major):
    """(key, time) of every logged event except task_end; key = (pe, id, piece). ids etc. as [pe, entry] if pe_major."""
    if not pe_major:
        ids, pcs, t = ids.T, pcs.T, t.T
    n, prof = ids.shape
    pe = np.repeat(np.arange(n, dtype=np.int64), prof).reshape(n, prof)
    m = (ids >= 0) & (ids != E.TASK_END)
    key = (pe[m] << 20) | (ids[m].astype(np.int64) << 12) | (pcs[m].astype(np.int64) & 0xFFF)
    tt = t[m].astype(np.int64)
    o = np.argsort(key, kind="stable")
    return key[o], tt[o]


OPS = (("receive", E.COL_ISSUE, E.COL_DONE, "len_col"), ("stage 1", E.S1_ISSUE, E.S1_DONE, "len_row"),
       ("stage 2", E.S2_ISSUE, E.S2_DONE, "len_row"), ("multicast", E.BC_ISSUE, E.BC_DONE, "len_row"))
LEN_BINS = ((1, 16), (17, 64), (65, 256), (257, 768), (769, 4096))


def round_table(end, rounds, log=print, name="twin"):
    """The driver's per-round table: max over PEs of (round end - previous round end), and the same on the PE with
    the largest total."""
    S = int(round(np.sqrt(end.shape[0])))
    b = int(np.nanargmax(end))
    prev = np.concatenate([np.zeros((end.shape[0], 1)), rounds[:, :-1]], axis=1)
    D = rounds - prev
    log(f"{name}: per round: max over PEs | at | on the bottleneck PE ({b // S},{b % S}) | cumulative")
    for r in range(rounds.shape[1]):
        if not np.isfinite(D[:, r]).any():
            continue
        a = int(np.nanargmax(D[:, r]))
        log(f"   {r:3d}  {np.nanmax(D[:, r]):9,.0f}  ({a // S},{a % S})  {D[b, r]:9,.0f}  {rounds[b, r]:9,.0f}")
    log(f"   bottleneck PE total {end[b]:,.0f}; mean over PEs {np.nanmean(end):,.0f}")


def compare_times(res, path, log=print):
    """The twin against the stamps of a run without the event log (run_dld_test.py --save-times): per PE the end
    and every round's end, from each PE's own start."""
    z = np.load(path)
    rel = z["rel"].astype(np.float64)                 # [1 + rounds, PE]: end, round ends
    S = int(z["S"])
    end_c, rc = rel[0], rel[1:].T
    sol = z["solves"].astype(np.float64)
    end, rt = res["end"], res["rounds"].astype(np.float64)
    nr = min(rc.shape[1], rt.shape[1])
    log(f"chip stamps {path}: first solve max {end_c.max():,.0f} mean {end_c.mean():,.0f} min {end_c.min():,.0f}; "
        + (f"{sol.shape[0]} timed solves: max over PEs {sorted(int(v) for v in sol.max(axis=1))} (median "
           f"{np.median(sol.max(axis=1)):,.0f}), mean over PEs {sol.mean(axis=1).min():,.0f}-{sol.mean(axis=1).max():,.0f}"
           if sol.size else "no timed solves"))
    if sol.size:
        med = np.median(sol, axis=0)
        sd = sol.std(axis=0)
        log(f"   per PE over the timed solves: sd of a PE's cycles median {np.median(sd):.0f}, p99 {np.percentile(sd, 99):.0f}; "
            f"first solve - median solve per PE: mean {np.mean(end_c - med):+.0f} sd {np.std(end_c - med):.0f}")
        ref = med
    else:
        ref = end_c
    for nm, c in (("first solve", end_c), ("median of the timed solves", ref)):
        de = end - c
        log(f"per-PE end, twin - chip ({nm}): max {np.nanmax(end):,.0f} against {c.max():,.0f} "
            f"({100 * (np.nanmax(end) / c.max() - 1):+.2f} %); mean {np.nanmean(de):+.0f} ({100 * np.nanmean(de) / c.mean():+.2f} %) "
            f"sd {np.nanstd(de):.0f}  p1/10/50/90/99 = {np.nanpercentile(de, [1, 10, 50, 90, 99]).round(0).tolist()}")
    round_table(end_c, rc[:, :nr], log, "chip")
    round_table(end, rt[:, :nr], log, "twin")
    log("per round, twin - chip of each PE's round end (first solve): mean | sd | p1 / p50 / p99 | of the round's length"
        " (each PE's own round, twin - chip): mean")
    prev_c = np.concatenate([np.zeros((rc.shape[0], 1)), rc[:, :nr - 1]], axis=1)
    prev_t = np.concatenate([np.zeros((rt.shape[0], 1)), rt[:, :nr - 1]], axis=1)
    for r in range(nr):
        d = rt[:, r] - rc[:, r]
        dl = (rt[:, r] - prev_t[:, r]) - (rc[:, r] - prev_c[:, r])
        log(f"   {r:3d}  {np.nanmean(d):+8.0f}  {np.nanstd(d):6.0f}  {np.nanpercentile(d, [1, 50, 99]).round(0).tolist()}  "
            f"{np.nanmean(dl):+8.0f}")
    # where: blocks of the grid (px down, py across), twin - chip of the end
    nb = 8
    de = (end - ref).reshape(S, S)
    log(f"per-PE end, twin - chip (median solve), mean over {nb} x {nb} blocks (rows: px low -> high; columns: py low -> high)")
    e = np.linspace(0, S, nb + 1).astype(int)
    for i in range(nb):
        log("   " + " ".join(f"{np.nanmean(de[e[i]:e[i + 1], e[j]:e[j + 1]]):+6.0f}" for j in range(nb)))
    d = np.abs(np.arange(S)[:, None] - np.arange(S)[None, :])
    log("per-PE end, twin - chip by distance from the diagonal: "
        + "  ".join(f"{a}-{b}: {np.nanmean(de[(d >= a) & (d <= b)]):+.0f}" for a, b in
                    ((0, 0), (1, 27), (28, 108), (109, 270), (271, 540), (541, 754))))


def compare(res, L, tabs, log=print, out=None):
    """The twin's events against the chip's, each on its PE's own clock."""
    S = L.S
    done = bool(np.isfinite(res["end"]).all())
    chip_total, sim_total = int(L.end.max()), res["total"]
    if done:
        log(f"TOTAL  chip {chip_total:,}  twin {sim_total:,.0f}  ({100 * (sim_total / chip_total - 1):+.2f} %)")
        de = res["end"] - L.end
        log(f"per-PE end (twin - chip): mean {np.nanmean(de):+.0f}  sd {np.nanstd(de):.0f}  p1/10/50/90/99 = "
            f"{np.nanpercentile(de, [1, 10, 50, 90, 99]).round(0).tolist()};  chip ends p50/99/max = "
            f"{np.percentile(L.end, [50, 99, 100]).round(0).tolist()}")
    kc, tc = keyed(L.ids, L.pcs, L.t, pe_major=False)
    ks, ts_ = keyed(res["ids"], res["pcs"], res["t"], pe_major=True)
    both = np.intersect1d(kc, ks)
    ic, is_ = np.searchsorted(kc, both), np.searchsorted(ks, both)
    d = (ts_[is_] - tc[ic]).astype(np.float64)
    tchip, tsim = tc[ic], ts_[is_]
    ev = (both >> 12) & 15
    log(f"events: chip {len(kc):,}  twin {len(ks):,}  matched {len(both):,}")
    log(f"  all events (twin - chip): mean {d.mean():+.1f}  sd {d.std():.1f}  p1/10/50/90/99 = "
        f"{np.percentile(d, [1, 10, 50, 90, 99]).round(0).tolist()}")
    for e in range(13):
        m = ev == e
        if m.any():
            log(f"    {E.NAMES[e]:>14s} n={int(m.sum()):10,}  mean {d[m].mean():+8.1f}  sd {d[m].std():7.1f}  p1/10/50/90/99 = "
                f"{np.percentile(d[m], [1, 10, 50, 90, 99]).round(0).tolist()}")
    edges = np.linspace(0, float(tchip.max()) + 1, 11)
    log("  by chip time (tenths of the compared span): mean / sd of (twin - chip)")
    log("    " + "  ".join(f"{d[(tchip >= a) & (tchip < b)].mean():+.0f}/{d[(tchip >= a) & (tchip < b)].std():.0f}"
                           for a, b in zip(edges[:-1], edges[1:]) if ((tchip >= a) & (tchip < b)).any()))
    # every op's duration (issue -> its task's first stamp): inside one PE, so no start offset enters
    R = E.roles(S, L.G)
    role = np.where(R["root"], 0, np.where(R["has_s1"], 1, np.where(R["chain_start"], 4, np.where(R["leader"], 2, 3))))
    RN = ["diagonal", "combining leader", "far leader", "member", "chain start"]
    pe_b, pc_b = both >> 20, both & 0xFFF
    log("  op durations, issue -> done stamp (twin - chip), by role and length: n, chip mean, mean diff, p10/50/90")
    for name, e0, e1, tab in OPS:
        i0, i1 = np.flatnonzero(ev == e0), np.flatnonzero(ev == e1)
        k0 = (pe_b[i0] << 12) | pc_b[i0]
        k1 = (pe_b[i1] << 12) | pc_b[i1]
        kk = np.intersect1d(k0, k1)
        a, b = i0[np.searchsorted(k0, kk)], i1[np.searchsorted(k1, kk)]
        dc, ds = (tchip[b] - tchip[a]).astype(np.float64), (tsim[b] - tsim[a]).astype(np.float64)
        pe_k, pc_k = kk >> 12, kk & 0xFFF
        ln = tabs[tab][pe_k, pc_k]
        dd = ds - dc
        log(f"    {name}: n={len(kk):,}  chip mean {dc.mean():.0f}  twin mean {ds.mean():.0f}  diff mean {dd.mean():+.1f} sd {dd.std():.0f}")
        for r in range(5):
            mr = role[pe_k] == r
            if not mr.any():
                continue
            cells = []
            for lo, hi in LEN_BINS:
                mm = mr & (ln >= lo) & (ln <= hi)
                if mm.sum() >= 50:
                    q = np.percentile(dd[mm], [10, 50, 90]).round(0)
                    cells.append(f"[{lo}-{hi}] {int(mm.sum()):,} {dc[mm].mean():.0f} {dd[mm].mean():+.0f} "
                                 f"{q[0]:+.0f}/{q[1]:+.0f}/{q[2]:+.0f}")
            log(f"      {RN[r]:>16s}: " + "   ".join(cells))
    # the order of a PE's tasks: the same in both?
    same = tot = 0
    cid, cpc = L.ids.T, L.pcs.T
    for pe in range(0, S * S, 97):
        k = min(int(L.n_ev[pe]), int(res["n_ev"][pe]))
        if not done and k > 8:
            k -= 8
        tot += 1
        same += int((done is False or res["n_ev"][pe] == L.n_ev[pe]) and (res["ids"][pe, :k] == cid[pe, :k]).all()
                    and (res["pcs"][pe, :k] == cpc[pe, :k]).all())
    log(f"  PEs whose event sequence is the chip's exactly: {100 * same / tot:.1f} % (1 PE in 97)")
    if out:
        np.savez(out, d_end=(res["end"] - L.end), key=both, d=d.astype(np.float32), tchip=tchip.astype(np.int32))
    return dict(total_err=sim_total / chip_total - 1, ev_mean=float(d.mean()), ev_sd=float(d.std()))


def parse_set(sets):
    over = {}
    for kv in filter(None, sets.split(",")):
        k, v = kv.split("=")
        if isinstance(PAR[k], tuple):
            over[k] = tuple((int(x) if k == "prio" else float(x)) for x in v.split(":"))
        else:
            over[k] = int(v) if k in INT_KEYS else float(v)
    return over


def main():
    def arg(name, default=None, cast=str):
        if name in sys.argv:
            i = sys.argv.index(name)
            v = cast(sys.argv[i + 1])
            del sys.argv[i:i + 2]
            return v
        return default

    def flag(name):
        if name in sys.argv:
            sys.argv.remove(name)
            return True
        return False
    costs = arg("--costs")
    logp = arg("--log")
    over = parse_set(arg("--set", ""))
    tilt = arg("--tilt", "0,0")
    offs = arg("--offsets")
    save = arg("--save")
    slog = arg("--save-log")
    times = arg("--times")
    stimes = arg("--save-times")
    jit = arg("--jitter")
    threads = arg("--threads", None, int)
    nolog = flag("--nolog")
    tabs, par = E.load_tables(sys.argv[1])
    M = TR.load_model(costs)
    if nolog:
        over["ev_sim"] = 0.0
    if threads:
        over["threads"] = threads
    S = par["S"]
    cx, cy = (float(x) for x in tilt.split(","))
    px, py = np.arange(S * S) // S, np.arange(S * S) % S
    o = cx * px + cy * py
    if offs:
        of = np.load(offs)
        of = of["o"] if hasattr(of, "files") else of
        assert of.shape == o.shape, "the offsets file is not for this grid"
        o = o + np.where(np.isfinite(of), of, np.nanmedian(of))
    if jit:
        # the launch does not reach the PEs at the same cycle in every solve: each PE row shifted by up to +-J cycles
        # and each PE by -1 / 0 / +1 (seeded). An ensemble over seeds gives the spread a solve has on the chip.
        J, seed = (float(v) for v in jit.split(","))
        rng = np.random.default_rng(int(seed))
        o = o + rng.uniform(-J, J, S)[py] + rng.integers(-1, 2, S * S)
    L = E.load(logp) if logp else None
    prof = (L.ids.shape[0] + 64) if (L is not None and not nolog) else (par["MAX_CH"] * 12 + 64 if slog else 0)
    print(f"twin.py {sys.argv[1]} costs {costs} set {json.dumps(over)} tilt {tilt} offsets {offs} nolog {nolog}")
    res = simulate(tabs, par, M, over=over, o=o, prof=prof)
    if slog:
        save_log(slog, res)
        print(f"saved {slog}")
    if L is not None and not nolog:
        compare(res, L, tabs, out=save)
    elif L is not None:
        print(f"chip total WITH the event log: {int(L.end.max()):,} (not comparable with --nolog)")
    if stimes:
        np.savez(stimes, end=res["end"].astype(np.float32), rounds=res["rounds"], o=res["o"].astype(np.float32))
        print(f"saved {stimes}")
    if times:
        compare_times(res, times)
    else:
        round_table(res["end"], res["rounds"].astype(np.float64))
    print(f"TWIN,{os.path.basename(os.path.dirname(os.path.abspath(sys.argv[1])))},nolog={int(nolog)},total={res['total']:.0f}")


if __name__ == "__main__":
    main()
