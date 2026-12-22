#!/usr/bin/env python3
"""gate.py <name> [--S 755] [--classes tail|cyclic] [--full auto|0|1] — does the DLD planner take this system?

Host only, no cslc. The system is the level-ordered file of prep.py (the form compile_dld.py --file/--cutoffs reads).
  1. class map and rounds with the planner's own functions (dld_plan.classes_for, rounds_for), saved as a schedule
     (<prefix>_S<S>_<classes>_sched.npz: pi, rnd) for lane_fit.py / bound_study.py / compile_dld.py --schedule.
  2. the plan's sizes WITHOUT the plan: plan_dld allocates several (S^2, MAX_CH) tables and one (rounds, S^2) table
     on the host (about 4.6 MB per round or chunk at S = 755, x ~10 arrays), which a deep factor cannot afford on an
     18 GB machine. sizes() repeats plan_dld's chunking and counts NR, MAX_CH, MAX_NNZ, MAX_SLOTS, MAX_LOC, MAX_X,
     MAX_Y by bincounts over PEs only; dld_plan.bytes_per_pe then gives the device bytes from a stub Plan, with
     compile_dld's CHUNK rule (1024 halved until <= --mem-budget, floor 32) and its hardware defaults (PT16, RP16,
     balanced homes, b and outputs on every row).
  3. every limit of the planner / compile / kernel against those sizes (LIMITS).
  4. --full: the real compile_dld.make_plan on the same file (auto: only when its host memory fits), and the sizes of
     step 2 checked against it.
Prints GATE,<json>.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

import gen_lib as g
from dld_plan import (Plan, classes_for, rounds_for, bytes_per_pe, ragged_arange, default_G)   # noqa: E402


def sizes(N, pi, rnd, S, CHUNK):
    """plan_dld's size parameters for (pi, rnd, CHUNK), balanced homes, b and outputs on every row."""
    K = N.shape[0]
    NR = int(rnd.max()) + 1
    cnt_rv = np.bincount(rnd * S + pi, minlength=NR * S).reshape(NR, S)
    Q = -(-cnt_rv // CHUNK)
    Coff = np.zeros((NR + 1, S), dtype=np.int64)
    Coff[1:] = np.cumsum(Q, axis=0)
    MAX_CH = int(max(1, Coff[NR].max()))
    order = np.lexsort((np.arange(K), rnd, pi))
    gcnt = np.bincount(pi[order] * NR + rnd[order], minlength=S * NR)
    pos = np.empty(K, dtype=np.int64)
    pos[order] = ragged_arange(gcnt[gcnt > 0])
    cidx = (Coff[rnd, pi] + pos // CHUNK).astype(np.int32)
    del order, gcnt, pos
    I = np.repeat(np.arange(K, dtype=np.int32), np.diff(N.indptr))
    J = N.indices
    pi32 = pi.astype(np.int32)
    piI, piJ = pi32[I], pi32[J]
    loc = (piI == piJ) & (cidx[I] == cidx[J])
    loc_cls = np.bincount(piI[loc], minlength=S)
    n_local = int(loc.sum())
    np.logical_not(loc, out=loc)
    pe = piJ[loc].astype(np.int64) * S + piI[loc]
    nnz_pe = np.bincount(pe, minlength=S * S)
    key = pe * K + I[loc]
    del pe, piI, piJ, loc, I
    key.sort()
    new = np.ones(len(key), dtype=bool)
    if len(key) > 1:
        np.not_equal(key[1:], key[:-1], out=new[1:])
    slots_pe = np.bincount(key[new] // K, minlength=S * S)
    del key, new
    cls_rows = np.bincount(pi, minlength=S)
    words = int(max(1, -(-int(cls_rows.max()) // S)))
    return dict(K=int(K), S=int(S), CHUNK=int(CHUNK), NR=NR, MAX_CH=MAX_CH, MAX_NNZ=int(max(1, nnz_pe.max())),
                MAX_SLOTS=int(max(1, slots_pe.max())), MAX_LOC=int(max(1, loc_cls.max())), MAX_X=words, MAX_Y=words,
                n_local=n_local, pieces=int(Q.sum()), nnz_pe_mean=float(nnz_pe.mean()),
                largest_class_round=int(cnt_rv.max()), rows_class_max=int(cls_rows.max()),
                rows_class_min=int(cls_rows.min()))


def stub_bytes(z, valued, ts):
    pl = Plan()
    for k in ("NR", "MAX_CH", "MAX_NNZ", "MAX_SLOTS", "MAX_LOC", "MAX_X", "MAX_Y", "CHUNK"):
        setattr(pl, k, z[k])
    pl.valued, pl.valp, pl.pt16, pl.rp16, pl.xtab = bool(valued), False, True, True, True
    pl.need_d, pl.ydst, pl.io16, pl.NB, pl.mirror = None, False, 0, 1, False
    return int(bytes_per_pe(pl, ts))


def limits(z, S, budget):
    n = S * S
    cap = (2 ** 31 - 1) // n                       # elements per PE of a whole-grid 32-bit copy
    L = [
        ("NR <= 65535", z["NR"], 65535, "pe_program.csl `param NR: u16`; PT16 tables"),
        ("MAX_CH <= 65535", z["MAX_CH"], 65535, "pe_program.csl `param MAX_CH: u16`; PT16 `need`"),
        ("S^2 (MAX_CH + 1) < 2^31", z["MAX_CH"] + 1, cap, "dld_plan.plan_dld assert (host tables), line ~878"),
        ("H2D need: MAX_CH S^2 < 2^31", z["MAX_CH"], cap, "compile_dld.main sys.exit (H2D buffer)"),
        ("H2D nz_slot: MAX_NNZ S^2 < 2^31", z["MAX_NNZ"], cap, "compile_dld.main sys.exit (H2D buffer)"),
        ("H2D red_pos: MAX_SLOTS S^2 < 2^31", z["MAX_SLOTS"], cap, "compile_dld.main sys.exit (H2D buffer)"),
        ("H2D q_row: NR S^2 < 2^31", z["NR"], cap, "INFERRED: the same 32-bit copy; compile_dld does not check it"),
        ("H2D loc_pair: MAX_LOC S^2 < 2^31", z["MAX_LOC"], cap, "INFERRED: same; compile_dld does not check it"),
        ("4 MAX_SLOTS <= 65536", z["MAX_SLOTS"], 16384, "dld_plan.plan_dld assert (byte offsets)"),
        ("4 CHUNK <= 65536", z["CHUNK"], 16384, "dld_plan.plan_dld assert (byte offsets)"),
        ("MAX_NNZ <= 65535", z["MAX_NNZ"], 65535, "param u16; PT16 nz_seg"),
        ("MAX_LOC <= 65535", z["MAX_LOC"], 65535, "param u16; PT16 loc_seg"),
        ("bytes/PE <= mem budget", z["bytes"], budget, "compile_dld --mem-budget (a WARNING, then the link fails)"),
        ("bytes/PE <= 49,152 SRAM", z["bytes"], 49152, "PE SRAM, before code (~10 KB) and memcpy"),
    ]
    return [dict(limit=a, value=int(v), bound=int(b), ok=bool(v <= b), source=s) for a, v, b, s in L]


def full_estimate_gb(z, nnz):
    n = z["S"] ** 2
    return (n * (z["MAX_CH"] + 1) * 52.0 + n * z["NR"] * 16.0 + nnz * 80.0) / 2 ** 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--S", type=int, default=755)
    ap.add_argument("--classes", default="tail", choices=["tail", "cyclic", "level", "levelcyc"])
    ap.add_argument("--rounds", default="round", choices=["round", "level"])
    ap.add_argument("--mem-budget", type=int, default=36000)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--full", default="auto", choices=["auto", "0", "1"])
    ap.add_argument("--full-gb", type=float, default=7.0)
    ap.add_argument("--mem-gb", type=float, default=12.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--native", action="store_true", help="lap2d:<n> through compile_dld's own --general path (the "
                    "factor's elimination order, no cutoffs) instead of the level-ordered file; outputs get _native. "
                    "The lane model and the bound tool cannot read that form (they need level cutoffs)")
    ap.add_argument("--schedule", default=None, help="(pi, rnd) npz instead of --classes, e.g. of dld_place.py "
                    "(compile_dld --schedule); give --tag")
    ap.add_argument("--tail-cap", type=int, default=None, help="compile_dld --tail-cap (tail rows per class)")
    ap.add_argument("--tail-level", type=int, default=None, help="compile_dld --tail-level (first tail height)")
    args = ap.parse_args()
    g.watchdog(args.mem_gb)
    S = args.S
    if args.native:
        from dld_matrix import build_system
        assert args.name.startswith("lap2d:") and not args.schedule
        sysd = build_system(dict(general=args.name, seed=0))
        N, height = sysd["N"], sysd["height"].astype(np.int64)
        args.tag += "_native"
        nlev = int(height.max()) + 1
    else:
        N, height, cut, _d = g.load_system(args.name)
        nlev = len(cut) - 1
    valued = bool((N.data != 1.0).any())
    g.log(f"{args.name}: K {N.shape[0]:,} nnz {N.nnz:,} levels {nlev} valued {valued}"
          + (" (compile_dld --general: factor order)" if args.native else ""))
    t0 = time.perf_counter()
    if args.schedule:
        assert args.tag, "--schedule: give --tag (the name of the outputs)"
        sd = np.load(args.schedule)
        pi, rnd = sd["pi"].astype(np.int64), sd["rnd"].astype(np.int64)
        assert len(pi) == N.shape[0] and (rnd >= rounds_for(N, pi, height, "round")).all(), "not a schedule of this system"
        cinfo, t_cls, sched = dict(schedule=args.schedule, spec=str(sd["spec"]) if "spec" in sd.files else "?"), 0.0, args.schedule
        args.classes = ""
        g.log(f"schedule {args.schedule} ({cinfo['spec']}); rounds {int(rnd.max()) + 1}")
    else:
        pi, cinfo = classes_for(N, height, S, args.classes, tail_level=args.tail_level, tail_cap=args.tail_cap)
        t_cls = time.perf_counter() - t0
        rnd = rounds_for(N, pi, height, args.rounds)
        g.log(f"classes {args.classes} {cinfo} in {t_cls:.1f} s; rounds {int(rnd.max()) + 1}")
        sched = f"{g.prefix(args.name)}_S{S}_{args.classes}{args.tag}_sched.npz"
        np.savez(sched, pi=pi.astype(np.int32), rnd=rnd.astype(np.int32), spec=f"{args.classes} ({args.rounds})")
    ts = min(64, int(rnd.max()) + 1)
    ladder = []
    chunk = args.chunk or 1024
    while True:
        z = sizes(N, pi, rnd, S, chunk)
        z["bytes"] = stub_bytes(z, valued, ts)
        ladder.append(dict(CHUNK=chunk, bytes=z["bytes"], MAX_CH=z["MAX_CH"], MAX_NNZ=z["MAX_NNZ"],
                           MAX_SLOTS=z["MAX_SLOTS"], MAX_LOC=z["MAX_LOC"]))
        g.log(f"CHUNK {chunk}: {z['bytes']:,} B/PE (NR {z['NR']}, MAX_CH {z['MAX_CH']}, MAX_NNZ {z['MAX_NNZ']}, "
              f"MAX_SLOTS {z['MAX_SLOTS']}, MAX_LOC {z['MAX_LOC']}, x/y words {z['MAX_X']})")
        if args.chunk or z["bytes"] <= args.mem_budget or chunk <= 32:
            break
        chunk //= 2
    # where the bytes go (PT16 index tables: 2 B per entry)
    z["bytes_round_tables"] = 4 * z["NR"]                                  # q_row, q_col
    z["bytes_chunk_tables"] = 16 * z["MAX_CH"] + 10                        # nz/red/loc/x/y_seg, len_row/col, need
    z["bytes_nz"] = z["MAX_NNZ"] * (8 if valued else 4)
    z["bytes_slots"] = 6 * z["MAX_SLOTS"]
    z["bytes_loc"] = z["MAX_LOC"] * (8 if valued else 4)
    z["bytes_buffers"] = 12 * z["CHUNK"]
    lim = limits(z, S, args.mem_budget)
    bad = [x for x in lim if not x["ok"]]
    for x in lim:
        g.log(f"  {'ok  ' if x['ok'] else 'FAIL'} {x['limit']}: {x['value']:,} vs {x['bound']:,}  [{x['source']}]")
    est = full_estimate_gb(z, N.nnz)
    out = dict(name=args.name, S=S, classes=args.classes, rounds_mode=args.rounds, valued=valued, class_info=cinfo,
               classes_s=round(t_cls, 1), schedule=sched, sizes=z, ladder=ladder, limits=lim,
               accepts=not bad, failing=[x["limit"] for x in bad], full_plan_est_gb=round(est, 1), G=default_G(S))
    run_full = args.full == "1" or (args.full == "auto" and est <= args.full_gb)
    if run_full:
        out["full"] = full_plan(args, z, sched)
    else:
        out["full"] = dict(ran=False, why=f"plan_dld host tables ~{est:.0f} GB (limit {args.full_gb:.0f} GB here)")
    out["peak_rss_gb"] = round(g.rss_gb(), 2)
    with open(f"{g.prefix(args.name)}_S{S}_{args.classes}{args.tag}_gate.json", "w") as f:
        json.dump(out, f, indent=1, default=str)
    print("GATE," + json.dumps(out, default=str))


def full_plan(args, z, sched):
    """compile_dld.make_plan on the file, as `compile_dld.py --S .. --file .. --cutoffs .. --classes ..` would call
    it (hardware defaults; CHUNK auto), and the device parameters / limits compile_dld.main checks after it."""
    import compile_dld as cd
    from dld_plan import check_pt16, device_params, describe
    p = g.prefix(args.name)
    ap = argparse.ArgumentParser()
    cd.add_plan_args(ap)
    cd.add_matrix_args(ap)
    a = ap.parse_args(["--S", str(args.S)]
                      + (["--general", args.name] if args.native else
                         ["--file", p + "_A.npz", "--cutoffs", p + "_cutoffs.npy"])
                      + ["--rounds", args.rounds, "--mem-budget", str(args.mem_budget), "--chunk", str(args.chunk)]
                      + (["--schedule", sched] if args.schedule else ["--classes", args.classes])
                      + (["--tail-cap", str(args.tail_cap)] if args.tail_cap is not None else [])
                      + (["--tail-level", str(args.tail_level)] if args.tail_level is not None else []))
    from dld_matrix import matrix_cfg
    mcfg, pcfg = matrix_cfg(a), cd.plan_cfg(a)
    t0 = time.perf_counter()
    try:
        sysd, pl, ts = cd.make_plan(mcfg, pcfg, log=g.log, verbose=False)
    except AssertionError as e:
        return dict(ran=True, ok=False, error=f"AssertionError: {e}")
    check = {}
    try:
        check_pt16(pl)
        check["pt16"] = "ok"
    except AssertionError as e:
        check["pt16"] = f"AssertionError: {e}"
    n_pes = args.S * args.S
    h2d = {nm: bool(L * n_pes < 2 ** 31) for nm, L in (("nz_slot", pl.MAX_NNZ), ("red_pos", pl.MAX_SLOTS),
                                                       ("y_local", pl.MAX_Y), ("need", pl.MAX_CH), ("x_local", pl.MAX_X))}
    dp = device_params(pl, ts)
    by = int(bytes_per_pe(pl, ts))
    same = {k: (int(dp[k]), int(z[k])) for k in ("NR", "MAX_CH", "MAX_NNZ", "MAX_SLOTS", "MAX_LOC", "MAX_X", "MAX_Y", "CHUNK")}
    g.log(describe(pl))
    return dict(ran=True, ok=True, kind=sysd["kind"], valued=bool(sysd["valued"]), params=dp, bytes=by,
                bytes_gate=z["bytes"], gate_equals_plan=all(a_ == b_ for a_, b_ in same.values()) and by == z["bytes"],
                plan_vs_gate=same, pt16=check["pt16"], h2d_ok=h2d, rp16=pcfg.get("rp16"), pt16_flag=pcfg.get("pt16"),
                x_homes=pcfg.get("x_homes"), y_homes=pcfg.get("y_homes"), plan_s=round(time.perf_counter() - t0, 1))


if __name__ == "__main__":
    main()
