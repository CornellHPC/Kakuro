"""Feasibility gates of a fused UP -> scale -> DOWN kernel (z = G D G^T w in one launch: the mutation vector, the
largest transfer of a solve, never goes over the host link). Host only: builds the real UP and DOWN plans and reports

  1. fabric: the layout's routes depend on S and G only, so both solves can share them if G is the same
  2. memory: bytes per PE with both table sets resident, the buffers shared, and the mutation values kept on the PEs
  3. placement: UP leaves node i's value in PE column pi_up(i) (the column broadcast); DOWN needs it in PE row
     pi_down(K-1-i) (the row reduce). The only PE in both is (pi_down, pi_up): how many values that PE must hold.

  4. the plan of the kernel that needs no new code: UP, the scaling and DOWN as ONE triangular system of 2K rows
     (dld_matrix.fused_system, --fused) on the unchanged solver, with the two class maps one after the other. Its
     schedule is written to --work/fused_schedule.npz for compile_dld.py --fused --schedule.

  python3 fused_gate.py --S 755 --build <UP build dir> [--down-classes tail] [--chunks 1024,512] [--work DIR]
  python3 down_place.py --S 755 --build <UP build dir> --work DIR        # a placement of the DOWN half, then
  python3 fused_gate.py --S 755 --build <UP build dir> --down-schedule DIR/down_schedule.npz --work DIR ...
"""
import argparse
import json
import os
import time

import numpy as np

from compile_dld import add_plan_args, make_plan, plan_cfg
from dld_matrix import add_matrix_args, matrix_cfg
from dld_matrix import build_system
from dld_plan import bytes_per_pe, describe, rounds_for


def parts(pl, ts=64):
    """bytes_per_pe split into what a fused kernel would keep twice (tables), once (work), and the I/O homes."""
    # the same terms as dld_plan.bytes_per_pe (index tables 2 B under PT16: the 4 B assumed here made
    # `small` negative once --pt16 became the default)
    nzw = 1                                          # one word per nonzero (byte offsets, the only form)
    iw = 2 if getattr(pl, "pt16", False) else 4
    if getattr(pl, "valp", False):
        vals = pl.MAX_VNZ * 4 + (pl.MAX_CH + 1) * iw                                   # nz_val (non-unit), nz_vseg
    else:
        vals = pl.MAX_NNZ * 4 if pl.valued else 0
    tables = (nzw * pl.MAX_NNZ * 4 + vals + 3 * (pl.MAX_CH + 1) * iw
              + (2 if getattr(pl, "rp16", False) else 4) * pl.MAX_SLOTS + 3 * pl.MAX_CH * iw + 2 * pl.NR * iw
              + pl.MAX_LOC * 4 * (2 if pl.valued else 1)
              + (pl.MAX_CH * iw if getattr(pl, "need_d", None) is not None else 0))
    z = pl.MAX_SLOTS * 4
    x_home = pl.MAX_X * 4 + ((pl.MAX_X + pl.MAX_CH + 1) * iw if pl.xtab else 0)      # x_local, x_pos, x_seg
    y_home = (pl.MAX_Y * 4 + (pl.MAX_Y + pl.MAX_CH + 1) * iw                          # y_local, y_pos, y_seg
              + (pl.MAX_Y * iw if getattr(pl, "ydst", False) else 0))                  # y_dst (YDST)
    buf = 3 * pl.CHUNK * 4
    tb = 3 * (2 + ts) * 4
    nb_ = int(getattr(pl, "NB", 1))
    if getattr(pl, "mirror", False):
        batch = nb_ * pl.MAX_X * 4 + (nb_ - 1) * pl.MAX_X * 4 + (pl.MAX_Y * 4 if getattr(pl, "mval", False) else 4)
    else:
        batch = (nb_ - 1) * (pl.MAX_X + pl.MAX_Y) * 4
    total = bytes_per_pe(pl, ts)
    small = total - (tables + z + x_home + y_home + buf + tb + batch)               # y_half, x_half, y_pack
    assert 12 <= small <= 12 + 4 * (pl.MAX_X + 2 * pl.MAX_Y), small
    return dict(tables=tables, z=z, x_home=x_home, y_home=y_home, buf=buf, tb=tb, small=small, total=total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default=None, help="an UP build directory (artifact_path.json, schedule.npz); "
                    "without it, the matrix and plan options of compile_dld.py (e.g. --preset tiny --S 8)")
    add_plan_args(ap)
    add_matrix_args(ap)
    ap.add_argument("--down-classes", default="tail", help="class map of the DOWN plan without a placement")
    ap.add_argument("--down-schedule", default=None, help="down_schedule.npz of down_place.py: a placement of the "
                    "DOWN half (classes in the DOWN system's row order); replaces --down-classes")
    ap.add_argument("--chunks", default="1024,512")
    ap.add_argument("--budget", type=int, default=36_000)
    ap.add_argument("--work", default=".", help="where fused_schedule.npz goes")
    ap.add_argument("--fused-chunks", default="0", help="CHUNK values of the one-system plan (0 = fit the budget)")
    ap.add_argument("--fused-rp16", type=int, default=None, help="rp16 of the one-system plan (default: the build's)")
    ap.add_argument("--fused-rounds", default="seq", choices=["seq", "asap"],
                    help="rounds of the 2K system. seq (default): the UP plan's rounds, then the DOWN plan's (the "
                         "same number of rounds). asap: every row in its earliest round (rounds_for on the 2K "
                         "system, the schedule of the first fused builds): a DOWN row whose node has a low UP "
                         "level then shares its round, and so its piece, with UP rows, and the piece waits for the "
                         "DOWN row's weight, which comes from an unrelated class: every thin round of chr21 took "
                         "5-7 k cycles in place of 1.3-3 k (lane model and wafer: 153 k against 49 k + 81 k)")
    # --same-homes (an option of compile_dld.py, added by add_plan_args): here it gives every output row a class of
    # its own inside its input's lane (dld_plan.paired_homes) and writes those classes into the schedule
    ap.add_argument("--same-from", default=None, help="a fused_schedule.npz: apply --same-homes to it (only the "
                    "output rows' classes and rounds change), write --work/fused_schedule.npz and stop")
    ap.add_argument("--same-lanes", type=int, default=0, help="--same-homes: put the samples' inputs into this many "
                    "lanes (PE rows) in the middle of the grid; with --same-words 2 the host regions cover half the "
                    "PE rows")
    ap.add_argument("--same-lanes-at", type=int, default=None, help="--same-lanes: the first lane (default: "
                    "the middle of the grid)")
    ap.add_argument("--same-slack", type=int, default=1, help="--same-homes: extra rounds between an output row and "
                    "its latest input from another class (default 1: the row's piece then does not wait for a "
                    "value that crosses the wafer; chr21 on the CS-3 118,971 cycles against 125,866 with 0)")
    ap.add_argument("--lane-files-from", default=None, help="a fused_schedule.npz: only write the 2K system in level "
                    "order (--work/fused_lo_A.npz, fused_lo_cutoffs.npy, fused_lo_schedule.npz) for "
                    "'lane_fit.py predict', the model of the kernel's cycles, and stop")
    args = ap.parse_args()
    if args.build:
        a = json.load(open(os.path.join(args.build, "artifact_path.json")))
        mcfg, pcfg0 = dict(a["matrix"]), dict(a["plan"])
    else:
        mcfg, pcfg0 = matrix_cfg(args), plan_cfg(args)
    pcfg0.pop("same_homes", None)                      # the plans of the two halves have their own homes
    pcfg0.pop("same_words", None)
    S, G = int(pcfg0["S"]), int(pcfg0["G"])
    if args.same_from:
        # --same-homes for a schedule that exists: only the classes and rounds of the output rows change
        from dld_plan import paired_homes
        t0 = time.perf_counter()
        sf = build_system(dict(mcfg, down=False, fused=True, fused_scale=None))
        z = np.load(args.same_from, allow_pickle=False)
        K2 = sf["K"]
        assert len(z["pi"]) == K2
        pi2, rnd2, sinfo = paired_homes(sf["N"], z["pi"].astype(np.int64), z["rnd"].astype(np.int64), S, sf["y_rows"],
                                        K2 - 1 - np.arange(K2, dtype=np.int64), slack=args.same_slack)
        os.makedirs(args.work, exist_ok=True)
        sched = os.path.join(args.work, "fused_schedule.npz")
        np.savez(sched, pi=pi2.astype(np.int32), rnd=rnd2.astype(np.int32),
                 spec=f"{str(z['spec'])}, same homes (slack {args.same_slack})")
        print(f"same homes on {args.same_from}: {sinfo['range'][1]} classes from {sinfo['range'][0]}; "
              f"{sinfo['moved']:,} output rows changed class, {sinfo['later']:,} are in a later round; rounds "
              f"{int(rnd2.max()) + 1} -> {sched} ({time.perf_counter() - t0:.0f} s)")
        return
    if args.lane_files_from:
        import scipy.sparse as sp
        from down_place import level_order
        t0 = time.perf_counter()
        sf = build_system(dict(mcfg, down=False, fused=True, fused_scale=None))
        z = np.load(args.lane_files_from, allow_pickle=False)
        pi2, rnd2 = z["pi"].astype(np.int64), z["rnd"].astype(np.int64)
        assert len(pi2) == sf["K"], (len(pi2), sf["K"])
        A, cut, q = level_order(sf["N"], sf["height"])
        os.makedirs(args.work, exist_ok=True)
        fa, fc, fs = (os.path.join(args.work, n) for n in ("fused_lo_A.npz", "fused_lo_cutoffs.npy",
                                                           "fused_lo_schedule.npz"))
        sp.save_npz(fa, sp.csr_matrix((np.ones(A.nnz, dtype=np.int8), A.indices, A.indptr), shape=A.shape))
        np.save(fc, cut)
        np.savez(fs, pi=pi2[q].astype(np.int32), rnd=rnd2[q].astype(np.int32), spec=str(z["spec"]), K=sf["K"])
        print(f"2K system in level order: K={sf['K']:,} nnz={A.nnz:,} levels={len(cut) - 1}, rounds "
              f"{int(rnd2.max()) + 1} -> {fa}, {fc}, {fs} ({time.perf_counter() - t0:.0f} s)\n"
              f"  python3 lane_fit.py predict {fa} {fc} {fs} --build sdk210 --chunk <CHUNK>")
        return
    print(f"UP {os.path.basename(os.path.normpath(args.build)) if args.build else 'plan from the options'}: "
          f"S={S} G={G} classes={pcfg0['classes']}")
    print(f"gate 1 (fabric): layout.csl sets its routes from S and G alone (no table enters a route); UP and DOWN "
          f"plans use G={G} -> the same routes, colors 0-4 and queues 2-6 serve both solves")
    maps = None
    for chunk in [int(c) for c in args.chunks.split(",")]:
        t0 = time.perf_counter()
        pu = dict(pcfg0, chunk=chunk, y_range=False)
        pu.pop("schedule_md5", None)
        if pu.get("schedule") and args.build:
            pu["schedule"] = os.path.join(args.build, "schedule.npz")
        pu.pop("y_tail_range", None)
        su, plu, ts = make_plan(dict(mcfg, down=False), pu, log=lambda *_: None, verbose=False)
        K = su["K"]
        ym = np.asarray(su["y_rows"], dtype=bool) if su.get("y_rows") is not None else np.ones(K, dtype=bool)
        pi_up = np.asarray(plu.pi, dtype=np.int64)
        up = parts(plu, ts)
        n_b = int((np.diff(su["N"].indptr) == 0).sum())
        del su
        pd = dict(pcfg0, chunk=chunk, schedule=args.down_schedule,
                  classes=("sched:down-place" if args.down_schedule else args.down_classes), y_order="plan",
                  y_range=False)
        pd.pop("schedule_md5", None)
        pd.pop("y_tail_range", None)
        sd, pld, ts2 = make_plan(dict(mcfg, down=True), pd, log=lambda *_: None, verbose=False)
        assert plu.G == pld.G == G
        pi_dn = np.asarray(pld.pi, dtype=np.int64)
        dn = parts(pld, ts2)
        del sd
        if maps is None:
            maps = (pi_up.copy(), pi_dn.copy())
            rnds = (np.asarray(plu.rnd, dtype=np.int64).copy(), np.asarray(pld.rnd, dtype=np.int64).copy())
        # the mutation nodes: UP row i is DOWN row K-1-i
        rows = np.flatnonzero(ym)
        pe = pi_dn[K - 1 - rows] * S + pi_up[rows]
        cnt = np.bincount(pe, minlength=S * S)
        M = int(cnt.max())
        q = np.percentile(cnt, [50, 90, 99, 99.9])
        print(f"\nCHUNK={chunk} ({time.perf_counter() - t0:.0f} s): UP {up['total']:,} B/PE (tables {up['tables']:,}, "
              f"MAX_NNZ {plu.MAX_NNZ}, MAX_CH {plu.MAX_CH}, NR {plu.NR}); DOWN {dn['total']:,} B/PE (tables "
              f"{dn['tables']:,}, MAX_NNZ {pld.MAX_NNZ}, MAX_CH {pld.MAX_CH}, NR {pld.NR}, x homes {pld.MAX_X})")
        print(f"gate 3 (placement): {len(rows):,} mutation values on the PE (row pi_down, column pi_up): mean "
              f"{len(rows) / (S * S):.2f}, median {q[0]:.0f}, 90 % {q[1]:.0f}, 99 % {q[2]:.0f}, 99.9 % {q[3]:.0f}, "
              f"max M = {M}; PEs over 64: {int((cnt > 64).sum()):,}, over 256: {int((cnt > 256).sum()):,}; "
              f"empty {int((cnt == 0).sum()):,}")
        ncls = np.bincount(pi_up[rows], minlength=S)
        print(f"         for comparison, a class holds {int(ncls.max()):,} of them at most (the diagonal PE cannot "
              f"keep them: {int(ncls.max()) * 4:,} B)")
        for label, m in (("values where UP leaves them", M),):
            mid = m * 4 * 4 + (plu.MAX_CH + 1 + pld.MAX_CH + 1) * 4      # value, scale, capture pos, inject pos; segs
            fused = (up["tables"] + dn["tables"] + max(up["z"], dn["z"]) + up["x_home"] + dn["y_home"] + mid
                     + max(up["buf"], dn["buf"]) + up["tb"] + up["small"])
            print(f"gate 2 (memory, {label}): tables {up['tables']:,} + {dn['tables']:,}, work {max(up['z'], dn['z']):,}"
                  f", b homes {up['x_home']:,}, output homes {dn['y_home']:,}, mutation values {mid:,} "
                  f"({m} x 16 B), buffers {max(up['buf'], dn['buf']):,}, timing {up['tb']:,} = {fused:,} B/PE "
                  f"-> {'fits' if fused <= args.budget else 'DOES NOT FIT'} {args.budget:,} (before the added code)")
        io_now = (n_b + len(rows)) * 4 + (len(rows) + n_b) * 4
        print(f"link, useful bytes per G D G^T application: now UP in {n_b * 4e-6:.2f} + out {len(rows) * 4e-6:.2f}, "
              f"DOWN in {len(rows) * 4e-6:.2f} + out {n_b * 4e-6:.2f} = {io_now * 1e-6:.2f} MB; fused "
              f"{2 * n_b * 4e-6:.2f} MB ({io_now / (2 * n_b * 4):.1f}x less)")

    # 4. one system of 2K rows on the unchanged solver
    dn_name = "placed (down_place.py)" if args.down_schedule else args.down_classes
    plu = pld = None                                    # free the two plans before the large one
    t0 = time.perf_counter()
    mf = dict(mcfg, down=False, fused=True, fused_scale=getattr(args, "fused_scale", None))
    sf = build_system(mf)
    pi2 = np.concatenate(maps)
    lanes_txt = ""
    if args.same_lanes:
        # the samples' inputs (UP's b rows) into H lanes in the middle of the grid, so that with --same-homes the
        # regions of the host cover only H PE rows (--same-words samples per PE); their consumers keep their classes
        H = int(args.same_lanes)
        r0 = (S - H) // 2 if args.same_lanes_at is None else int(args.same_lanes_at)
        assert 0 <= r0 and r0 + H <= S, (r0, H, S)
        src = np.flatnonzero(np.asarray(sf["b_rows"], dtype=bool))
        pi2 = pi2.copy()
        pi2[src] = r0 + (pi2[src] * H) // S
        lanes_txt = f", inputs in lanes {r0}..{r0 + H - 1}"
        print(f"same lanes: {len(src):,} input rows moved into {H} lanes from {r0}")
    rnd_asap = rounds_for(sf["N"], pi2, sf["height"], "round")
    if args.fused_rounds == "seq":
        K1 = len(maps[0])
        ru = rnds[0]
        if args.same_lanes:
            # the UP half's own rounds, raised only where a moved input now reaches its consumer across classes
            # (UP rows depend on UP rows only)
            fl = np.concatenate([rnds[0], np.zeros(len(pi2) - K1, dtype=np.int64)])
            ru = rounds_for(sf["N"], pi2, sf["height"], "round", floor=fl)[:K1]
            print(f"same lanes: {int((ru > rnds[0]).sum()):,} UP rows later than in the UP schedule; UP rounds "
                  f"{int(rnds[0].max()) + 1} -> {int(ru.max()) + 1}")
        nru = int(ru.max()) + 1
        rnd2 = np.concatenate([ru, nru + rnds[1]])
        # every weight goes from an UP row (round < nru) to a DOWN row (round >= nru); the other edges keep the
        # rounds of the plan they come from. No row may be earlier than its earliest round:
        assert (rnd2 >= rnd_asap).all(), "sequential rounds: a row before its earliest round"
        print(f"rounds of the 2K system: UP's {nru}, then DOWN's {int(rnds[1].max()) + 1} (the earliest-round "
              f"schedule has {int(rnd_asap.max()) + 1}; {int((rnd2 > rnd_asap).sum()):,} rows are later than their "
              f"earliest round)")
    else:
        rnd2 = rnd_asap
    same = ""
    if args.same_homes:
        from dld_plan import paired_homes
        K2 = sf["K"]
        pi2, rnd2, sinfo = paired_homes(sf["N"], pi2, rnd2, S, sf["y_rows"], K2 - 1 - np.arange(K2, dtype=np.int64),
                                        slack=args.same_slack, words=int(getattr(args, "same_words", 1) or 1))
        same = f", same homes (slack {args.same_slack}" + (f", {sinfo['words']} words per PE" if sinfo["words"] > 1
                                                         else "") + ")" + lanes_txt
        print(f"same homes: {sinfo['words']} word(s) per PE, PE rows {sinfo['rows'][0]}..{sum(sinfo['rows']) - 1}")
        print(f"same homes: every output row in a class of its own inside its input's lane: {sinfo['range'][1]} "
              f"classes from {sinfo['range'][0]}; {sinfo['moved']:,} output rows changed class, {sinfo['later']:,} "
              f"are in a later round; rounds {int(rnd2.max()) + 1}")
    os.makedirs(args.work, exist_ok=True)
    sched = os.path.join(args.work, "fused_schedule.npz")
    np.savez(sched, pi=pi2.astype(np.int32), rnd=rnd2.astype(np.int32),
             spec=f"fused: UP {pcfg0['classes']} + DOWN {dn_name}, "
                  + ("rounds UP then DOWN" if args.fused_rounds == "seq" else "rounds of the 2K system") + same)
    print(f"\none system ({sf['kind']}): K={sf['K']:,} nnz={sf['nnz']:,} heights={int(sf['height'].max()) + 1}, "
          f"rounds {int(rnd2.max()) + 1} -> {sched} ({time.perf_counter() - t0:.0f} s)")
    del sf
    for chunk in [int(c) for c in args.fused_chunks.split(",")]:
        t0 = time.perf_counter()
        pf = dict(pcfg0, chunk=chunk, schedule=sched, balance_io=False, mem_budget=args.budget)
        pf.pop("schedule_md5", None)
        pf.pop("y_tail_range", None)
        pf["y_tail"] = False
        pf["y_range"] = bool(getattr(args, "y_range", False))     # few outputs: the y read over a column range
        if args.same_homes:
            pf.update(same_homes=True, y_range=False, x_cols=0, same_words=int(getattr(args, "same_words", 1) or 1))
        if args.fused_rp16 is not None:
            pf["rp16"] = int(args.fused_rp16)
        _s, plf, tsf = make_plan(mf, pf, log=lambda *_: None, verbose=False)
        del _s
        tot = bytes_per_pe(plf, tsf)
        print(f"one-system plan, CHUNK={plf.CHUNK}{' (chosen to fit)' if chunk == 0 else ''} "
              f"({time.perf_counter() - t0:.0f} s): {tot:,} B/PE -> {'fits' if tot <= args.budget else 'DOES NOT FIT'} "
              f"{args.budget:,}")
        print(describe(plf))


if __name__ == "__main__":
    main()
