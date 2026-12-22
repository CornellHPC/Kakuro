#!/usr/bin/env python3
"""mir_run.py — T_op of a mirror build (the stored-once operator, dld_solve of compile_dld.py --mirror) from the twin.

    python3 mir_run.py <dir of mir_prep.py> --costs-up cu.npz --costs-dn cd.npz --start <start.npz of a start_model fit>
                       --t1 <members>,<leaders> [--nolog] [--set k=v,..] [--set-dn k=v,..] [--threads 16]
                       [--events] [--dn-from-chip [--skip-up]] [--chip-total N] [--out res.npz] [--tag name]
                       [--align ALIGNX,ALIGN] [--save-up-log f.npz] [--save-dn-log f.npz]

Two passes of the same engine (twin_sim.c), one per half (twin_logic.h, Tab.mode):
    pass 1  UP: the square solve; a PE's end is its ev(14, 1) (down_begin)
    pass 2  DOWN in the transposed frame (mir_prep.py: dn_tables.npz), every PE started at its own UP end. Rows of the
            frame are the chip's PE columns: the column reduce runs along them (die boundaries DIE_Y), the row
            multicast across them (DIE_X).
A PE runs one half at a time and the halves use different colors and (perpendicular) links, so the two passes do not
share anything but each PE's hand-over time. T_op = max over PEs of (UP end + DOWN duration), each from the PE's
own start stamp, as the driver reports it. The PE without the aligned wait (want = 0: the north-east corner) stamps
slot 0 at its launch: its init (T1) is inside its total.

Start field: start_model.field with the launch function of --start (the parent's fit) and --t1 (cycles from the
launch stamp to the first poll of the wait for a PE that zeroes its buffers at the launch / one that does not; the
logged build's values, measured by a script not in this tree). --nolog: the build without the event log: every ev() out of every path (ev_sim = 0), T1
less the launch's prof_reset + ev(14, 0) (--t1-nolog-less, default 25 + ev_log).
--events: the twin's events against the chip's, per half (logged build). --dn-from-chip: pass 2 from the chip's own
UP ends (DOWN alone; --skip-up: without pass 1).
--set-dn: constants of pass 2 only. The DOWN half's streams run along the other axis of the wafer, and a hop is not
the same on both: the reduce's leader hop (27 PEs) is 68.5 cycles along a PE row (UP) and 63.5 along a PE column
(DOWN), the multicast 54 per 27 PEs along a column (UP) and 58-60 along a row (DOWN) (mir_hop.py on the profiled
logs): 2.15 cycles per hop east-west, 2.0 north-south. Pass 2 therefore takes hop=2.15,lat_hop_x100=200 by default
(--iso: the UP constants on both axes).
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evlog as E                                                   # noqa: E402
import start_model as SM                                            # noqa: E402
import twin as TW                                                   # noqa: E402
import twin_replay as TR                                            # noqa: E402
from mir_prep import tr                                             # noqa: E402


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
    cu, cd = arg("--costs-up"), arg("--costs-dn")
    startp = arg("--start")
    t1 = arg("--t1")
    less = arg("--t1-nolog-less", None, float)
    over = TW.parse_set(arg("--set", ""))
    over_dn = TW.parse_set(arg("--set-dn", ""))
    threads = arg("--threads", 16, int)
    outp = arg("--out")
    tag = arg("--tag", "")
    chip_total = arg("--chip-total", None, float)
    nolog, events, dn_chip = flag("--nolog"), flag("--events"), flag("--dn-from-chip")
    skip_up = flag("--skip-up")                       # with --dn-from-chip: pass 2 only
    iso = flag("--iso")
    sdn = arg("--save-dn-log")                        # the twin's DOWN events (transposed frame, evlog.SimLog)
    sup = arg("--save-up-log")
    al = arg("--align")                               # ALIGNX,ALIGN for a build without the aligned wait: its T_op
                                                      # from an aligned start (what pca_model.py calls T_op)
    d = sys.argv[1]
    t0 = time.perf_counter()
    ut, up = E.load_tables(os.path.join(d, "up_tables.npz"))
    dt, dp = E.load_tables(os.path.join(d, "dn_tables.npz"))
    S, G = up["S"], up["G"]
    n = S * S
    cp = up["cparams"]
    Mu, Md = TR.load_model(cu), TR.load_model(cd)
    over["threads"] = threads
    ev_log = float(over.get("ev_log", TW.PAR["ev_log"]))
    hf = float(over.get("ev_head", TW.PAR["ev_head"])) / ev_log
    if nolog:
        over["ev_sim"] = 0.0
    # ---- the start field
    T1, T1L = (float(v) for v in t1.split(","))
    if nolog:
        less = (25.0 + ev_log) if less is None else less
        T1, T1L = T1 - less, T1L - less
    z = np.load(startp)
    ax, sx = (float(z["ax0"]), float(z["sx"])) if "sx" in z.files else (2.2, 0.0)
    alignx, aligny = int(cp["ALIGNX"]), int(cp["ALIGN"])
    if al:
        alignx, aligny = (int(v) for v in al.split(","))
    o = SM.field(S, G, alignx, aligny, T1, T1L, float(z["P"]), z["F"], ax, float(z["dl"]), sx=sx)
    want = SM.want_of(S, alignx, aligny)
    delta0 = np.where(want == 0, T1, 0.0)             # the PE without the wait: its launch stamp is its slot 0
    chipf = os.path.join(d, "chip_halves.npz")
    ch = np.load(chipf) if os.path.exists(chipf) else None
    print(f"mir_run.py {d} tag {tag} nolog {nolog} set {json.dumps(over)} set-dn {json.dumps(over_dn)} T1 {T1:.0f}/{T1L:.0f} "
          f"costs {cu} {cd}; PEs without the wait: {int((want == 0).sum())}"
          + (f"; chip delta0 {ch['delta0'][want == 0].tolist()}" if ch is not None else ""))
    # ---- pass 1: UP
    o1 = dict(over)
    o1.update(start_frac=1.0 + hf, fin_frac=1.0)
    Lu = E.load(os.path.join(d, "up_log.npz")) if (events and not nolog) else None
    if skip_up:
        assert dn_chip
        res1 = dict(o=o - o.min() + 8.0, end=(ch["t_dn"] - ch["delta0"]).astype(np.float64),
                    rounds=np.zeros((n, 1), np.float32))
    else:
        pu = (Lu.ids.shape[0] + 64) if Lu is not None else ((up["MAX_CH"] * 12 + 64) if sup else 0)
        res1 = TW.simulate(ut, up, Mu, over=o1, o=o, prof=pu)
        if sup:
            TW.save_log(sup, res1)
    end1 = res1["end"]
    if Lu is not None and not skip_up:
        print("---- UP half, the twin's events against the chip's")
        TW.compare(res1, Lu, ut)
    # ---- pass 2: DOWN, transposed frame, every PE from its UP end
    if dn_chip:
        assert ch is not None and not nolog
        start2 = res1["o"] + (ch["t_dn"] - ch["delta0"])
    else:
        start2 = res1["o"] + end1
    o2 = dict(over)
    if not iso:
        o2.update(hop=2.15, lat_hop_x100=200)
    o2.update(over_dn)
    o2.update(start_frac=1.0, fin_frac=3.0 - hf)
    Ld = E.load(os.path.join(d, "dn_log.npz")) if (events and not nolog) else None
    pd_ = (Ld.ids.shape[0] + 64) if Ld is not None else ((dp["MAX_CH"] * 12 + 64) if sdn else 0)
    res2 = TW.simulate(dt, dp, Md, over=o2, o=tr(start2, S), prof=pd_)
    if sdn:
        TW.save_log(sdn, res2)
    end2 = tr(res2["end"], S)                         # back to the chip's PE index
    if Ld is not None:
        print("---- DOWN half (transposed frame), the twin's events against the chip's")
        TW.compare(res2, Ld, dt)
    up_end = (ch["t_dn"] - ch["delta0"]).astype(np.float64) if (dn_chip and ch is not None) else end1
    tot = up_end + end2 + delta0
    b = int(np.nanargmax(tot))
    print(f"TWIN  UP end (ev(14, 1)): max {np.nanmax(end1):,.0f} mean {np.nanmean(end1):,.0f} min {np.nanmin(end1):,.0f}; DOWN "
          f"(ev(14, 1) -> stamp(1)): max {np.nanmax(end2):,.0f} mean {np.nanmean(end2):,.0f}; T_op = max over PEs "
          f"{np.nanmax(tot):,.0f} at ({b // S},{b % S}), mean {np.nanmean(tot):,.0f}")
    line = (f"MIR,{os.path.basename(os.path.abspath(d))},tag={tag},nolog={int(nolog)},up_max={np.nanmax(end1):.0f},"
            f"up_mean={np.nanmean(end1):.0f},dn_max={np.nanmax(end2):.0f},dn_mean={np.nanmean(end2):.0f},"
            f"t_op={np.nanmax(tot):.0f},t_op_mean={np.nanmean(tot):.0f}")
    if ch is not None and not nolog:
        cu_, cd_ = (ch["t_dn"] - ch["delta0"]).astype(np.float64), (ch["end"] - ch["t_dn"]).astype(np.float64)
        ce = ch["end"].astype(np.float64)
        pc = lambda a, b_: 100.0 * (a / b_ - 1.0)     # noqa: E731
        print(f"CHIP  UP end: max {cu_.max():,.0f} mean {cu_.mean():,.0f}; DOWN: max {cd_.max():,.0f} mean {cd_.mean():,.0f}; "
              f"launch total {int(ch['launch_total']):,} (launches of the step: {np.asarray(ch['window_totals']).tolist()})")
        de1, de2, det = end1 - cu_, end2 - cd_, tot - ce
        print(f"twin - chip: UP end max {pc(np.nanmax(end1), cu_.max()):+.2f} % mean {pc(np.nanmean(end1), cu_.mean()):+.2f} % "
              f"(per PE sd {np.nanstd(de1):.0f}, p1/50/99 {np.nanpercentile(de1, [1, 50, 99]).round(0).tolist()}); DOWN max "
              f"{pc(np.nanmax(end2), cd_.max()):+.2f} % mean {pc(np.nanmean(end2), cd_.mean()):+.2f} % (per PE sd "
              f"{np.nanstd(de2):.0f}, p1/50/99 {np.nanpercentile(de2, [1, 50, 99]).round(0).tolist()}); T_op "
              f"{pc(np.nanmax(tot), ce.max()):+.2f} % mean {pc(np.nanmean(tot), ce.mean()):+.2f} % (per PE sd "
              f"{np.nanstd(det):.0f})")
        nb = 8
        e = np.linspace(0, S, nb + 1).astype(int)
        for nm, v in (("UP end", de1), ("DOWN", de2)):
            print(f"   {nm}, twin - chip, mean over {nb} x {nb} blocks (rows: px low -> high; columns: py low -> high)")
            m = v.reshape(S, S)
            for i in range(nb):
                print("      " + " ".join(f"{np.nanmean(m[e[i]:e[i + 1], e[j]:e[j + 1]]):+6.0f}" for j in range(nb)))
        line += (f",chip_up_max={cu_.max():.0f},chip_dn_max={cd_.max():.0f},chip_total={ce.max():.0f},"
                 f"err_up={pc(np.nanmax(end1), cu_.max()):+.2f},err_dn={pc(np.nanmax(end2), cd_.max()):+.2f},"
                 f"err_total={pc(np.nanmax(tot), ce.max()):+.2f}")
    elif chip_total:
        line += f",chip_total={chip_total:.0f},err_total={100.0 * (np.nanmax(tot) / chip_total - 1.0):+.2f}"
    print(line + f",wall={time.perf_counter() - t0:.0f}s")
    if outp:
        np.savez(outp, end_up=end1.astype(np.float32), end_dn=end2.astype(np.float32), o=res1["o"].astype(np.float32),
                 total=tot.astype(np.float32), rounds_up=res1["rounds"])
        print(f"saved {outp}")


if __name__ == "__main__":
    main()
