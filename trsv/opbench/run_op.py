#!/usr/bin/env cs_python
"""
run_op.py — driver of the op-level microbenchmark (pe_program.csl). For every (mode, n): writes cfg and the
source / local vectors on the 3 x 3 grid, launches run_bench, reads the centre's stamps and the sink's vector,
checks the arithmetic, prints cycles per element. See compile_op.py, launch_op.py.
"""
import argparse
import json
import sys

import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--cmaddr", default=None)
ap.add_argument("--ns", default="64,256,1024")
ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--wait", type=int, default=300, help="centre PE idle loop before issuing")
ap.add_argument("--modes", default="5,6,1,2,3,4,8,12,20,22")
ap.add_argument("--ms", default="32,128,512", help="modes 30-32: nonzeros of the piece on the centre")
ap.add_argument("--bs", default="64,128,256", help="mode 31: block sizes")
ap.add_argument("--ls", default="1,2,4,8,16", help="modes 26, 27: run lengths")
ap.add_argument("--slow", default="4", help="modes 50-53: words per loop pass of the slow SEG / LEAD sources")
args = ap.parse_args()
sys.stdout.reconfigure(line_buffering=True)
with open(f"{args.name}/out.json", encoding="utf-8") as f:
    P = json.load(f)["params"]
NMAX, HAS_ZERO, FK = int(P["NMAX"]), int(P["HAS_ZERO"]), int(P["FK"])
print(f"opbench: NMAX={NMAX} HAS_ZERO={HAS_ZERO} FK={FK} FMAX={P['FMAX']} FINIT={P['FINIT']}")

r = SdkRuntime(args.name, cmaddr=args.cmaddr, suppress_simfab_trace=True)
r.load()
r.run()
W, H = 3, 3


def h2d(name, arr, L):
    r.memcpy_h2d(r.get_id(name), arr, 0, 0, W, H, L, streaming=False, order=MemcpyOrder.COL_MAJOR,
                 data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)


def d2h(name, L, dt=np.float32):
    out = np.zeros(L * W * H, dtype=dt)
    r.memcpy_d2h(out, r.get_id(name), 0, 0, W, H, L, streaming=False, order=MemcpyOrder.COL_MAJOR,
                 data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
    return out.reshape(L, W * H)            # [element, pe], pe = px * H + py


pe = lambda px, py: px * H + py
CENTRE, WEST, EAST, NORTH, SOUTH = pe(1, 1), pe(0, 1), pe(2, 1), pe(1, 0), pe(1, 2)

NAME = {1: "leader, 2 sequential passes", 2: "leader, FIFO combine (concurrent)", 3: "leader seq + col sink",
        4: "leader FIFO + col sink", 5: "member", 6: "member + col sink", 8: "member, .zero on output",
        12: "filtered multicast: centre CE", 20: "@fmovs(mem, 0.0)", 21: "@fmovs(mem, mem)",
        22: "@map scatter_add", 23: "while scatter_add", 25: "DSD op per nonzero (.index)",
        26: "runs: 1 source -> L slots", 27: "runs: L sources -> 1 slot",
        30: "apply: receive piece, then @map", 31: "apply: sub-block ring", 32: "apply: data task per value",
        33: "column receive alone"}


def bo_tables(slot, pos):
    """The byte-offset form the @map modes read (the DLD kernel's): slot <- slot*4 | (pos*4) << 16 (a u32's
    bits in the i32 table), pos <- pos*4 (the pack's store offset). Element indices < NMAX <= 16384."""
    s, p = slot.astype(np.uint32), pos.astype(np.uint32)
    assert s.max(initial=0) < 16384 and p.max(initial=0) < 16384
    return ((s << np.uint32(2)) | (p << np.uint32(18))).view(np.int32), (p << np.uint32(2)).view(np.int32)


def apply_case(mode, n, m, B, rng):
    """Tables for the column-apply modes: m nonzeros z[slot] += x[pos], pos in [0, n); expected accumulator."""
    p = rng.integers(0, n, m)
    sl = rng.integers(0, NMAX, m)
    x = 1024.0 + np.arange(NMAX, dtype=np.float64)
    exp = np.ones(NMAX)
    np.add.at(exp, sl, x[p])
    slot = np.zeros(NMAX, dtype=np.int32)
    pos = np.zeros(NMAX, dtype=np.int32)
    seg = np.zeros(NMAX + 1, dtype=np.int32)
    if mode == 30:
        slot[:m], pos[:m] = sl, p
    elif mode == 31:
        b = p // B
        o = np.argsort(b, kind="stable")
        slot[:m], pos[:m] = sl[o], (b[o] % 2) * B + p[o] % B
        seg[:n // B + 1] = np.searchsorted(b[o], np.arange(n // B + 1))
    else:
        o = np.argsort(p, kind="stable")
        slot[:m] = sl[o]
        seg[:n + 1] = np.searchsorted(p[o], np.arange(n + 1))
    return slot, pos, seg, exp.astype(np.float32)
rows = []


def u32d(a, b):
    """b - a on the low 32 bits of the clock."""
    return int((int(b) - int(a)) & 0xFFFFFFFF)


CONT_BASE = {40: 33, 41: 5, 42: 6, 43: 2, 44: 4, 45: 34, 48: 35, 50: 5, 51: 6, 52: 2, 53: 4,
             54: 7, 55: 9, 56: 7, 57: 9, 58: 10}
SLOW_MODES = (50, 51, 52, 53, 56, 57)   # the reduce ops' sources feed slower than the centre takes (cfg[3] words per pass)
CONT_NAME = {33: "column receive", 5: "member", 6: "member + col sink", 2: "leader FIFO", 4: "leader FIFO + col sink",
             34: "no stream", 35: "plain send", 7: "diagonal FIFO", 9: "diagonal FIFO + send", 10: "send + col sink"}
# the centre's work: mode = 100 * kind + (40..48). Counts per kind (kind 0: --ms)
KIND_NAME = {0: "@map add", 1: "@map store", 2: "zero x1024", 3: "loop", 4: "ev()", 5: "@map add x2", 6: "@map add off"}
PAIR_OFF = 2            # kinds 5 / 6: the table offset given at run time (cfg[5]), as apply_chunk's nz_seg[cc]
KIND_MS = {1: (128, 512), 2: (2, 8), 3: (64, 256), 4: (32, 128)}


def contention(mode, kind=0):
    """Modes 40-44, 48: a stream load (base mode) with work of mc units run by the centre right after the issue
    (kind 0: an @map of mc nonzeros). mc = 0 is the stream alone; the @map alone is mode 22. Every stamp of every
    repetition is printed."""
    base = CONT_BASE[mode]
    slows = [int(v) for v in args.slow.split(",")] if mode in SLOW_MODES else [0]
    for slow, n in ((sl, int(v)) for sl in slows for v in args.ns.split(",")):
        n = min(n, NMAX)
        if slow:
            n -= n % slow
        for mc in ([0] if kind == 0 else []) + [min(int(v), NMAX - PAIR_OFF) & ~1 if kind in (5, 6) else min(int(v), NMAX)
                                                 for v in (args.ms.split(",") if kind in (0, 5, 6) else KIND_MS[kind])]:
            recs, ok = [], True
            for rep in range(args.reps):
                rng = np.random.default_rng(1000 * mode + n + mc)
                src = np.zeros((NMAX, W * H), dtype=np.float32)
                k16 = (np.arange(NMAX) % 16).astype(np.float32)
                src[:, WEST] = 2.0 * (k16 + 1.0)
                src[:, EAST] = 64.0 * (k16 + 1.0)
                src[:, NORTH] = 1024.0 + np.arange(NMAX, dtype=np.float32)
                src[:, CENTRE] = 1.0 + (np.arange(NMAX) % 7)            # the @map's source on the centre
                buf = np.ones((NMAX, W * H), dtype=np.float32)
                buf2 = np.zeros((NMAX, W * H), dtype=np.float32)
                if base == 9:
                    buf2[:, CENTRE] = 5.0 + (np.arange(NMAX) % 13)        # what the centre's plain send carries
                sent2 = buf2[:, CENTRE].copy()
                slot = np.zeros((NMAX, W * H), dtype=np.int32)
                pos = np.zeros((NMAX, W * H), dtype=np.int32)
                slot[:, CENTRE] = rng.integers(0, NMAX, NMAX)
                pos[:, CENTRE] = rng.integers(0, NMAX, NMAX)
                if kind in (5, 6):                                   # a pair's two slots differ (the pair callback's rule)
                    sc = slot[:, CENTRE].copy()
                    eq = sc[0::2] == sc[1::2]
                    sc[1::2][eq] = (sc[1::2][eq] + 1) % NMAX
                    slot[:, CENTRE] = sc
                    exp_acc = np.zeros(NMAX, dtype=np.float32)       # sums of small integers: exact in any order
                    np.add.at(exp_acc, sc[PAIR_OFF:PAIR_OFF + mc], src[pos[PAIR_OFF:PAIR_OFF + mc, CENTRE], CENTRE])
                slot, pos = bo_tables(slot, pos)                     # kinds 0 / 1 read the byte-offset form
                cfg = np.zeros((8, W * H), dtype=np.int32)
                cfg[0, :], cfg[1, :], cfg[2, :], cfg[7, :] = base, n, args.wait, mc
                cfg[6, :] = kind
                cfg[3, :] = slow
                if kind in (5, 6):
                    cfg[5, :] = PAIR_OFF
                    h2d("acc", np.zeros(NMAX * W * H, dtype=np.float32), NMAX)
                tz = np.zeros((16, W * H), dtype=np.uint32)
                for nm, a, ln in (("cfg", cfg, 8), ("src", src, NMAX), ("buf", buf, NMAX), ("buf2", buf2, NMAX),
                                  ("slot", slot, NMAX), ("pos", pos, NMAX)):
                    h2d(nm, a.reshape(-1), ln)
                h2d("times", tz.reshape(-1), 16)
                r.launch("run_bench", nonblock=False)
                t = d2h("times", 16, np.uint32)[:, CENTRE]
                rec = dict(total=u32d(t[0], t[1]))
                if mc:
                    rec["map_start"] = u32d(t[0], t[4])
                    rec["map"] = u32d(t[4], t[5])
                if base in (2, 4, 7, 9):
                    rec["d1"] = u32d(t[0], t[6])
                if base not in (33, 34):
                    rec["d2"] = u32d(t[0], t[7])
                if base in (33, 6, 4, 9, 10):
                    rec["d3"] = u32d(t[0], t[3])
                recs.append(rec)
                if kind in (5, 6):
                    ok = ok and np.array_equal(d2h("acc", NMAX)[:, CENTRE], exp_acc)
                if base in (2, 4):
                    ok = ok and np.array_equal(d2h("buf2", n)[:, SOUTH], 1.0 + src[:n, WEST] + src[:n, EAST])
                elif base in (5, 6):
                    ok = ok and np.array_equal(d2h("buf2", n)[:, SOUTH], 1.0 + src[:n, WEST])
                elif base in (7, 9):
                    ok = ok and np.array_equal(d2h("buf", n)[:, CENTRE], 1.0 + src[:n, WEST] + src[:n, EAST])
                    if base == 9:
                        ok = ok and np.array_equal(d2h("buf2", n)[:, SOUTH], sent2[:n])
                elif base == 10:
                    ok = ok and np.array_equal(d2h("buf2", n)[:, SOUTH], np.ones(n, dtype=np.float32))
                if base in (33, 6, 4, 10):
                    ok = ok and np.array_equal(d2h("buf2", n)[:, CENTRE], src[:n, NORTH])
            keys = list(recs[0].keys())
            line = "  ".join(f"{k} {min(rc[k] for rc in recs)}" for k in keys)
            print(f"mode {mode + 100 * kind:3d} {CONT_NAME[base]:22s}{' slow %d' % slow if slow else ''} + {KIND_NAME[kind]:10s} n={n:5d} mc={mc:4d}: {line}   reps "
                  + " | ".join(",".join(str(rc[k]) for k in keys) for rc in recs) + f" {'OK' if ok else 'BAD'}")
            rows.append(f"c{base}{'s%d' % slow if slow else ''}k{kind}n{n}m{mc}=" + "/".join(str(min(rc[k] for rc in recs)) for k in keys))


def ev_cost(modes=(46, 47)):
    """Mode 46: ev() alone; mode 47: task switch; mode 49: the merged DLD kernel's windowed ev() (final kernel)."""
    for mode in modes:
        out = []
        for rep in range(max(args.reps, 3)):
            cfg = np.zeros((8, W * H), dtype=np.int32)
            cfg[0, :], cfg[1, :], cfg[2, :] = mode, 5, args.wait
            h2d("cfg", cfg.reshape(-1), 8)
            r.launch("run_bench", nonblock=False)
            t = d2h("times", 16, np.uint32)[:, CENTRE]
            if mode in (46, 49):
                pb = d2h("pbuf", 64, np.uint32)[:, CENTRE]
                st = pb[1:32:2].astype(np.int64)
                d = np.diff(st) & 0xFFFFFFFF
                out.append(dict(stamp=u32d(t[8], t[9]), ev16=u32d(t[9], t[10]), deltas=d.tolist(),
                                ids=(pb[0:32:2] >> 12).tolist()))
            else:
                out.append(dict(switch=u32d(t[4], t[7])))
        if mode in (46, 49):
            for o in out:
                print(f"mode {mode} {'ev()' if mode == 46 else 'windowed ev()'}: stamp pair {o['stamp']} cycles; 16 ev() + one stamp {o['ev16']} -> "
                      f"{(o['ev16'] - o['stamp']) / 16:.2f} per ev(); stamp-to-stamp inside the log {o['deltas']} ids {o['ids']}")
            rows.append(("ev16=" if mode == 46 else "evw16=") + "/".join(str(o["ev16"]) for o in out) + ",stamp="
                        + "/".join(str(o["stamp"]) for o in out))
        else:
            print(f"mode 47 task switch (stamp at the end of a task -> stamp at the start of the activated task): "
                  f"{[o['switch'] for o in out]}")
            rows.append("switch=" + "/".join(str(o["switch"]) for o in out))


try:
    for mode in (int(v) for v in args.modes.split(",")):
        if mode % 100 in CONT_BASE:
            contention(mode % 100, mode // 100)
            continue
        if mode in (46, 49):
            ev_cost((46, 47) if mode == 46 else (49,))
            continue
        if mode in (22, 23, 25, 26, 27):
            # the column apply's scatter-add z[slot] += x[pos] on the centre, n nonzeros, checked against numpy
            for n in (int(v) for v in args.ns.split(",")):
                n = min(n, NMAX)
                for L in ((int(v) for v in args.ls.split(",")) if mode in (26, 27) else (1,)):
                    vals, ok = [], True
                    for rep in range(args.reps):
                        rng = np.random.default_rng(1000 * mode + n + L)
                        xs = (1.0 + (np.arange(NMAX) % 7)).astype(np.float32)
                        buf = np.zeros((NMAX, W * H), dtype=np.float32)
                        buf[:, CENTRE] = xs
                        buf2 = np.zeros((NMAX, W * H), dtype=np.float32)
                        slot = np.zeros((NMAX, W * H), dtype=np.int32)
                        pos = np.zeros((NMAX, W * H), dtype=np.int32)
                        sl = rng.integers(0, NMAX - (L if mode == 26 else 0), NMAX)
                        ps = rng.integers(0, NMAX - (L if mode == 27 else 0), NMAX)
                        slot[:, CENTRE], pos[:, CENTRE] = sl, ps
                        if mode == 22:                               # the @map: byte offsets; 23, 25-27: elements
                            slot, pos = bo_tables(slot, pos)
                        cfg = np.zeros((8, W * H), dtype=np.int32)
                        cfg[0, :], cfg[1, :], cfg[2, :], cfg[6, :] = mode, n, args.wait, L
                        for nm, a, ln in (("cfg", cfg, 8), ("buf", buf, NMAX), ("buf2", buf2, NMAX), ("slot", slot, NMAX),
                                          ("pos", pos, NMAX)):
                            h2d(nm, a.reshape(-1), ln)
                        r.launch("run_bench", nonblock=False)
                        t = d2h("times", 2, np.uint32)
                        vals.append(int(t[1, CENTRE]) - int(t[0, CENTRE]))
                        got = d2h("buf2", NMAX)[:, CENTRE]
                        exp = np.zeros(NMAX, dtype=np.float64)
                        if mode == 26:
                            for q in range(n // L):
                                exp[sl[q]:sl[q] + L] += xs[ps[q]]
                        elif mode == 27:
                            for q in range(n // L):
                                exp[sl[q]] += xs[ps[q]:ps[q] + L].sum()
                        else:
                            np.add.at(exp, sl[:n], xs[ps[:n]])
                        ok = ok and np.array_equal(got.astype(np.float64), exp)
                    nnz = (n // L) * L
                    print(f"mode {mode:2d} {NAME[mode]:32s} n={n:5d} L={L:3d}: cycles {min(vals):7d} "
                          f"({min(vals) / nnz:6.2f} per nonzero, {min(vals) / (n // L):7.2f} per op) reps {vals} "
                          f"{'OK' if ok else 'BAD'}")
                    rows.append(f"m{mode}n{n}L{L}={min(vals)}")
            continue
        if mode == 8 and not HAS_ZERO:
            print("mode 8 skipped: HAS_ZERO=0")
            continue
        if mode >= 30:
            for n in (int(v) for v in args.ns.split(",")):
                n = min(n, NMAX)
                for mm in (int(v) for v in args.ms.split(",")):
                    mm = min(mm, NMAX)
                    for B in ((int(v) for v in args.bs.split(",")) if mode == 31 else (0,)):
                        if mode == 31 and (B <= 0 or n % B or 2 * B > NMAX):
                            continue
                        vals, rx, ok = [], [], True
                        for rep in range(args.reps):
                            rng = np.random.default_rng(7 * n + mm + B)
                            sl, ps, sg, exp = apply_case(mode, n, mm, B, rng)
                            src = np.zeros((NMAX, W * H), dtype=np.float32)
                            src[:, NORTH] = 1024.0 + np.arange(NMAX, dtype=np.float32)
                            z = lambda dt: np.zeros((NMAX, W * H), dtype=dt)
                            buf, slot, pos = np.ones((NMAX, W * H), dtype=np.float32), z(np.int32), z(np.int32)
                            seg = np.zeros((NMAX + 1, W * H), dtype=np.int32)
                            slot[:, CENTRE], pos[:, CENTRE], seg[:, CENTRE] = sl, ps, sg
                            if mode != 32:                           # 30 / 31: @map; 32: a loop over element slots
                                slot, pos = bo_tables(slot, pos)
                            cfg = np.zeros((8, W * H), dtype=np.int32)
                            cfg[0, :], cfg[1, :], cfg[2, :], cfg[4, :], cfg[5, :] = mode, n, args.wait, mm, B
                            h2d("cfg", cfg.reshape(-1), 8)
                            h2d("src", src.reshape(-1), NMAX)
                            h2d("buf", buf.reshape(-1), NMAX)
                            h2d("slot", slot.reshape(-1), NMAX)
                            h2d("pos", pos.reshape(-1), NMAX)
                            h2d("seg", seg.reshape(-1), NMAX + 1)
                            r.launch("run_bench", nonblock=False)
                            t = d2h("times", 4, np.uint32)
                            vals.append(int(t[1, CENTRE]) - int(t[0, CENTRE]))
                            if mode == 30:
                                rx.append(int(t[3, CENTRE]) - int(t[0, CENTRE]))
                            got = d2h("buf", NMAX)[:, CENTRE]
                            ok = ok and np.array_equal(got, exp)
                        extra = f" receive {min(rx)}" if rx else ""
                        tag = f"m{mode}n{n}k{mm}" + (f"b{B}" if mode == 31 else "")
                        print(f"mode {mode:2d} {NAME[mode]:32s} n={n:5d} m={mm:4d}" + (f" B={B:4d}" if mode == 31 else " " * 7) +
                              f": cycles {min(vals):7d} ({min(vals) / n:6.2f}/value){extra} reps {vals} {'OK' if ok else 'BAD'}")
                        rows.append(f"{tag}={min(vals)}")
            continue
        for n in (int(v) for v in args.ns.split(",")):
            n = min(n, NMAX)
            if mode == 12:                          # keep the filter's counter in phase between runs
                n -= n % (FK + 1)
            vals = []
            ok = True
            for rep in range(args.reps):
                rng = np.random.default_rng(1000 * mode + n)
                src = np.zeros((NMAX, W * H), dtype=np.float32)
                k16 = (np.arange(NMAX) % 16).astype(np.float32)
                src[:, WEST] = 2.0 * (k16 + 1.0)
                src[:, EAST] = 64.0 * (k16 + 1.0)
                src[:, NORTH] = 1024.0 + np.arange(NMAX, dtype=np.float32)
                buf = np.ones((NMAX, W * H), dtype=np.float32)
                buf2 = np.zeros((NMAX, W * H), dtype=np.float32)
                slot = np.zeros((NMAX, W * H), dtype=np.int32)
                pos = np.zeros((NMAX, W * H), dtype=np.int32)
                slot[:, CENTRE] = rng.integers(0, NMAX, NMAX)
                pos[:, CENTRE] = rng.integers(0, NMAX, NMAX)
                slot, pos = bo_tables(slot, pos)                     # mode 12's @map reads the byte-offset form
                # counter filter with limit1 = FK, max_counter = FMAX: a wavelet reaches the CE when the counter
                # (0..FK, then back to 0) is <= FMAX; probed on the simulator: period FK + 1
                period = FK + 1
                nf = n // period + (1 if n % period else 0)
                cfg = np.zeros((8, W * H), dtype=np.int32)
                cfg[0, :], cfg[1, :], cfg[2, :], cfg[3, :] = mode, n, args.wait, nf
                h2d("cfg", cfg.reshape(-1), 8)
                h2d("src", src.reshape(-1), NMAX)
                h2d("buf", buf.reshape(-1), NMAX)
                h2d("buf2", buf2.reshape(-1), NMAX)
                h2d("slot", slot.reshape(-1), NMAX)
                h2d("pos", pos.reshape(-1), NMAX)
                r.launch("run_bench", nonblock=False)
                t = d2h("times", 2, np.uint32)
                cyc = int(t[1, CENTRE]) - int(t[0, CENTRE])
                vals.append(cyc)
                # arithmetic
                if mode in (1, 2, 3, 4):
                    sink = d2h("buf2", n)[:, SOUTH]
                    exp = 1.0 + src[:n, WEST] + src[:n, EAST]
                    ok = ok and np.array_equal(sink, exp)
                elif mode in (5, 6, 8):
                    sink = d2h("buf2", n)[:, SOUTH]
                    ok = ok and np.array_equal(sink, 1.0 + src[:n, WEST])
                    if mode == 8:
                        z = d2h("buf", n)[:, CENTRE]
                        print(f"   .zero check: buf after op: max |v| = {np.abs(z).max()}")
                        ok = ok and np.all(z == 0.0)
                elif mode == 12:
                    got = d2h("buf2", nf)[:, CENTRE]
                    sink = d2h("buf2", n)[:, SOUTH]
                    print(f"   filter: centre CE got {got[:6].tolist()} ...; sink got all {n}: "
                          f"{np.array_equal(sink, src[:n, NORTH])}; positions {((got - 1024.0).astype(int))[:8].tolist()}")
                    ok = ok and np.array_equal(sink, src[:n, NORTH])
            cpe = min(vals) / n
            print(f"mode {mode:2d} {NAME[mode]:36s} n={n:5d}: cycles {min(vals):7d} ({cpe:6.2f} per element) reps {vals} "
                  f"{'OK' if ok else 'BAD'}")
            rows.append(f"m{mode}n{n}={min(vals)}")
finally:
    r.stop()
print("RESULT_OP," + ",".join(rows))
