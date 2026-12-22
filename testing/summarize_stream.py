#!/usr/bin/env python3
"""summarize_stream.py — per-part profile of spmv_stream / spmv_stream2 hardware runs vs hypersparse.

Reads launch logs (offq_*.log) and prints, per run: the A-load modes (bytes, call, sync, barrier,
landed, GB/s), arm, first solve, per-solve min/median (x call, y call), TSC windows, and an end-to-end
table next to every RESULT_E2E line found (hypersparse and the old kernel included).

  python3 summarize_stream.py $LOGS/offq_*_20261110_*.log
"""
import re
import sys


def num(x):
    try:
        return float(x)
    except ValueError:
        return x


def main(paths):
    e2e = []
    for p in paths:
        txt = open(p, errors="replace").read()
        name = p.rsplit("/", 1)[-1]
        aload = [l.split(",") for l in txt.splitlines() if l.startswith("RESULT_ALOAD,")]
        stream = [l.split(",") for l in txt.splitlines() if l.startswith("RESULT_STREAM,")]
        for l in txt.splitlines():
            if l.startswith("RESULT_E2E,"):
                e2e.append((name, l.split(",")))
        if not (aload or stream):
            continue
        print(f"\n== {name}")
        cmd = re.search(r"run command:\s+(.*)", txt)
        if cmd:
            print(f"   {cmd.group(1)}")
        for f in aload:
            _, kern, W, H, mode, mb, call, start, sync, bar, landed, gbps, ok = f[:13]
            mb, call, start, landed = float(mb), float(call), float(start), float(landed)
            nb, nonblock = int(mode[1:-1]), mode.endswith("n")
            if len(f) >= 15:      # new driver: host band build is outside the timed window
                dev, note = landed, f"(host band prep {float(f[13]) * 1e3:.0f} ms untimed)"
            elif nb > 1 and nonblock:
                # old driver (earlier runs): band build sat between start and the first call; nonblocking
                # calls return in ~0.1 ms each, so device time = landed - (call - start), within ~nb*0.1 ms
                dev, note = landed - (call - start), f"(old driver: host band build {(call - start) * 1e3:.0f} ms removed)"
            elif nb > 1:
                dev, note = landed, "(old driver: includes host band build, blocking -> not separable)"
            else:
                dev, note = landed, ""
            print(f"   A {mode:5s} {mb / 1e3:7.3f} GB  call {call:8.4f} s  start {start * 1e3:7.2f} ms  "
                  f"sync {float(sync) * 1e3:8.2f} ms  barrier {float(bar) * 1e3:8.2f} ms  -> landed {landed:8.4f} s; "
                  f"device {dev:7.4f} s = {mb / 1e3 / dev:5.2f} GB/s  count ok={ok} {note}")
        for f in stream:
            v = f[1:]
            W, H, nnz, mx, a_s, a_mb, arm, s0, first, smin, smed, xmin, xmb, ymb, reps, ser, xo, yo, t1, t2, xw, tail = v[:22]
            rest = v[22:]
            bar = rest[1] if len(rest) >= 3 else "?"
            xb = rest[2] if len(rest) >= 4 else "1"      # x_bands field added later
            st = rest[-1]
            print(f"   arm {float(arm) * 1e3:.3f} ms; first solve {float(s0) * 1e3:.3f} ms; first total {float(first):.4f} s; "
                  f"per solve min {float(smin) * 1e3:.3f} median {float(smed) * 1e3:.3f} ms (x {xmb} MB, y {ymb} MB, "
                  f"x-order {xo}, serial {ser}, x bands {xb}); x call min {float(xmin) * 1e3:.3f} ms")
            print(f"   TSC per PE max: x window {int(xw):,} cyc ({int(xw) / 850e3:.3f} ms), tail {int(tail):,} cyc "
                  f"({int(tail) / 850e3:.3f} ms); barrier/sync after A {float(bar) * 1e3:.3f} ms; status {st}")
        for l in txt.splitlines():
            if re.match(r"\s+solve \d", l) or "PE stats" in l or "TSC latest A stream" in l or "per group" in l:
                print("   " + l.strip())
    if e2e:
        print("\n== end to end (RESULT_E2E): A, x, init, kernel, y, first total, per solve min / median")
        print(f"   {'log':52s} {'kernel':14s} {'A s':>8s} {'x ms':>9s} {'init ms':>9s} {'y ms':>9s} "
              f"{'first s':>8s} {'solve min ms':>12s} {'median ms':>10s} status")
        for name, f in e2e:
            _, kern, W, H, nnz, a, x, init, k, y, first, smin, smed, reps, st = f[:15]
            print(f"   {name[:52]:52s} {kern:14s} {float(a):8.4f} {float(x) * 1e3:9.3f} {float(init) * 1e3:9.3f} "
                  f"{float(y) * 1e3:9.3f} {float(first):8.4f} {float(smin) * 1e3:12.3f} {float(smed) * 1e3:10.3f} {st}")


if __name__ == "__main__":
    main(sys.argv[1:])
