#!/usr/bin/env cs_python
"""dl_run.py — rate of the SdkLayout direct link (SdkRuntime.send / receive), without memcpy.

Why: every per-solve transfer of the solvers goes through the memcpy library (demux / mux columns, at most 16
channels with the SDK's cslc). The direct link is the other host path the SDK offers: a host stream enters or leaves
the wafer at one I/O location and is routed to a single-PE port. This program asks what one such stream carries and
how the rate scales with the number of streams, before anyone ports a kernel to it.

Layout: N one-PE cells (dl_cell.csl), each with one host input stream and one host output stream. The layout is
compiled HERE, by SdkLayout.compile (simulator: by default; hardware: on the worker, with --cmaddr).

Tests, per number of active streams A and words per stream W (all calls nonblocking, one wait; wall time):
  sink    A x send(header + W words), A x receive(2 words)     -> H2D rate, until landed
  source  A x send(header), A x receive(W words)               -> D2H rate
  echo    A x send(header + W words), A x receive(W words)     -> both directions at once
Every word received is checked. SdkRuntime.receive takes an even number of wavelets only ("The output port must
have even number of wavelets"), so headers are 2 words and W and --buf must be even.
"""
import argparse
import sys
import time

import numpy as np

from cerebras.sdk.runtime.sdkruntimepybind import (  # pylint: disable=no-name-in-module
    Color, Edge, Route, RoutingPosition, SdkLayout, SdkRuntime, SdkTarget, SimfabConfig, get_platform)

ap = argparse.ArgumentParser()
ap.add_argument("--cmaddr", default=None, help="IP:port of the CS system (hardware); simulator without it")
ap.add_argument("--cslc-prefix", default="")
ap.add_argument("--csl", default="dl_cell.csl")
ap.add_argument("--n", default="4", help="cells to build; a comma list is tried in order until one compiles")
ap.add_argument("--buf", type=int, default=1024, help="words of buffer on a cell (piece size)")
ap.add_argument("--io-buf", type=int, default=1024, help="io_buffer_size of every stream")
ap.add_argument("--words", default="2000", help="words per stream, comma list")
ap.add_argument("--active", default="1,2,4", help="numbers of active streams, comma list (capped at the cells built)")
ap.add_argument("--modes", default="sink,source,echo")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--budget", type=float, default=1e9, help="seconds: no new test starts after this much testing "
                "(a slow link must not hold a shared system)")
ap.add_argument("--x0", type=int, default=7)
ap.add_argument("--y0", type=int, default=4)
ap.add_argument("--dy", type=int, default=2)
ap.add_argument("--in-edge", default="right", choices=["left", "right"], help="edge of the cell its input port is on "
                "(the SDK tutorial: right; the output port takes the other one)")
args = ap.parse_args()
print("args:", vars(args), flush=True)
EDGE = {"left": Edge.LEFT, "right": Edge.RIGHT}


def build(n):
    platform = get_platform(args.cmaddr, SimfabConfig(dump_core=False, suppress_trace=True), SdkTarget.WSE3)
    layout = SdkLayout(platform)
    rx_routes = RoutingPosition().set_output([Route.RAMP])
    tx_routes = RoutingPosition().set_input([Route.RAMP])
    ins, outs = [], []
    for i in range(n):
        cell = layout.create_code_region(args.csl, f"cell{i}", 1, 1)
        rx, tx = Color(f"rx{i}"), Color(f"tx{i}")
        cell.set_param_all("BUF", args.buf)
        cell.set_param_all("rx", rx)
        cell.set_param_all("tx", tx)
        rxp = cell.create_input_port(rx, EDGE[args.in_edge], [rx_routes], args.buf)
        txp = cell.create_output_port(tx, EDGE["left" if args.in_edge == "right" else "right"], [tx_routes], args.buf)
        cell.place(args.x0, args.y0 + i * args.dy)
        ins.append(layout.create_input_stream(rxp, io_buffer_size=args.io_buf))
        outs.append(layout.create_output_stream(txp, io_buffer_size=args.io_buf))
    t = time.perf_counter()
    art = layout.compile(out_prefix=f"out{n}", cslc_prefix=args.cslc_prefix)
    print(f"compiled {n} cells ({2 * n} streams) in {time.perf_counter() - t:.1f} s", flush=True)
    return platform, art, ins, outs


platform = art = None
for n in [int(v) for v in args.n.split(",")]:
    try:
        platform, art, INS, OUTS = build(n)
        N = n
        break
    except Exception as e:                              # too many streams for the I/O locations, or no route
        print(f"BUILD_FAIL,n={n},{type(e).__name__}: {str(e)[:300]}", flush=True)
if art is None:
    print("RESULT_DL,status=NO_BUILD")
    sys.exit(1)

rt = SdkRuntime(art, platform, memcpy_required=False)
rt.load()
rt.run()
try:
    print("ports:", flush=True)
    info = rt.report_port_infos()
    if info is not None:
        print(str(info)[:6000], flush=True)
except Exception as e:
    print("  (report_port_infos:", e, ")")
sys.stdout.flush()

rng = np.random.default_rng(0)
all_ok = True
assert args.buf % 2 == 0 and all(int(v) % 2 == 0 for v in args.words.split(",")), "even --buf and --words"


def hdr(mode, n):
    return np.array([(mode << 30) | n, 0], dtype=np.uint32)


def run(mode, A, W):
    """One test; returns (min ms, median ms, ok)."""
    global all_ok
    ts, ok = [], True
    pat = np.arange(args.buf, dtype=np.uint32) * np.uint32(2654435761) + np.uint32(17)
    if mode == "source":                                # fill the cells' buffers first (untimed): sink of BUF words
        hs, acks = [], [np.zeros(2, np.uint32) for _ in range(A)]
        for i in range(A):
            hs.append(rt.send(INS[i], np.concatenate((hdr(1, args.buf), pat + np.uint32(i))), nonblock=True))
            hs.append(rt.receive(OUTS[i], acks[i], 2, nonblock=True))
        for h in hs:
            rt.task_wait(h)
    for r in range(args.reps + 1):
        datas = [rng.integers(0, 2 ** 32, W, dtype=np.uint32) for _ in range(A)]
        if mode == "source":
            msgs = [hdr(2, W) for _ in range(A)]
        else:
            msgs = [np.concatenate((hdr(0 if mode == "echo" else 1, W), d)) for d in datas]
        nout = 2 if mode == "sink" else W
        outs = [np.zeros(nout, np.uint32) for _ in range(A)]
        hs = []
        t0 = time.perf_counter()
        for i in range(A):
            hs.append(rt.send(INS[i], msgs[i], nonblock=True))
            hs.append(rt.receive(OUTS[i], outs[i], nout, nonblock=True))
        for h in hs:
            rt.task_wait(h)
        ts.append(time.perf_counter() - t0)
        for i in range(A):
            if mode == "echo":
                exp = datas[i]
            elif mode == "sink":                        # buf[0..1] after the last piece
                exp = datas[i][((W - 1) // args.buf) * args.buf:][:2]
            else:
                exp = np.resize(pat + np.uint32(i), W)
            good = np.array_equal(outs[i], exp)
            if not good and ok:
                bad = np.flatnonzero(outs[i] != exp)
                print(f"  MISMATCH {mode} A={A} W={W} rep {r} stream {i}: {bad.size} of {exp.size} words, first at "
                      f"{bad[0]}: got {outs[i][bad[0]]} want {exp[bad[0]]}")
            ok &= good
    tt = np.array(ts[1:]) * 1e3
    mb_in = 0.0 if mode == "source" else 4e-6 * A * W
    mb_out = 0.0 if mode == "sink" else 4e-6 * A * W
    gbs = max(mb_in, mb_out) / tt.min()
    print(f"  {mode:6s} A={A:3d} W={W:8d}  in {mb_in:8.3f} MB out {mb_out:8.3f} MB  min {tt.min():9.3f} med "
          f"{np.median(tt):9.3f} ms  {gbs:6.3f} GB/s per direction ({gbs / A:5.3f} per stream)  {'ok' if ok else 'FAIL'}",
          flush=True)
    print(f"RESULT_DL,{mode},{A},{W},{mb_in:.4f},{mb_out:.4f},{tt.min():.4f},{np.median(tt):.4f},"
          f"{'PASS' if ok else 'FAIL'}", flush=True)
    all_ok &= ok


T_START = time.perf_counter()
try:
    for W in [int(v) for v in args.words.split(",")]:
        for A in sorted({min(int(v), N) for v in args.active.split(",")}):
            for mode in args.modes.split(","):
                t = time.perf_counter()
                if t - T_START > args.budget:
                    print(f"SKIP,{mode},{A},{W},budget of {args.budget:.0f} s used")
                    continue
                run(mode, A, W)
                print(f"    ({mode} A={A} W={W}: test wall {time.perf_counter() - t:.2f} s)", flush=True)
finally:
    rt.stop()
print(f"RESULT_DL,status={'PASS' if all_ok else 'FAIL'},cells={N}")
