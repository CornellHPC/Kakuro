#!/usr/bin/env cs_python
"""
run_sb.py — memcpy STREAMING vs COPY mode at identical ROI and bytes (streambench).

Question: is streaming faster than copy for the per-solve vectors of SpTRSV / SpMV? Each test moves L u32
words per PE of a region, both ways, in each mode below, in one job, so mode and region shape are not confounded.
Wall time on the host is what a solver sees; every transfer is checked.

Regions (S = grid side; the DLD layouts they stand for in brackets):
  grid     whole W x H, one call                      [copy-mode x / y today: MAX_X / MAX_Y words on every PE]
  grid16   whole grid as 16 nonblocking row-band calls [copy/stream with k bands, as spmv_stream2 c16n / s16n]
  col0     column 0, one call                         [x of class v into PE(0, v)]
  colE     column W-1                                 [y of class v out of PE(W-1, v)]
  cols4    columns 0..3                               [x/y spread over 4 edge columns]
  rows16   16 single rows (one per I/O band), 16 nonblocking calls  [y captured on 16 rows of each column]
  row0     row 0, one call                            [one-channel bound, spmv_stream xb1]
Modes:
  copy_rt     copy H2D of buf, then copy D2H of buf (the D2H runs after the H2D on every PE: a landed round trip)
  copy_seq    the DLD per-solve sequence today: copy H2D, 1-word copy D2H barrier, empty launch, copy D2H
  copy_land   copy H2D + 1-word copy D2H barrier (H2D until landed)
  copy_d2h    copy D2H alone
  <copy mode>_rm   the same with ROW_MAJOR host arrays (the wire order is COL_MAJOR: the host reorders)
  <copy mode>_16   the same with MEMCPY_16BIT: L 16-bit elements per PE, one wavelet each (MB counts 2 bytes each)
  stream_echo streaming H2D (nonblocking) + streaming D2H of the same words (each PE echoes as soon as its L arrive)
  stream_ack  streaming H2D (nonblocking) + a 1-word streaming D2H per PE (H2D until landed)
  stream_push launch(push) (nonblocking) + streaming D2H of L words per PE
  stream_pushqK  K x [launch(push) + streaming D2H], all nonblocking, one wait (the streaming twin of pipe_d2h)
  stream_echoqK  K x [streaming H2D + streaming D2H], all nonblocking, one wait (in and out queued; out needs in)
Output: RESULT_SB,region,L,mode,calls,MB_in,MB_out,min_ms,median_ms,ok   (min/median over --reps after one warm-up)

Link tests (copy mode only; `--tests link` / `pipe` / `region:L:mode[:Lx[:K[:xregion]]]`):
  regions  bandsK  the first K memcpy channel bands (rows 0 .. end of band K-1; bands as cslc lays them out)
           bandJ   channel band J alone           colsK  columns 0..K-1
  modes    pipe        K "solves" queued nonblocking and waited on once: per solve an H2D of Lx words into buf2 (the
                       x region), an empty launch, a D2H of L words of buf (the y region). buf2 and buf are
                       different symbols, so no D2H waits for the data of an H2D: wire overlap of the two
                       directions, if the system has any, shows as pipe < pipe_h2d + pipe_d2h.
           pipe_block  the same calls, each blocking (the earlier DLD copy driver)
           pipe_d2h    K nonblocking D2H of buf alone      pipe_h2d  K nonblocking H2D into buf2 + one 1-word D2H
  RESULT_PIPE,yregion,L,xregion,Lx,mode,K,MB_in,MB_out,per_solve_min_ms,per_solve_median_ms,ok

Overlap tests (`--tests ov` / `ovsmoke`; region:L:ov:T_us:grain:K): does a copy H2D / D2H run at the
link's rate while the PEs compute? Every PE works T_us (a busy loop calibrated by its TSC; grain = loop units per
task, 0 = one task) and writes y = x ^ 0xA5A5A5A5 on L words; x and y have two slots each (ox0/ox1, oy0/oy1).
  work    K launches, no transfers                      xfer    K x (H2D x_k, D2H y), no launch
  serial  K x (H2D x_k, launch, D2H y_k): the launch unblocks the command stream when the work ends (DLD today)
  pipe    H2D x_0, launch 0, then K-1 x (H2D x_k into the other slot, launch k, D2H y_(k-1)), a drain, D2H y_(K-1):
          the launch unblocks at once if the PE is idle, else when the cycle before ends (one unblock per launch)
  one / one_stream   one cycle at a time (wait after each): copy read after the work, or a streaming read posted
          right after the launch and fed by the PEs when the work ends
  RESULT_OV,region,L,T_us,grain,K,seq,MB_in,MB_out,per_cycle_min_ms,per_cycle_median_ms,work_max_us,work_mean_us,held,ok
"""
import argparse
import json
import math
import sys
import time

import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--cmaddr", default=None)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--tests", default="default", help="'default', 'smoke', or 'region:L:mode+mode;...'")
ap.add_argument("--order", default="col", choices=["col", "row"])
args = ap.parse_args()
sys.stdout.reconfigure(line_buffering=True)

with open("artifact_path.json", encoding="utf-8") as f:
    cfgj = json.load(f)
with open(f"{args.name}/out.json", encoding="utf-8") as f:
    P = json.load(f)["params"]
W, H, N = int(P["W"]), int(P["H"]), int(P["N"])
H2D, D2H = int(P["MEMCPYH2D_DATA_1_ID"]), int(P["MEMCPYD2H_DATA_1_ID"])
ORD = MemcpyOrder.COL_MAJOR if args.order == "col" else MemcpyOrder.ROW_MAJOR
U32 = MemcpyDataType.MEMCPY_32BIT
WBYTES = 4e-6                                         # MB per element on the link (2e-6 for a 16-bit copy)
target = ("hardware " + args.cmaddr) if args.cmaddr else ("local simulator" if cfgj.get("local") else "simulator")
print(f"streambench: target={target} grid {W}x{H} N={N} channels={cfgj.get('channels')} order={args.order} "
      f"reps={args.reps} (+1 warm-up) stream colors h2d={H2D} d2h={D2H}")


def bands(y0, h, k):
    """k contiguous row bands covering rows y0..y0+h-1 (fewer if h < k)."""
    k = max(1, min(k, h))
    e = [y0 + (h * i) // k for i in range(k + 1)]
    return [(e[i], e[i + 1] - e[i]) for i in range(k) if e[i + 1] > e[i]]


def chan_bands(h, n):
    """Row bands (y0, height) of the n memcpy I/O channels as cslc lays them out (bin/cslc _generate_memcpy): all
    bands but the first have the same height, the first takes what is left."""
    if n <= 1:
        return [(0, h)]
    normal = h // n if math.ceil(h / n) >= h / (n - 1) else math.ceil(h / n)
    first = h - normal * (n - 1)
    out, y = [(0, first)], first
    for _ in range(n - 1):
        out.append((y, normal))
        y += normal
    return out


CH = int(cfgj.get("channels") or 1)
BANDS = chan_bands(H, CH)
if cfgj.get("bands"):                                  # band heights set by hand (mk_cslc_x.sh front end)
    _bh = [int(v) for v in cfgj["bands"].split(",")]
    BANDS = [(sum(_bh[:i]), _bh[i]) for i in range(len(_bh))]


def region(name):
    """-> (rects [(x, y, w, h)], arm cfg (x0, w, y0, h, dy, ny))"""
    if name.startswith("bands"):                       # the first k channel bands
        k = min(int(name[5:]), len(BANDS))
        hh = BANDS[k - 1][0] + BANDS[k - 1][1]
        return [(0, 0, W, hh)], (0, W, 0, hh, 0, 1)
    if name.startswith("band"):                        # channel band j alone
        y0, hh = BANDS[int(name[4:])]
        return [(0, y0, W, hh)], (0, W, y0, hh, 0, 1)
    if name.startswith("cols") and name != "cols4":    # columns 0..k-1
        w = min(int(name[4:]), W)
        return [(0, 0, w, H)], (0, w, 0, H, 0, 1)
    if name == "grid":
        return [(0, 0, W, H)], (0, W, 0, H, 0, 1)
    if name == "grid16":
        return [(0, y, W, h) for y, h in bands(0, H, 16)], (0, W, 0, H, 0, 1)
    if name == "col0":
        return [(0, 0, 1, H)], (0, 1, 0, H, 0, 1)
    if name == "colE":
        return [(W - 1, 0, 1, H)], (W - 1, 1, 0, H, 0, 1)
    if name == "cols4":
        w = min(4, W)
        return [(0, 0, w, H)], (0, w, 0, H, 0, 1)
    if name == "rows16":
        k = min(16, H)
        dy = H // k
        y0 = dy // 2
        return [(0, y0 + j * dy, W, 1) for j in range(k)], (0, W, y0, 1, dy, k)
    if name == "row0":
        return [(0, 0, W, 1)], (0, W, 0, 1, 0, 1)
    if name == "e16":                                  # 16 entry PEs in column 0, one per I/O band, one call each
        k = min(16, H)
        dy = H // k
        y0 = dy // 2
        return [(0, y0 + j * dy, 1, 1) for j in range(k)], (0, 1, y0, 1, dy, k)
    if name == "e1":                                   # one entry PE (column 0, middle row)
        return [(0, H // 2, 1, 1)], (0, 1, H // 2, 1, 0, 1)
    raise ValueError(name)


def bbox(rects):
    x0 = min(r[0] for r in rects); y0 = min(r[1] for r in rects)
    x1 = max(r[0] + r[2] for r in rects); y1 = max(r[1] + r[3] for r in rects)
    return (x0, y0, x1 - x0, y1 - y0)


def run_sink(rn, L):
    """H2D only, into the region's PEs, L words each (may exceed N: the PE discards in chunks of N). Timed: the stream
    calls (nonblocking), a nonblocking sync() launch (a PE returns only once its sink is done), and a 1-word copy D2H
    over the region's bounding box. The same sequence with no data (L = 0) is the baseline; net = total - baseline."""
    rects, acfg = region(rn)
    npe = sum(w * h for (_x, _y, w, h) in rects)
    bx = bbox(rects)
    ack = np.zeros(bx[2] * bx[3], dtype=np.uint32)
    base = [rng.integers(0, 2 ** 32, w * h * L, dtype=np.uint32) for (_x, _y, w, h) in rects]
    R = args.reps + 1
    tt, tb = [], []
    for r in range(R):
        for with_data in (False, True):
            arm(acfg, L if with_data else 0, 3, 1)
            t0 = time.perf_counter()
            if with_data:
                h2d(base, rects, L, True)
            runner.launch("sync", nonblock=True)
            runner.memcpy_d2h(ack, STAT, bx[0], bx[1], bx[2], bx[3], 1, streaming=False, order=ORD, data_type=U32,
                              nonblock=False)
            (tt if with_data else tb).append(time.perf_counter() - t0)
    st = read_stat()
    inr = st[:, :, 3] == 1
    ok = int(inr.sum()) == npe and bool((st[:, :, 6][inr] == 1).all())
    if not ok:
        print(f"  STAT {rn} L={L} stream_sink: in-region PEs {int(inr.sum())} (want {npe}), sinks done "
              f"{np.unique(st[:, :, 6][inr])[:6]}")
    t = np.array(tt[1:]) * 1e3; b = np.array(tb[1:]) * 1e3
    mb = 4e-6 * npe * L
    net = max(t.min() - np.median(b), 1e-6)
    print(f"  {rn:7s} L={L:7d} stream_sink  calls={len(rects):2d} in {mb:8.3f} MB  total min {t.min():8.3f} med "
          f"{np.median(t):8.3f} ms, no-data base med {np.median(b):.3f} ms -> net {net:.3f} ms ({mb / net:5.2f} GB/s)  "
          f"{'ok' if ok else 'FAIL'}  all={[round(v, 3) for v in t]}")
    print(f"RESULT_SB,{rn},{L},stream_sink,{len(rects)},{mb:.4f},0.0000,{t.min():.4f},{np.median(t):.4f},"
          f"{'PASS' if ok else 'FAIL'},base_ms={np.median(b):.4f},net_GBs={mb / net:.3f}")
    return ok


ALL_COPY = ["copy_rt", "copy_seq", "copy_land", "copy_d2h"]
ALL_STREAM = ["stream_echo", "stream_ack", "stream_push"]
def tests_for(name):
    if name == "default":
        return ([("grid", L, ALL_COPY + ALL_STREAM) for L in (1, 2, 4, 8, 17)]
                 + [("col0", 530, ALL_COPY + ALL_STREAM), ("col0", 2300, ALL_COPY + ALL_STREAM),
                    ("colE", 2300, ["copy_rt", "stream_echo", "stream_push"]),
                    ("cols4", 575, ["copy_rt", "stream_echo", "stream_push"]),
                    ("row0", 144, ["copy_rt", "stream_echo"]),
                    # several concurrent calls on one stream color last (an untested pattern for D2H)
                    ("grid16", 4, ["copy_rt", "stream_echo", "stream_push"]),
                    ("grid16", 17, ["copy_rt", "stream_echo"]),
                    ("rows16", 144, ["copy_rt", "stream_echo", "stream_push"])])
    elif name == "sink":
        # H2D through few entry PEs (forwarding on chip not included): UP-size x (1.6 MB) and DOWN-size x (6.95 MB)
        return [("e16", 25000, ["stream_sink"]), ("e16", 108600, ["stream_sink"]), ("e1", 25000, ["stream_sink"]),
                 ("col0", 530, ["stream_sink"]), ("col0", 2300, ["stream_sink"]), ("grid", 1, ["stream_sink"]),
                 ("grid", 4, ["stream_sink"])]
    elif name == "sinksmoke":
        return [("e16", 300, ["stream_sink"]), ("col0", 70, ["stream_sink"]), ("grid", 2, ["stream_sink"])]
    elif name == "link":
        # rate against the number of channel bands a region covers (one call each), then the whole grid
        return ([(f"bands{k}", 32, ["copy_d2h", "copy_land"]) for k in (1, 2, 4, 8, 16, 24, 32, 48, 60) if k <= CH]
                 + [(f"band{min(8, CH - 1)}", 32, ["copy_d2h", "copy_land"]), ("bands1", 128, ["copy_d2h", "copy_land"]),
                    ("bands2", 128, ["copy_d2h", "copy_land"])]
                 + [("grid", L, ["copy_d2h", "copy_land", "copy_rt"]) for L in (1, 3, 17)])
    elif name == "ov":
        # the fused operator's shape (530 columns x all rows): 1 word (one application) and 8 words (a batch of 8);
        # work about the kernel's time for them, as one task and as a chain of short tasks
        return [("cols530", 1, ["ov"], 130, 0, 16), ("cols530", 1, ["ov"], 130, 200, 16),
                ("cols530", 8, ["ov"], 1040, 0, 16), ("cols530", 8, ["ov"], 1040, 200, 16),
                ("cols530", 8, ["ov"], 300, 200, 16), ("cols530", 1, ["ov"], 400, 200, 16)]
    elif name == "ovsmoke":
        return [("grid", 2, ["ov"], 10, 0, 4), ("grid", 2, ["ov"], 10, 20, 4)]
    elif name == "pipe":
        # per-solve sequences at DLD sizes: chr21 (y 3 or 4 words, x 1 word or 34 words in 16 columns), chr1 (y 17)
        return [("grid", 3, ["pipe_block"], 1, 4, "grid"), ("grid", 3, ["pipe"], 1, 1, "grid"),
                 ("grid", 3, ["pipe"], 1, 4, "grid"), ("grid", 3, ["pipe"], 1, 16, "grid"),
                 ("grid", 3, ["pipe_d2h", "pipe_h2d"], 1, 16, "grid"),
                 ("grid", 3, ["pipe_block"], 34, 4, "cols16"), ("grid", 3, ["pipe"], 34, 1, "cols16"),
                 ("grid", 3, ["pipe"], 34, 16, "cols16"), ("grid", 3, ["pipe_h2d"], 34, 16, "cols16"),
                 ("grid", 4, ["pipe"], 1, 16, "grid"), ("grid", 2, ["pipe"], 1, 16, "grid"),
                 ("grid", 1, ["pipe"], 3, 16, "grid"), ("grid", 1, ["pipe_d2h", "pipe_h2d"], 3, 16, "grid"),
                 ("grid", 17, ["pipe_block"], 1, 4, "grid"), ("grid", 17, ["pipe"], 1, 1, "grid"),
                 ("grid", 17, ["pipe"], 1, 8, "grid"), ("grid", 17, ["pipe_d2h"], 1, 8, "grid")]
    elif name == "extras":
        # host order, element width, and streaming against copy at this build's channel count
        return [("grid", 3, ["copy_d2h", "copy_d2h_rm", "copy_rt", "copy_rt_rm", "stream_push", "stream_echo"]),
                ("grid", 17, ["copy_d2h", "copy_d2h_rm", "stream_push", "copy_rt", "stream_echo"]),
                ("grid", 6, ["copy_d2h_16", "copy_rt_16"]), ("grid", 34, ["copy_d2h_16"]),
                ("cols16", 34, ["copy_land", "copy_land_rm"])]
    elif name == "extrasmoke":
        return [("grid", 3, ["copy_d2h", "copy_d2h_rm", "copy_rt_rm", "stream_push", "stream_echo"]),
                ("grid", 6, ["copy_d2h_16", "copy_rt_16"]), ("cols2", 5, ["copy_land", "copy_land_rm"])]
    elif name == "pipesmoke":
        return [("grid", 3, ["pipe_block", "pipe", "pipe_d2h", "pipe_h2d"], 1, 3, "grid"),
                 ("grid", 2, ["pipe"], 5, 2, "cols2"), ("bands1", 4, ["copy_d2h", "copy_land"]),
                 (f"band{CH - 1}", 4, ["copy_d2h", "copy_rt"]), ("bands2", 2, ["copy_rt"])]
    elif name == "smoke":
        return [("grid", 2, ALL_COPY + ALL_STREAM), ("col0", 8, ALL_COPY + ALL_STREAM),
                 ("rows16", 3, ["copy_rt", "stream_echo", "stream_push"]), ("grid16", 2, ["copy_rt", "stream_echo"])]
    else:
        T = []
        for t in name.split(";"):
            f = t.split(":")
            T.append((f[0], int(f[1]), f[2].split("+")) + ((int(f[3]), int(f[4]) if len(f) > 4 else 1,
                                                                 f[5] if len(f) > 5 else f[0]) if len(f) > 3 else ()))
        return T


# several named sets in one job: --tests link,pipe
TESTS = [t for nm in args.tests.split(",") for t in tests_for(nm)]
for _t in TESTS:
    rn, L, _m = _t[:3]
    assert 1 <= L <= N or _m == ["stream_sink"], f"L={L} > N={N}"
    assert len(_t) == 3 or _m == ["ov"] or 1 <= _t[3] <= N, f"Lx={_t[3]} > N={N}"
    assert _m != ["ov"] or L <= 64, "ov: L <= OVN (64)"

runner = SdkRuntime(args.name, cmaddr=args.cmaddr, suppress_simfab_trace=True)
runner.load()
runner.run()
BUF, CFG, STAT = runner.get_id("buf"), runner.get_id("cfg"), runner.get_id("stat")
try:
    BUF2 = runner.get_id("buf2")
except Exception:                                   # older builds
    BUF2 = None
try:
    OX = [runner.get_id("ox0"), runner.get_id("ox1")]
    OY = [runner.get_id("oy0"), runner.get_id("oy1")]
    OSTAT = runner.get_id("ostat")
except Exception:                                   # older builds
    OX = OY = OSTAT = None
rng = np.random.default_rng(0)
n_pes = W * H


def wait_all(hs):
    for h in hs:
        if h is not None:
            runner.task_wait(h)


def h2d(arrs, rects, L, streaming):
    hs = []
    for a, (x, y, w, h) in zip(arrs, rects):
        hs.append(runner.memcpy_h2d(H2D if streaming else BUF, a, x, y, w, h, L, streaming=streaming,
                                    order=ORD, data_type=U32, nonblock=True))
    return hs


def d2h(outs, rects, L, streaming, sym=None):
    hs = []
    for o, (x, y, w, h) in zip(outs, rects):
        hs.append(runner.memcpy_d2h(o, D2H if streaming else (sym if sym is not None else BUF), x, y, w, h, L,
                                    streaming=streaming, order=ORD, data_type=U32, nonblock=True))
    wait_all(hs)


def copy_all(sym, arr, L):
    runner.memcpy_h2d(sym, arr, 0, 0, W, H, L, streaming=False, order=MemcpyOrder.ROW_MAJOR, data_type=U32,
                      nonblock=False)


def read_stat():
    st = np.zeros(8 * n_pes, dtype=np.uint32)
    runner.memcpy_d2h(st, STAT, 0, 0, W, H, 8, streaming=False, order=MemcpyOrder.ROW_MAJOR, data_type=U32,
                      nonblock=False)
    return st.reshape(H, W, 8)          # ROW_MAJOR: [h][w][l]


def arm(acfg, L, mode, reps):
    c = np.array(list(acfg) + [L, mode, reps], dtype=np.uint32)
    copy_all(CFG, np.tile(c, n_pes), 9)
    runner.launch("arm", nonblock=False)


def run_mode(rn, L, mode):
    """One copy or streaming mode; the _rm / _16 suffixes switch the host order / element width for this test."""
    global ORD, U32, WBYTES
    saved = (ORD, U32, WBYTES)
    base_mode = mode
    if mode.endswith("_rm"):
        ORD, base_mode = MemcpyOrder.ROW_MAJOR, mode[:-3]
    elif mode.endswith("_16"):
        U32, WBYTES, base_mode = MemcpyDataType.MEMCPY_16BIT, 2e-6, mode[:-3]
    try:
        return _run_mode(rn, L, base_mode, mode)
    finally:
        ORD, U32, WBYTES = saved


def _run_mode(rn, L, mode, label):
    rects, acfg = region(rn)
    sizes = [w * h * L for (_x, _y, w, h) in rects]
    npe = sum(w * h for (_x, _y, w, h) in rects)
    top = 2 ** 16 if U32 == MemcpyDataType.MEMCPY_16BIT else 2 ** 32      # a 16-bit copy moves the low halves
    base = [rng.integers(0, top, s, dtype=np.uint32) for s in sizes]
    outs = [np.zeros(s, dtype=np.uint32) for s in sizes]
    one = [np.zeros(w * h, dtype=np.uint32) for (_x, _y, w, h) in rects]
    R = args.reps + 1
    ts, parts, ok = [], [], True
    mb_in = mb_out = 0.0
    if mode.startswith("stream"):
        arm(acfg, L, {"stream_echo": 0, "stream_ack": 1, "stream_push": 2}[mode], R)
    for r in range(R):
        data = [(b + np.uint32(r)) % np.uint32(top) if top < 2 ** 32 else b + np.uint32(r) for b in base]
        if mode == "stream_push":
            # the words pushed are whatever buf holds: load it by copy first (untimed), then check the echo
            for a, (x, y, w, h) in zip(data, rects):
                runner.memcpy_h2d(BUF, a, x, y, w, h, L, streaming=False, order=ORD, data_type=U32, nonblock=False)
            d2h(one, rects, 1, False, sym=STAT)          # landed (untimed)
        t0 = time.perf_counter()
        if mode == "copy_rt":
            h2d(data, rects, L, False)
            d2h(outs, rects, L, False)
            mb_in, mb_out = WBYTES * sum(sizes), WBYTES * sum(sizes)
        elif mode == "copy_seq":
            wait_all(h2d(data, rects, L, False))
            t1 = time.perf_counter()
            d2h(one, rects, 1, False, sym=STAT)
            t2 = time.perf_counter()
            runner.launch("touch", nonblock=False)
            t3 = time.perf_counter()
            d2h(outs, rects, L, False)
            t4 = time.perf_counter()
            parts.append((t1 - t0, t2 - t1, t3 - t2, t4 - t3))
            mb_in, mb_out = WBYTES * sum(sizes), WBYTES * (sum(sizes) + npe)
        elif mode == "copy_land":
            h2d(data, rects, L, False)
            d2h(one, rects, 1, False, sym=STAT)
            mb_in, mb_out = WBYTES * sum(sizes), WBYTES * npe
        elif mode == "copy_d2h":
            if r == 0:
                wait_all(h2d(data, rects, L, False))
                t0 = time.perf_counter()
            d2h(outs, rects, L, False)
            mb_in, mb_out = 0.0, WBYTES * sum(sizes)
        elif mode == "stream_echo":
            h2d(data, rects, L, True)
            d2h(outs, rects, L, True)
            mb_in, mb_out = WBYTES * sum(sizes), WBYTES * sum(sizes)
        elif mode == "stream_ack":
            h2d(data, rects, L, True)
            d2h(one, rects, 1, True)
            mb_in, mb_out = WBYTES * sum(sizes), WBYTES * npe
        elif mode == "stream_push":
            runner.launch("push", nonblock=True)
            d2h(outs, rects, L, True)
            mb_in, mb_out = 0.0, WBYTES * sum(sizes)
        ts.append(time.perf_counter() - t0)
        # checks (untimed)
        if mode in ("copy_rt", "copy_seq", "copy_d2h", "stream_echo", "stream_push"):
            exp = base if (mode == "copy_d2h") else data
            good = all(np.array_equal(o, e) for o, e in zip(outs, exp))
            if not good and ok:
                for o, e, rc in zip(outs, exp, rects):
                    if not np.array_equal(o, e):
                        bad = np.flatnonzero(o != e)
                        print(f"  MISMATCH {rn} L={L} {mode} rep {r} rect {rc}: {bad.size} of {o.size} words; "
                              f"first idx {bad[0]} sent {e[bad[0]]} got {o[bad[0]]}")
                        break
            ok &= good
        if mode == "stream_ack":
            # ack = buf[0] of each PE = the first of its L words: COL_MAJOR puts them in the first w*h words
            # (w fastest, l slowest); ROW_MAJOR every L-th word
            good = all(np.array_equal(o, d[:o.size] if args.order == "col" else d[::L]) for o, d in zip(one, data))
            if not good and ok:
                print(f"  MISMATCH {rn} L={L} stream_ack rep {r}: ack words differ from the first word sent per PE")
            ok &= good
        for o in outs:
            o[:] = 0
    if mode.startswith("stream"):
        st = read_stat()
        inr = st[:, :, 3] == 1
        n_in = int(inr.sum())
        exp_reps = R
        cnt_ok = (n_in == npe and (st[:, :, 6][inr] == exp_reps).all() and (st[:, :, 6][~inr] == 0).all())
        if not cnt_ok:
            print(f"  STAT {rn} L={L} {mode}: in-region PEs {n_in} (want {npe}); reps done in region "
                  f"{np.unique(st[:, :, 6][inr])[:8]} (want {exp_reps}); outside max {int(st[:, :, 6][~inr].max()) if (~inr).any() else 0}")
        ok &= bool(cnt_ok)
    tt = np.array(ts[1:]) * 1e3
    extra = ""
    if parts:
        p = np.array(parts[1:]) * 1e3
        extra = (f"  [h2d {np.median(p[:, 0]):.3f} barrier {np.median(p[:, 1]):.3f} launch {np.median(p[:, 2]):.3f} "
                 f"d2h {np.median(p[:, 3]):.3f} ms, medians]")
    gbs = (mb_in + mb_out) / 1e3 / (tt.min() / 1e3)
    print(f"  {rn:7s} L={L:5d} {label:12s} calls={len(rects):2d} in {mb_in:8.3f} MB out {mb_out:8.3f} MB  "
          f"min {tt.min():8.3f} med {np.median(tt):8.3f} ms  ({gbs:5.2f} GB/s both ways)  {'ok' if ok else 'FAIL'}"
          f"  all={[round(v, 3) for v in tt]}{extra}")
    print(f"RESULT_SB,{rn},{L},{label},{len(rects)},{mb_in:.4f},{mb_out:.4f},{tt.min():.4f},{np.median(tt):.4f},"
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def run_streamq(rn, L, mode):
    """K queued streaming transfers per rep (stream_pushqK / stream_echoqK); ms per transfer."""
    echo = mode.startswith("stream_echoq")
    K = int(mode[len("stream_echoq"):] or 8)
    rects, acfg = region(rn)
    assert len(rects) == 1
    (x, y, w, h), = rects
    n = w * h * L
    R = args.reps + 1
    kw = dict(streaming=True, order=ORD, data_type=U32, nonblock=True)
    arm(acfg, L, 0 if echo else 2, R * K)
    base = rng.integers(0, 2 ** 32, n, dtype=np.uint32)
    outs = [np.zeros(n, dtype=np.uint32) for _ in range(K)]
    one = np.zeros(w * h, dtype=np.uint32)
    ts, ok = [], True
    for r in range(R):
        datas = [base + np.uint32(r * K + k) for k in range(K)] if echo else [base + np.uint32(r)] * K
        if not echo:                                     # the words pushed are what buf holds: by copy, untimed
            runner.memcpy_h2d(BUF, datas[0], x, y, w, h, L, streaming=False, order=ORD, data_type=U32, nonblock=False)
            runner.memcpy_d2h(one, STAT, x, y, w, h, 1, streaming=False, order=ORD, data_type=U32, nonblock=False)
        hs = []
        t0 = time.perf_counter()
        for k in range(K):
            if echo:
                hs.append(runner.memcpy_h2d(H2D, datas[k], x, y, w, h, L, **kw))
            else:
                runner.launch("push", nonblock=True)
            hs.append(runner.memcpy_d2h(outs[k], D2H, x, y, w, h, L, **kw))
        wait_all(hs)
        ts.append(time.perf_counter() - t0)
        good = all(np.array_equal(o, d) for o, d in zip(outs, datas))
        if not good and ok:
            kb = [k for k in range(K) if not np.array_equal(outs[k], datas[k])]
            print(f"  MISMATCH {rn} L={L} {mode} rep {r}: transfers {kb[:8]} of {K} differ from what was sent")
        ok &= good
        for o in outs:
            o[:] = 0
    st = read_stat()
    inr = st[:, :, 3] == 1
    cnt_ok = (int(inr.sum()) == w * h and (st[:, :, 6][inr] == R * K).all())
    if not cnt_ok:
        print(f"  STAT {rn} L={L} {mode}: in-region PEs {int(inr.sum())} (want {w * h}); reps done "
              f"{np.unique(st[:, :, 6][inr])[:8]} (want {R * K})")
    ok &= bool(cnt_ok)
    tt = np.array(ts[1:]) * 1e3 / K
    mb_in, mb_out = (4e-6 * n if echo else 0.0), 4e-6 * n
    print(f"  {rn:7s} L={L:5d} {mode:14s} K={K:2d} in {mb_in:8.3f} MB out {mb_out:8.3f} MB  per transfer min "
          f"{tt.min():8.3f} med {np.median(tt):8.3f} ms  ({mb_out / tt.min():5.2f} GB/s out)  {'ok' if ok else 'FAIL'}"
          f"  all={[round(v, 3) for v in tt]}")
    print(f"RESULT_SB,{rn},{L},{mode},{K},{mb_in:.4f},{mb_out:.4f},{tt.min():.4f},{np.median(tt):.4f},"
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def run_waits(rn, L):
    """How the host waits for ONE D2H: a single whole-grid D2H takes 0.2-0.3 ms more than its bytes at
    16+ channels. Is that the wait? Interleaved rep by rep: a blocking call; nonblocking + task_wait; nonblocking +
    spinning on is_task_done; and two back-to-back nonblocking halves (the region's left and right columns)."""
    (x, y, w, h), = region(rn)[0]
    n = w * h * L
    kw = dict(streaming=False, order=ORD, data_type=U32)
    base = rng.integers(0, 2 ** 32, n, dtype=np.uint32)
    runner.memcpy_h2d(BUF, base, x, y, w, h, L, nonblock=False, **kw)
    out = np.zeros(n, dtype=np.uint32)
    wl = w // 2
    o1, o2 = np.zeros(wl * h * L, dtype=np.uint32), np.zeros((w - wl) * h * L, dtype=np.uint32)
    runner.memcpy_d2h(out, BUF, x, y, w, h, L, nonblock=False, **kw)
    names = ["block", "task_wait", "spin", "halves"]
    ts = {k: [] for k in names}
    ok = True
    spins = []
    for r in range(args.reps + 1):
        for nm in names:
            out[:] = 0
            t0 = time.perf_counter()
            if nm == "block":
                runner.memcpy_d2h(out, BUF, x, y, w, h, L, nonblock=False, **kw)
            elif nm == "task_wait":
                runner.task_wait(runner.memcpy_d2h(out, BUF, x, y, w, h, L, nonblock=True, **kw))
            elif nm == "spin":
                hd = runner.memcpy_d2h(out, BUF, x, y, w, h, L, nonblock=True, **kw)
                c = 0
                while not runner.is_task_done(hd):
                    c += 1
                spins.append(c)
            else:
                h1 = runner.memcpy_d2h(o1, BUF, x, y, wl, h, L, nonblock=True, **kw)
                h2 = runner.memcpy_d2h(o2, BUF, x + wl, y, w - wl, h, L, nonblock=True, **kw)
                runner.task_wait(h1)
                runner.task_wait(h2)
            ts[nm].append(time.perf_counter() - t0)
            if nm != "halves":
                ok &= bool(np.array_equal(out, base))
    mb = 4e-6 * n
    txt = "  ".join(f"{nm} {min(v[1:]) * 1e3:.3f}/{np.median(v[1:]) * 1e3:.3f}" for nm, v in ts.items())
    print(f"  {rn:7s} L={L:3d} one D2H of {mb:.3f} MB, ms min/median: {txt}  (spin polls median {int(np.median(spins))})"
          f"  {'ok' if ok else 'FAIL'}")
    print(f"RESULT_WAIT,{rn},{L},{mb:.4f}," + ",".join(f"{nm}={min(v[1:]) * 1e3:.4f}/{np.median(v[1:]) * 1e3:.4f}"
                                                     for nm, v in ts.items()) + f",{'PASS' if ok else 'FAIL'}")
    return ok


def run_parts(rn, L):
    """One read of a region issued as m back-to-back nonblocking reads of column ranges (m = 1, 2, 4, 8), in both
    host-array orders (two halves were 8-10 % faster than one call for 6.8 and 38.8 MB, and ROW_MAJOR
    arrays 9-13 % faster than COL_MAJOR: do they add up, and where does the split stop paying?). All parts cover every
    PE row, so every part uses every channel. The 8 variants rotate rep by rep; every read is checked."""
    (x, y, w, h), = region(rn)[0]
    n = w * h * L
    kwc = dict(streaming=False, order=MemcpyOrder.COL_MAJOR, data_type=U32)
    base = rng.integers(0, 2 ** 32, n, dtype=np.uint32)
    runner.memcpy_h2d(BUF, base, x, y, w, h, L, nonblock=False, **kwc)
    cube = base.reshape(L, w, h)                                    # COL_MAJOR: [word][PE column][PE row]
    variants = []
    for m in (1, 2, 4, 8):
        if m > w:
            continue
        edges = [w * i // m for i in range(m + 1)]
        for onm, o in (("col", MemcpyOrder.COL_MAJOR), ("row", MemcpyOrder.ROW_MAJOR)):
            parts = []
            for i in range(m):
                x0, wp = edges[i], edges[i + 1] - edges[i]
                sub = cube[:, x0:x0 + wp, :]
                exp = np.ascontiguousarray(sub if onm == "col" else sub.transpose(2, 1, 0)).reshape(-1)
                parts.append((x0, wp, np.zeros(wp * h * L, dtype=np.uint32), exp))
            variants.append((f"{onm}{m}", o, parts))
    one = np.zeros(n, dtype=np.uint32)
    runner.memcpy_d2h(one, BUF, x, y, w, h, L, nonblock=False, **kwc)             # landed
    ts = {v[0]: [] for v in variants}
    ok = True
    nv = len(variants)
    for r in range(args.reps + 1):
        for j in range(nv):
            nm, o, parts = variants[(j + r) % nv]
            for _x0, _wp, buf, _e in parts:
                buf[:] = 0
            t0 = time.perf_counter()
            hs = [runner.memcpy_d2h(buf, BUF, x + x0, y, wp, h, L, nonblock=True, streaming=False, order=o,
                                    data_type=U32) for x0, wp, buf, _e in parts]
            wait_all(hs)
            ts[nm].append(time.perf_counter() - t0)
            good = all(np.array_equal(buf, e) for _x0, _wp, buf, e in parts)
            if not good and ok:
                print(f"  MISMATCH {rn} L={L} parts {nm} rep {r}")
            ok &= good
    mb = 4e-6 * n
    txt = "  ".join(f"{nm} {min(v[1:]) * 1e3:.3f}/{np.median(v[1:]) * 1e3:.3f}" for nm, v in ts.items())
    print(f"  {rn:7s} L={L:3d} one read of {mb:.3f} MB as m column ranges, ms min/median: {txt}  {'ok' if ok else 'FAIL'}")
    print(f"RESULT_PARTS,{rn},{L},{mb:.4f}," + ",".join(f"{nm}={min(v[1:]) * 1e3:.4f}/{np.median(v[1:]) * 1e3:.4f}"
                                                      for nm, v in ts.items()) + f",{'PASS' if ok else 'FAIL'}")
    return ok


def run_tailq(yr, Ly, Lx, Lfull, spec):
    """The transfer pattern of the DLD two-region read that ended in a simulator failure (S = 8,
    --y-tail --io16 y: sequences of 1, 1, 1, 2, 2, 2, 1 queued solves, twice), without the solver: per solve an
    H2D of Lx words into the x columns, a launch, a D2H of Ly words from the whole region and a D2H of ONE word from
    the PE columns a0 .. a0 + k - 1 (a range that does not start at the west edge), all nonblocking; one wait per
    sequence; then a blocking D2H of Lfull words (the driver's check read). Everything read is compared.
    Test spec: grid:<Ly>:tailq:<Lx>:<Lfull>:<x region>-<a0>-<k>, e.g. grid:66:tailq:125:134:cols2-4-4."""
    assert BUF2 is not None
    xr, a0, k = spec.split("-")
    (yx, yy, yw, yh), = region(yr)[0]
    (xx, xy, xw, xh), = region(xr)[0]
    a0, k, Lfull = int(a0), int(k), int(Lfull)
    assert a0 + k <= yw and Lfull >= Ly
    kw = dict(streaming=False, order=ORD, data_type=U32)
    ybase = rng.integers(0, 2 ** 32, yw * yh * Lfull, dtype=np.uint32)
    runner.memcpy_h2d(BUF, ybase, yx, yy, yw, yh, Lfull, nonblock=False, **kw)
    stat0 = np.zeros(k * yh, dtype=np.uint32)
    runner.memcpy_d2h(stat0, STAT, yx + a0, yy, k, yh, 1, nonblock=False, **kw)       # what the tail read must return
    head_ref = ybase[:yw * yh * Ly] if ORD == MemcpyOrder.COL_MAJOR else None
    ok, nseq, nsolve = True, 0, 0
    full = np.zeros(yw * yh * Lfull, dtype=np.uint32)
    for r in range(args.reps + 1):
        for K in (1, 1, 1, 2, 2, 2, 1):
            xs = [rng.integers(0, 2 ** 32, xw * xh * Lx, dtype=np.uint32) for _ in range(K)]
            heads = [np.zeros(yw * yh * Ly, dtype=np.uint32) for _ in range(K)]
            tails = [np.zeros(k * yh, dtype=np.uint32) for _ in range(K)]
            hs = []
            for j in range(K):
                hs.append(runner.memcpy_h2d(BUF2, xs[j], xx, xy, xw, xh, Lx, nonblock=True, **kw))
                runner.launch("touch", nonblock=True)
                hs.append(runner.memcpy_d2h(heads[j], BUF, yx, yy, yw, yh, Ly, nonblock=True, **kw))
                hs.append(runner.memcpy_d2h(tails[j], STAT, yx + a0, yy, k, yh, 1, nonblock=True, **kw))
            wait_all(hs)
            runner.memcpy_d2h(full, BUF, yx, yy, yw, yh, Lfull, nonblock=False, **kw)
            good = np.array_equal(full, ybase) and all(np.array_equal(t, stat0) for t in tails)
            if head_ref is not None:
                good &= all(np.array_equal(h_, head_ref) for h_ in heads)
            if not good and ok:
                print(f"  MISMATCH tailq rep {r} sequence of {K}")
            ok &= bool(good)
            nseq += 1
            nsolve += K
            print(f"  tailq rep {r} sequence of {K}: {'ok' if good else 'FAIL'} ({nsolve} solves so far)", flush=True)
    print(f"RESULT_TAILQ,{yr},{Ly},{xr},{Lx},cols{a0}+{k},{nseq},{nsolve},{'PASS' if ok else 'FAIL'}")
    return ok


def run_split(yr, Ly, Lx, K, xr):
    """A y read in two regions against one: the last word(s) of the outputs are needed only in the PE
    columns of the busiest classes, so  [D2H of Ly - Lx words from the whole region yr] + [D2H of Lx words from xr]
    moves fewer bytes than one D2H of Ly words from yr, at the price of a second call. Both variants interleaved rep
    by rep, K transfers queued per wait; ms per transfer."""
    assert BUF2 is not None
    (yx, yy, yw, yh), = region(yr)[0]
    (xx, xy, xw, xh), = region(xr)[0]
    n1, n2, nf = yw * yh * (Ly - Lx), xw * xh * Lx, yw * yh * Ly
    kw = dict(streaming=False, order=ORD, data_type=U32)
    ybase = rng.integers(0, 2 ** 32, nf, dtype=np.uint32)
    tbase = rng.integers(0, 2 ** 32, n2, dtype=np.uint32)
    runner.memcpy_h2d(BUF, ybase, yx, yy, yw, yh, Ly, nonblock=False, **kw)
    runner.memcpy_h2d(BUF2, tbase, xx, xy, xw, xh, Lx, nonblock=False, **kw)
    full = [np.zeros(nf, dtype=np.uint32) for _ in range(K)]
    head = [np.zeros(n1, dtype=np.uint32) for _ in range(K)]
    tail = [np.zeros(n2, dtype=np.uint32) for _ in range(K)]
    runner.memcpy_d2h(tail[0], BUF2, xx, xy, xw, xh, Lx, nonblock=False, **kw)       # landed
    t1s, t2s, ok = [], [], True
    for r in range(args.reps + 1):
        for a in full + head + tail:
            a[:] = 0
        def one_call():
            t_ = time.perf_counter()
            wait_all([runner.memcpy_d2h(full[k], BUF, yx, yy, yw, yh, Ly, nonblock=True, **kw) for k in range(K)])
            return time.perf_counter() - t_

        def two_calls():
            t_ = time.perf_counter()
            hs = []
            for k in range(K):
                hs.append(runner.memcpy_d2h(head[k], BUF, yx, yy, yw, yh, Ly - Lx, nonblock=True, **kw))
                hs.append(runner.memcpy_d2h(tail[k], BUF2, xx, xy, xw, xh, Lx, nonblock=True, **kw))
            wait_all(hs)
            return time.perf_counter() - t_

        # the order alternates rep by rep: in one session the variant measured second was ahead by more than its bytes
        if r % 2 == 0:
            ta_ = one_call()
            tb_ = two_calls()
        else:
            tb_ = two_calls()
            ta_ = one_call()
        t1s.append(ta_)
        t2s.append(tb_)
        # COL_MAJOR: the word index is the slowest, so the first Ly - Lx words per PE are a prefix of the array
        good = (all(np.array_equal(a, ybase) for a in full) and all(np.array_equal(a, tbase) for a in tail)
                and (args.order != "col" or all(np.array_equal(a, ybase[:n1]) for a in head)))
        if not good and ok:
            print(f"  MISMATCH {yr} L={Ly} split rep {r}: a read differs from what was loaded")
        ok &= good
    a1, a2 = np.array(t1s[1:]) * 1e3 / K, np.array(t2s[1:]) * 1e3 / K
    first = "".join("1" if (r_ % 2 == 0) else "2" for r_ in range(1, args.reps + 1))     # which variant went first
    mb1, mb2 = 4e-6 * nf, 4e-6 * (n1 + n2)
    print(f"  y {yr:7s} L={Ly:3d} K={K:2d}  one call {mb1:7.3f} MB: min {a1.min():7.3f} med {np.median(a1):7.3f} ms   "
          f"two calls ({Ly - Lx} word(s) + {Lx} from {xr}) {mb2:7.3f} MB: min {a2.min():7.3f} med {np.median(a2):7.3f} ms  "
          f"{'ok' if ok else 'FAIL'}  one={[round(v, 3) for v in a1]} two={[round(v, 3) for v in a2]} first={first}")
    print(f"RESULT_SPLIT,{yr},{Ly},{xr},{Lx},{K},{mb1:.4f},{a1.min():.4f},{np.median(a1):.4f},{mb2:.4f},{a2.min():.4f},"
          f"{np.median(a2):.4f},{'PASS' if ok else 'FAIL'}")
    return ok


def run_pipe(yr, Ly, mode, Lx, K, xr, label=None):
    """K queued solves, see the docstring. Timed: from the first call to the last task done; reported per solve."""
    assert BUF2 is not None, "pipe tests need a build with buf2"
    (yx, yy, yw, yh), = region(yr)[0]
    (xx, xy, xw, xh), = region(xr)[0]
    ny, nx = yw * yh * Ly, xw * xh * Lx
    ybase = rng.integers(0, 2 ** 32, ny, dtype=np.uint32)
    xs = [rng.integers(0, 2 ** 32, nx, dtype=np.uint32) for _ in range(K)]
    outs = [np.zeros(ny, dtype=np.uint32) for _ in range(K)]
    one = np.zeros(xw * xh, dtype=np.uint32)
    kw = dict(streaming=False, order=ORD, data_type=U32)
    runner.memcpy_h2d(BUF, ybase, yx, yy, yw, yh, Ly, nonblock=False, **kw)
    nb = mode != "pipe_block"
    assert mode in ("pipe", "pipe_block", "pipe_d2h", "pipe_h2d", "pipe_nl", "pipe_call"), mode
    no_args = np.zeros(0, dtype=np.uint32)
    ts, ok = [], True
    for r in range(args.reps + 1):
        for o in outs:
            o[:] = 0
        hs = []
        t0 = time.perf_counter()
        for k in range(K):
            if mode != "pipe_d2h":
                hs.append(runner.memcpy_h2d(BUF2, xs[k], xx, xy, xw, xh, Lx, nonblock=nb, **kw))
            if mode in ("pipe", "pipe_block"):              # pipe_nl: the same without the launch (its cost)
                runner.launch("touch", nonblock=nb)
            elif mode == "pipe_call":                        # SdkRuntime.call: launch without the type checking
                runner.call("touch", no_args, nonblock=nb)
            if mode != "pipe_h2d":
                hs.append(runner.memcpy_d2h(outs[k], BUF, yx, yy, yw, yh, Ly, nonblock=nb, **kw))
        if mode == "pipe_h2d":                           # H2D alone: fenced by a 1-word D2H of the x region
            hs.append(runner.memcpy_d2h(one, STAT, xx, xy, xw, xh, 1, nonblock=nb, **kw))
        if nb:
            wait_all(hs)
        ts.append(time.perf_counter() - t0)
        if mode != "pipe_h2d":
            good = all(np.array_equal(o, ybase) for o in outs)
            if not good and ok:
                print(f"  MISMATCH {yr} L={Ly} {mode} rep {r}: a D2H of buf differs from what was loaded")
            ok &= good
        if mode != "pipe_d2h":
            back = np.zeros(nx, dtype=np.uint32)
            runner.memcpy_d2h(back, BUF2, xx, xy, xw, xh, Lx, nonblock=False, **kw)
            good = np.array_equal(back, xs[K - 1])
            if not good and ok:
                print(f"  MISMATCH {xr} Lx={Lx} {mode} rep {r}: buf2 differs from the last H2D")
            ok &= good
    tt = np.array(ts[1:]) * 1e3 / K
    mb_in = 0.0 if mode == "pipe_d2h" else 4e-6 * nx
    mb_out = 4e-6 * (xw * xh / K) if mode == "pipe_h2d" else 4e-6 * ny
    gbs = (mb_in + mb_out) / tt.min()
    print(f"  y {yr:7s} L={Ly:3d}  x {xr:7s} Lx={Lx:3d} {mode:10s} K={K:2d} in {mb_in:7.3f} MB out {mb_out:7.3f} MB  "
          f"per solve min {tt.min():7.3f} med {np.median(tt):7.3f} ms ({gbs:5.2f} GB/s)  {'ok' if ok else 'FAIL'}  "
          f"all={[round(v, 3) for v in tt]}")
    print(f"RESULT_PIPE,{yr},{Ly},{xr},{Lx},{label or mode},{K},{mb_in:.4f},{mb_out:.4f},{tt.min():.4f},{np.median(tt):.4f},"
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def ov_cfg(units, grain, L, kind, rect):
    x0, y0, w, h = rect
    c = np.array([x0, w, y0, h, 0, 1, L, 0, 0, units, grain, L, kind], dtype=np.uint32)
    runner.memcpy_h2d(CFG, np.tile(c, n_pes), 0, 0, W, H, 13, streaming=False, order=MemcpyOrder.ROW_MAJOR,
                      data_type=U32, nonblock=False)
    runner.launch("ovset", nonblock=False)


def read_ostat():
    st = np.zeros(8 * n_pes, dtype=np.uint32)
    runner.memcpy_d2h(st, OSTAT, 0, 0, W, H, 8, streaming=False, order=MemcpyOrder.ROW_MAJOR, data_type=U32,
                      nonblock=False)
    return st.reshape(H, W, 8)


CLK_MHZ = 850.0


def run_ov(rn, L, T_us, grain, K):
    assert OX is not None, "ov tests need a build with ox0/ox1/oy0/oy1"
    (xx, xy, xw, xh), = region(rn)[0]
    rect = (xx, xy, xw, xh)
    n = xw * xh * L
    kw = dict(streaming=False, order=ORD, data_type=U32)
    C = np.uint32(0xA5A5A5A5)
    one = np.zeros(1, dtype=np.uint32)
    # calibrate the loop units to T_us (serial launches, no transfers; max over PEs of a cycle's TSC cycles)
    units = 2000
    for _ in range(3):
        ov_cfg(units, grain, L, 1, rect)
        for _k in range(3):
            runner.launch("ovgo", np.uint16(0), nonblock=False)
        cyc = int(read_ostat()[:, :, 2].max())
        units = max(1, int(round(units * T_us * CLK_MHZ / max(cyc, 1))))
    ov_cfg(units, grain, L, 1, rect)
    runner.launch("ovgo", np.uint16(0), nonblock=False)
    t_cal = float(read_ostat()[:, :, 2].max()) / CLK_MHZ
    print(f"  ov {rn} L={L} T={T_us} us grain={grain}: {units} loop units -> {t_cal:.1f} us of work per cycle")
    ok_all = True
    res = {}
    for seq in ("work", "xfer", "serial", "pipe", "one", "one_stream"):
        kind = {"pipe": 0, "one_stream": 2}.get(seq, 1)
        ts, ok, held, wmax, wmean = [], True, 0, 0.0, 0.0
        Kq = K if not seq.startswith("one") else max(4, K // 2)
        for r in range(args.reps + 1):
            xs = [rng.integers(0, 2 ** 32, n, dtype=np.uint32) for _ in range(Kq)]
            outs = [np.zeros(n, dtype=np.uint32) for _ in range(Kq)]
            ov_cfg(units, grain, L, kind, rect)
            hs = []
            t0 = time.perf_counter()
            if seq == "work":
                for k in range(Kq):
                    runner.launch("ovgo", np.uint16(k % 2), nonblock=True)
                hs.append(runner.memcpy_d2h(one, OSTAT, 0, 0, 1, 1, 1, nonblock=True, **kw))
            elif seq == "xfer":
                for k in range(Kq):
                    hs.append(runner.memcpy_h2d(OX[k % 2], xs[k], xx, xy, xw, xh, L, nonblock=True, **kw))
                    hs.append(runner.memcpy_d2h(outs[k], OY[k % 2], xx, xy, xw, xh, L, nonblock=True, **kw))
            elif seq == "serial":
                for k in range(Kq):
                    hs.append(runner.memcpy_h2d(OX[k % 2], xs[k], xx, xy, xw, xh, L, nonblock=True, **kw))
                    runner.launch("ovgo", np.uint16(k % 2), nonblock=True)
                    hs.append(runner.memcpy_d2h(outs[k], OY[k % 2], xx, xy, xw, xh, L, nonblock=True, **kw))
            elif seq == "pipe":
                hs.append(runner.memcpy_h2d(OX[0], xs[0], xx, xy, xw, xh, L, nonblock=True, **kw))
                runner.launch("ovgo", np.uint16(0), nonblock=True)
                for k in range(1, Kq):
                    hs.append(runner.memcpy_h2d(OX[k % 2], xs[k], xx, xy, xw, xh, L, nonblock=True, **kw))
                    runner.launch("ovgo", np.uint16(k % 2), nonblock=True)
                    hs.append(runner.memcpy_d2h(outs[k - 1], OY[(k - 1) % 2], xx, xy, xw, xh, L, nonblock=True,
                                                **kw))
                runner.launch("ovdrain", nonblock=True)
                hs.append(runner.memcpy_d2h(outs[Kq - 1], OY[(Kq - 1) % 2], xx, xy, xw, xh, L, nonblock=True, **kw))
            else:                                   # one cycle at a time
                for k in range(Kq):
                    h1 = runner.memcpy_h2d(OX[k % 2], xs[k], xx, xy, xw, xh, L, nonblock=True, **kw)
                    runner.launch("ovgo", np.uint16(k % 2), nonblock=True)
                    if seq == "one":
                        h2 = runner.memcpy_d2h(outs[k], OY[k % 2], xx, xy, xw, xh, L, nonblock=True, **kw)
                    else:
                        h2 = runner.memcpy_d2h(outs[k], D2H, xx, xy, xw, xh, L, streaming=True, order=ORD,
                                               data_type=U32, nonblock=True)
                    runner.task_wait(h1)
                    runner.task_wait(h2)
            wait_all(hs)
            ts.append(time.perf_counter() - t0)
            st = read_ostat()
            held += int(st[:, :, 5].sum())
            bad_state = int(st[:, :, 7].sum())
            cnt = st[:, :, 0].astype(np.float64)
            if seq != "xfer":
                wmax = max(wmax, float(st[:, :, 2].max()) / CLK_MHZ)
                wmean = float((st[:, :, 1] / np.maximum(cnt, 1)).mean()) / CLK_MHZ
                done_ok = bool((cnt == Kq).all())
                if not done_ok and ok:
                    print(f"  MISMATCH ov {seq}: cycles done per PE {int(cnt.min())}..{int(cnt.max())}, want {Kq}")
                ok &= done_ok
            if seq != "work" and seq != "xfer":
                good = all(np.array_equal(o, xk ^ C) for o, xk in zip(outs, xs))
                if not good and ok:
                    nbad = sum(not np.array_equal(o, xk ^ C) for o, xk in zip(outs, xs))
                    print(f"  MISMATCH ov {seq} rep {r}: {nbad} of {Kq} y differ from x ^ C")
                ok &= good
            if bad_state and ok:
                print(f"  MISMATCH ov {seq}: {bad_state} unexpected states")
                ok = False
        tt = np.array(ts[1:]) * 1e3 / Kq
        mb_in = 0.0 if seq == "work" else 4e-6 * n
        mb_out = 0.0 if seq == "work" else 4e-6 * n
        res[seq] = (tt.min(), np.median(tt))
        print(f"  ov {rn} L={L} T={T_us} grain={grain} {seq:10s} K={Kq:2d} per cycle min {tt.min():7.3f} med "
              f"{np.median(tt):7.3f} ms  work max {wmax:7.1f} us mean {wmean:7.1f} us  held {held}  "
              f"{'ok' if ok else 'FAIL'}")
        print(f"RESULT_OV,{rn},{L},{T_us},{grain},{Kq},{seq},{mb_in:.4f},{mb_out:.4f},{tt.min():.4f},"
              f"{np.median(tt):.4f},{wmax:.1f},{wmean:.1f},{held},{'PASS' if ok else 'FAIL'}")
        ok_all &= ok
    m = max(res["work"][0], res["xfer"][0])
    print(f"  ov {rn} L={L} T={T_us} grain={grain}: pipe / max(work, xfer) = {res['pipe'][0] / m:.3f} (min), serial / "
          f"(work + xfer) = {res['serial'][0] / (res['work'][0] + res['xfer'][0]):.3f}; one_stream / one = "
          f"{res['one_stream'][0] / res['one'][0]:.3f}")
    return ok_all


all_ok = True
try:
    tl = []
    for _ in range(args.reps + 1):
        t = time.perf_counter(); runner.launch("touch", nonblock=False); tl.append(time.perf_counter() - t)
    print(f"empty launch (blocking): min {min(tl[1:]) * 1e3:.3f} ms median {np.median(tl[1:]) * 1e3:.3f} ms")
    print(f"channel bands (y0, rows): {BANDS}")
    for tst in TESTS:
        rn, L, modes = tst[:3]
        for m in modes:
            t = time.perf_counter()
            if m == "split":
                all_ok &= run_split(rn, L, *tst[3:])
            elif m == "waits":
                all_ok &= run_waits(rn, L)
            elif m == "parts":
                all_ok &= run_parts(rn, L)
            elif m == "tailq":                           # grid:66:tailq:125:134:cols2-4-4
                all_ok &= run_tailq(rn, L, *tst[3:])
            elif m == "ov":
                all_ok &= run_ov(rn, L, *tst[3:])
            elif m.startswith("pipe"):
                if m.endswith("_rm"):                    # the same sequence with ROW_MAJOR host arrays
                    _sv = ORD
                    ORD = MemcpyOrder.ROW_MAJOR
                    try:
                        all_ok &= run_pipe(rn, L, m[:-3], *tst[3:], label=m)
                    finally:
                        ORD = _sv
                else:
                    all_ok &= run_pipe(rn, L, m, *tst[3:])
            else:
                if m.startswith(("stream_pushq", "stream_echoq")):
                    all_ok &= run_streamq(rn, L, m)
                else:
                    all_ok &= run_sink(rn, L) if m == "stream_sink" else run_mode(rn, L, m)
            print(f"    ({rn} L={L} {m}: test wall {time.perf_counter() - t:.2f} s)")
finally:
    runner.stop()
print(f"streambench {'PASS' if all_ok else 'FAIL'}")
