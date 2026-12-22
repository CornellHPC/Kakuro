#!/usr/bin/env cs_python
"""
run_io.py — on-appliance memcpy bandwidth measurement.

For each size L (u32 words per PE): time blocking memcpy_h2d and memcpy_d2h of
buf[0:L] over the whole W x H grid, verify the round trip, and report GB/s
(bytes = L * W * H * 4). Also times an empty launch (host->device command
round trip). Optionally repeats the H2D with MEMCPY_16BIT (u32 container, as
Cerebras' spmv-hypersparse does) to see whether 16-bit copy mode works here
and what it costs.

RESULT,io,W,H,channels,L,h2d_GBs,d2h_GBs,h2d_s,d2h_s,launch_us,ok
RESULT,iort,W,H,channels,L,total_min_s,total_median_s,ok   (per rep: H2D [+ barrier] + empty launch + D2H)
RESULT,ioland,W,H,channels,L,h2d_landed_GBs,d2h_GBs,h2d_landed_s,d2h_s,barrier_min_s,ok   (--barrier only)

Correctness: every rep compares the D2H read-back with what was sent; once per
run the `checksum` kernel fingerprints each PE's whole buf on device (XOR and the sum of
the low 16-bit halves) and the host compares the grid totals with the data it sent
(verifies H2D independently of D2H).
On the simulator the GB/s are not hardware numbers.
"""
import argparse
import gc
import json
import resource
import sys
import time

import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--cmaddr", default=None)
ap.add_argument("--sizes", default="16,256,1024,4096")
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--try16", action="store_true")
ap.add_argument("--barrier", action="store_true",
                help="after each H2D, read 1 word from every PE (D2H of chk) before the launch: returns only "
                     "once every PE holds the H2D data, so H2D + barrier = time until landed (a blocking H2D "
                     "returns before that)")
args = ap.parse_args()
sys.stdout.reconfigure(line_buffering=True)


def peak_gb():
    """Peak resident memory of this process so far (ru_maxrss: KiB on Linux, bytes on macOS)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**30 if sys.platform == "darwin" else r / 2**20


def eq_low16(a, b, step=1 << 26):
    """a & 0xFFFF == b & 0xFFFF, compared in slices (no full-size temporaries)."""
    for i in range(0, a.size, step):
        if not np.array_equal(a[i:i + step] & 0xFFFF, b[i:i + step] & 0xFFFF):
            return False
    return True

with open("artifact_path.json", encoding="utf-8") as f:
    cfg = json.load(f)
with open(f"{args.name}/out.json", encoding="utf-8") as f:
    P = json.load(f)["params"]
W, H, N = int(P["W"]), int(P["H"]), int(P["N"])
n_pes = W * H
sizes = [int(s) for s in args.sizes.split(",") if 0 < int(s) <= N]
assert N * W * H < 2**31, f"N*W*H = {N * W * H:,} >= 2^31: memcpy element count overflows; lower N"
channels = cfg.get("channels", "?")
target = ("hardware " + args.cmaddr) if args.cmaddr else ("local simulator" if cfg.get("local") else "simulator")

runner = SdkRuntime(args.name, cmaddr=args.cmaddr, suppress_simfab_trace=True)
runner.load(); runner.run()
buf_id = runner.get_id("buf"); chk_id = runner.get_id("chk")
bar = np.empty(W * H, dtype=np.uint32)   # --barrier read-back target
rng = np.random.default_rng(0)
print(f"settings: target={target}, grid {W}x{H} = {n_pes:,} PEs, buf N={N} u32 words/PE, "
      f"channels={channels}, fabric_dims={cfg.get('fabric_dims', '?')}, "
      f"width_west_buf={cfg.get('width_west_buf', 0)}, width_east_buf={cfg.get('width_east_buf', 0)}")
print(f"  sizes L={sizes} u32 words/PE per transfer, reps={args.reps} (min reported, all listed), "
      f"32-bit copy mode, COL_MAJOR, blocking; bytes = L * PEs * 4")
try:
    # empty-launch round trip
    ts = []
    for _ in range(args.reps):
        t = time.perf_counter(); runner.launch("touch", nonblock=False); ts.append(time.perf_counter() - t)
    launch_us = min(ts) * 1e6
    print(f"empty launch round trip: min {launch_us:.0f} us, median {np.median(ts)*1e6:.0f} us, "
          f"all us={[round(v * 1e6) for v in ts]}")

    print(f"{'L':>6} {'MB':>9} {'h2d min s':>10} {'h2d GB/s':>9} {'d2h min s':>10} {'d2h GB/s':>9} {'ok':>3}")
    for L in sizes:
        data = rng.integers(0, 2**31, L * n_pes, dtype=np.uint32)
        mb = L * n_pes * 4 / 1e6
        th, td, tl, tb, ok = [], [], [], [], True
        for rep in range(args.reps):
            t = time.perf_counter()
            runner.memcpy_h2d(buf_id, data, 0, 0, W, H, L, streaming=False,
                              order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
            th.append(time.perf_counter() - t)
            if args.barrier:
                t = time.perf_counter()
                runner.memcpy_d2h(bar, chk_id, 0, 0, W, H, 1, streaming=False,
                                  order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
                tb.append(time.perf_counter() - t)
            else:
                tb.append(0.0)
            t = time.perf_counter(); runner.launch("touch", nonblock=False); tl.append(time.perf_counter() - t)
            back = np.empty(L * n_pes, dtype=np.uint32)
            t = time.perf_counter()
            runner.memcpy_d2h(back, buf_id, 0, 0, W, H, L, streaming=False,
                              order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
            td.append(time.perf_counter() - t)
            same = bool(np.array_equal(back, data))
            if not same and ok:
                bad = np.flatnonzero(back != data)
                print(f"  MISMATCH L={L} rep {rep}: {bad.size:,} of {data.size:,} words differ; first at flat "
                      f"index {bad[0]} (sent {data[bad[0]]}, got {back[bad[0]]})")
            ok &= same
        h2d_gbs = mb / 1e3 / min(th); d2h_gbs = mb / 1e3 / min(td)
        print(f"{L:>6} {mb:>9.1f} {min(th):>10.4f} {h2d_gbs:>9.2f} {min(td):>10.4f} {d2h_gbs:>9.2f} {'y' if ok else 'N':>3}"
              f"   h2d s={[round(v, 4) for v in th]} d2h s={[round(v, 4) for v in td]}")
        print(f"RESULT,io,{W},{H},{channels},{L},{h2d_gbs:.3f},{d2h_gbs:.3f},{min(th):.5f},{min(td):.5f},"
              f"{launch_us:.0f},{'PASS' if ok else 'FAIL'}")
        rt = [a + b + c + d for a, b, c, d in zip(th, tb, tl, td)]   # data on + (empty) kernel + data off, per rep
        print(f"  round trip (H2D{' + barrier' if args.barrier else ''} + empty launch + D2H): min {min(rt):.4f} s, "
              f"median {np.median(rt):.4f} s, all s={[round(v, 4) for v in rt]}  (launch s={[round(v, 5) for v in tl]})")
        if args.barrier:
            land = [a + b for a, b in zip(th, tb)]
            print(f"  H2D until landed (call + barrier): min {min(land):.4f} s = {mb/1e3/min(land):.2f} GB/s "
                  f"(call alone {min(th):.4f} s); D2H {min(td):.4f} s = {mb/1e3/min(td):.2f} GB/s; "
                  f"barrier s={[round(v, 4) for v in tb]}")
            print(f"RESULT,ioland,{W},{H},{channels},{L},{mb/1e3/min(land):.3f},{mb/1e3/min(td):.3f},{min(land):.5f},"
                  f"{min(td):.5f},{min(tb):.5f},{'PASS' if ok else 'FAIL'}")
        print(f"RESULT,iort,{W},{H},{channels},{L},{min(rt):.5f},{np.median(rt):.5f},{'PASS' if ok else 'FAIL'}")
        del data, back
        gc.collect()
        print(f"  (host process peak memory so far: {peak_gb():.1f} GB)")

    # device-side check of the H2D path: fill the whole buf (L = N), sum it on device
    data = rng.integers(0, 2**31, N * n_pes, dtype=np.uint32)
    runner.memcpy_h2d(buf_id, data, 0, 0, W, H, N, streaming=False,
                      order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
    runner.launch("checksum", nonblock=False)
    chk = np.zeros(3 * n_pes, dtype=np.uint32)
    runner.memcpy_d2h(chk, chk_id, 0, 0, W, H, 3, streaming=False,
                      order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
    chk = chk.reshape(3, n_pes)          # COL_MAJOR: word index outermost (layout-agnostic totals below)
    dev_xor = int(np.bitwise_xor.reduce(chk[0]))
    host_xor = int(np.bitwise_xor.reduce(data))
    dev_lo = int(chk[1].astype(np.uint64).sum())
    host_lo = int((data & 0xFFFF).astype(np.uint64).sum())
    n_ok = bool(np.all(chk[2] == N))
    chk_ok = dev_xor == host_xor and dev_lo == host_lo and n_ok
    print(f"device checksum after full-buffer H2D: xor dev {dev_xor} host {host_xor}; "
          f"low-half sum dev {dev_lo} host {host_lo}; N on every PE {n_ok} -> {'OK' if chk_ok else 'MISMATCH'}")
    print(f"RESULT,iochk,{W},{H},{channels},{N},{'PASS' if chk_ok else 'FAIL'}")

    del data, chk
    gc.collect()

    if args.try16:
        print(f"starting 16-bit copy test, {sizes[-1] * n_pes * 4 / 1e9:.1f} GB host arrays; "
              f"host peak memory so far {peak_gb():.1f} GB", flush=True)
        L = sizes[-1]
        vals = rng.integers(0, 2**16, L * n_pes, dtype=np.uint32)   # u16 in u32 container
        try:
            t = time.perf_counter()
            runner.memcpy_h2d(buf_id, vals, 0, 0, W, H, L, streaming=False,
                              order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_16BIT, nonblock=False)
            t16 = time.perf_counter() - t
            runner.launch("checksum", nonblock=False)
            # 16-bit copy packs values into the low halves; read back 32-bit and inspect
            back = np.empty(L * n_pes, dtype=np.uint32)
            runner.memcpy_d2h(back, buf_id, 0, 0, W, H, L, streaming=False,
                              order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_16BIT, nonblock=False)
            same = eq_low16(back, vals)
            print(f"  (host peak memory after the 16-bit round trip: {peak_gb():.1f} GB)")
            print(f"MEMCPY_16BIT copy mode: h2d {t16:.4f}s for {L*n_pes*2/1e6:.1f} MB of u16 "
                  f"({L*n_pes*2/1e9/t16:.2f} GB/s payload), round trip {'OK' if same else 'MISMATCH'}")
            print(f"RESULT,io16,{W},{H},{channels},{L},{t16:.5f},{'PASS' if same else 'FAIL'}")
        except Exception as e:   # noqa: BLE001
            print(f"MEMCPY_16BIT copy mode: FAILED ({e})")
            print(f"RESULT,io16,{W},{H},{channels},{L},nan,ERROR")
finally:
    runner.stop()
