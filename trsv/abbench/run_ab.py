#!/usr/bin/env cs_python
"""
run_ab.py — on-appliance Experiment 2b: how long does memcpy take to put A
(the solve's per-PE tables) and b (x_local) on the chip, and to read y back,
at the real sizes, with no solve in between.

Per rep: H2D every A table separately, H2D x_local, launch `checksum`
(verifies the data, copies x -> y on device), D2H y_local, D2H chk. Reports
MB, seconds and GB/s per array and for the groups A / b / y, the empty-launch
round trip, and the ratio of each copy to the modelled solve time.

RESULT_AB,S,channels,K,nnz,A_MB,A_s,A_GBs,b_MB,b_s,b_GBs,y_MB,y_s,y_GBs,launch_us,model_solve_ms,status
RESULT_AB_TOTAL,S,channels,first_min_s,first_median_s,per_solve_min_ms,per_solve_median_ms,model_solve_ms,status
  (first = all A tables + b + launch + y back; per solve = b + launch + y back, A already on chip)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder

# appliance: the trsv modules are staged into the cwd; local runs: import them from ../
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from compile_trsv import build_matrix   # noqa: E402
from trsv_partition import plan_partition, build_buffers, describe, device_params
from predict_trsv import predict_cycles

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--cmaddr", default=None)
ap.add_argument("--reps", type=int, default=3)
args = ap.parse_args()
sys.stdout.reconfigure(line_buffering=True)

with open("artifact_path.json", encoding="utf-8") as f:
    cfg = json.load(f)
with open(f"{args.name}/out.json", encoding="utf-8") as f:
    P = json.load(f)["params"]
S = int(P["S"]); n_pes = S * S
mcfg = dict(cfg["matrix"])
# appliance: the matrix was staged into the cwd; local runs: the original path exists
if mcfg.get("file") and not os.path.exists(mcfg["file"]):
    mcfg["file"] = os.path.basename(mcfg["file"])
if mcfg.get("cutoffs") and not os.path.exists(mcfg["cutoffs"]):
    mcfg["cutoffs"] = os.path.basename(mcfg["cutoffs"])

t0 = time.perf_counter()
A, cut = build_matrix(mcfg)
pl = plan_partition(A, cut, S, int(cfg["chunk"]))
del A
print(describe(pl))
for k, v in device_params(pl).items():
    if k in P:
        assert int(P[k]) == int(v), f"compile-time {k}={P[k]} != plan {v}"
pred = predict_cycles(pl)
model_ms = pred["total"] / 850e3
print(f"  plan {time.perf_counter()-t0:.1f}s; modelled solve {pred['total']:,} cycles = {model_ms:.3f} ms @850MHz")

x = np.random.default_rng(1).random(pl.K).astype(np.float32)
bufs = build_buffers(pl, x)
a_names = [n for n in bufs if n != "x_local"]
MB = lambda b: b / 1e6     # noqa: E731

runner = SdkRuntime(args.name, cmaddr=args.cmaddr, suppress_simfab_trace=True)
runner.load(); runner.run()
status = "FAIL"
try:
    ids = {n: runner.get_id(n) for n in list(bufs) + ["y_local", "chk"]}
    lt = []
    for _ in range(args.reps):
        t = time.perf_counter(); runner.launch("touch", nonblock=False); lt.append(time.perf_counter() - t)
    launch_us = min(lt) * 1e6
    per = {n: [] for n in bufs}
    ty, tc = [], []
    y_flat = np.zeros(pl.MAX_XY * n_pes, np.float32)
    chk = np.zeros(4 * n_pes, np.float32)
    for r in range(args.reps):
        for n, (flat, L) in bufs.items():
            t = time.perf_counter()
            runner.memcpy_h2d(ids[n], flat, 0, 0, S, S, L, streaming=False, order=MemcpyOrder.COL_MAJOR,
                              data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
            per[n].append(time.perf_counter() - t)
        t = time.perf_counter(); runner.launch("checksum", nonblock=False); tc.append(time.perf_counter() - t)
        t = time.perf_counter()
        runner.memcpy_d2h(y_flat, ids["y_local"], 0, 0, S, S, pl.MAX_XY, streaming=False,
                          order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
        ty.append(time.perf_counter() - t)
    runner.memcpy_d2h(chk, ids["chk"], 0, 0, S, S, 4, streaming=False, order=MemcpyOrder.COL_MAJOR,
                      data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
finally:
    runner.stop()

# ---- verification: device checksums vs host, and y == x round trip
chk = chk.reshape(4, n_pes)
xs = bufs["x_local"][0].reshape(pl.MAX_XY, n_pes).astype(np.float64).sum(axis=0)
ii = (bufs["nz_slot"][0].reshape(pl.MAX_NNZ, n_pes).astype(np.float64).sum(axis=0)
      + bufs["nz_pos"][0].reshape(pl.MAX_NNZ, n_pes).astype(np.float64).sum(axis=0))
rr = bufs["red_pos"][0].reshape(pl.MAX_SLOTS, n_pes).astype(np.float64).sum(axis=0)
ok_x = np.allclose(chk[0], xs, rtol=1e-4, atol=1e-2)
ok_i = np.allclose(chk[1], ii, rtol=1e-5, atol=1.0)
ok_r = np.allclose(chk[2], rr, rtol=1e-5, atol=1.0)
ok_y = np.array_equal(y_flat, bufs["x_local"][0])
status = "PASS" if (ok_x and ok_i and ok_r and ok_y) else "FAIL"
print(f"  verify: x-sum {ok_x} index-sum {ok_i} slot-sum {ok_r} y==x {ok_y} -> {status}")
for name, dev, host, rt, at in (("x-sum", chk[0], xs, 1e-4, 1e-2), ("index-sum", chk[1], ii, 1e-5, 1.0),
                                ("slot-sum", chk[2], rr, 1e-5, 1.0)):
    bad = np.flatnonzero(~np.isclose(dev, host, rtol=rt, atol=at))
    if bad.size:
        q = int(bad[0])
        print(f"    {name}: {bad.size} of {n_pes} PEs differ; first flat PE {q}: device {dev[q]:.6g} host {host[q]:.6g}")
if not ok_y:
    bad = np.flatnonzero(y_flat != bufs["x_local"][0])
    print(f"    y==x: {bad.size} of {y_flat.size} words differ; first at {bad[0]}: "
          f"got {y_flat[bad[0]]:.6g} sent {bufs['x_local'][0][bad[0]]:.6g}")

# ---- report
print(f"\n  settings: S={S} ({n_pes:,} PEs), channels={cfg['channels']}, chunk={cfg['chunk']}, reps={args.reps}, "
      f"target={'hardware ' + args.cmaddr if args.cmaddr else ('local simulator' if cfg.get('local') else 'simulator')}; "
      f"b = x: random U(0,1) per node (seed 1), dense K values")
print(f"  empty launch round trip: {launch_us:.0f} us (all us={[round(v * 1e6) for v in lt]})")
print(f"  {'array':9} {'MB':>9} {'min s':>9} {'GB/s':>7}")
a_b = a_s = 0.0
for n in bufs:
    b = bufs[n][0].nbytes; s = min(per[n])
    print(f"  {n:9} {MB(b):9.1f} {s:9.4f} {b/1e9/s:7.2f}   all s={[round(v, 4) for v in per[n]]}")
    if n in a_names:
        a_b += b; a_s += s
b_b = bufs["x_local"][0].nbytes; b_s = min(per["x_local"])
y_b = y_flat.nbytes; y_s = min(ty)
print(f"\n  A tables : {MB(a_b):9.1f} MB  {a_s:8.3f} s  {a_b/1e9/a_s:6.2f} GB/s   = {a_s*1e3/model_ms:8.1f} x modelled solve (once per matrix)")
print(f"  b = x    : {MB(b_b):9.1f} MB  {b_s:8.4f} s  {b_b/1e9/b_s:6.2f} GB/s   = {b_s*1e3/model_ms:8.2f} x modelled solve (per solve)")
print(f"  y back   : {MB(y_b):9.1f} MB  {y_s:8.4f} s  {y_b/1e9/y_s:6.2f} GB/s   = {y_s*1e3/model_ms:8.2f} x modelled solve (per solve)")
print(f"  checksum launches s={[round(v, 4) for v in tc]}  y D2H s={[round(v, 4) for v in ty]}")
print(f"RESULT_AB,{S},{cfg['channels']},{pl.K},{int(pl.nnz_pe.sum())},{MB(a_b):.1f},{a_s:.4f},{a_b/1e9/a_s:.3f},"
      f"{MB(b_b):.1f},{b_s:.5f},{b_b/1e9/b_s:.3f},{MB(y_b):.1f},{y_s:.5f},{y_b/1e9/y_s:.3f},{launch_us:.0f},"
      f"{model_ms:.3f},{status}")
# end to end, per rep: data on (A + b) + kernel (checksum launch, stands in for the solve) + data off (y)
tot = [sum(per[n][r] for n in bufs) + tc[r] + ty[r] for r in range(args.reps)]
tps = [per["x_local"][r] + tc[r] + ty[r] for r in range(args.reps)]
print(f"  end to end per rep, A + b + launch + y: min {min(tot):.3f} s, median {np.median(tot):.3f} s, "
      f"all s={[round(v, 3) for v in tot]}")
print(f"  per solve (A resident), b + launch + y: min {min(tps)*1e3:.1f} ms, median {np.median(tps)*1e3:.1f} ms, "
      f"all ms={[round(v * 1e3, 1) for v in tps]}; + modelled solve {model_ms:.3f} ms")
print(f"RESULT_AB_TOTAL,{S},{cfg['channels']},{min(tot):.4f},{np.median(tot):.4f},{min(tps)*1e3:.3f},"
      f"{np.median(tps)*1e3:.3f},{model_ms:.3f},{status}")
