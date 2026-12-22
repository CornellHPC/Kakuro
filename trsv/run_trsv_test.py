#!/usr/bin/env cs_python
"""
run_trsv_test.py — on-appliance driver for the 2D-cyclic triangular solve.

Rebuilds the exact matrix compile_trsv.py was sized for (same seed / file),
builds the per-PE tables, copies them to the device, launches trsv_solve,
reads back the distributed y and the per-level TSC stamps, reassembles y and
verifies it against a float64 level-blocked forward substitution.

Invoked by launch_trsv.py (needs artifact_path.json next to it).
"""
import argparse
import json
import os
import sys
import re
import time
import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder

from trsv_gen import reference_solve
from trsv_partition import plan_partition, build_buffers, gather_y, describe, device_params, _flat_from_scatter
from compile_trsv import build_matrix          # same construction as the compile side
from predict_trsv import predict_cycles

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--cmaddr", default=None)
ap.add_argument("--x-seed", type=int, default=None)
ap.add_argument("--rtol", type=float, default=1e-3)
ap.add_argument("--no-verify", action="store_true")
ap.add_argument("--solves", type=int, default=0,
                help="after the verified solve, repeat (x H2D, launch, y D2H) N times and report "
                     "per-solve host I/O time vs on-chip solve time (Experiment 2)")
ap.add_argument("--barrier", action="store_true",
                help="before every launch, read 1 word from every PE (memcpy D2H). Each PE runs its "
                     "memcpy commands in order, so this returns only once every PE has received the "
                     "preceding H2D data: the launch then reaches all PEs with nothing in flight. Timed "
                     "separately; repeats also re-read each PE's start/end stamps")
ap.add_argument("--rhs", default=None,
                help="real right-hand sides from grg_rhs.py (<prefix>_rhs.npz): b = S^T w on the sample nodes. "
                     "The first solve uses rhs 0; repeats cycle through all of them. Every solve is checked "
                     "against pygrgl's per-node values (y_grg), at all nodes and at the mutation nodes")
args = ap.parse_args()
sys.stdout.reconfigure(line_buffering=True)   # keep partial output if the runtime aborts

try:
    with open("/proc/meminfo") as _f:
        print("worker " + _f.readline().strip(), flush=True)
except Exception:
    pass

with open("artifact_path.json", encoding="utf-8") as f:
    cfg = json.load(f)
with open(f"{args.name}/out.json", encoding="utf-8") as f:
    cparams = json.load(f)["params"]

S = int(cparams["S"])
CHUNK = int(cparams["CHUNK"])
TS = int(cparams["MAX_TS_LEVELS"])
n_pes = S * S
mcfg = dict(cfg["matrix"])
# appliance: the matrix was staged into the cwd; local runs: the original path exists
if mcfg.get("file") and not os.path.exists(mcfg["file"]):
    mcfg["file"] = os.path.basename(mcfg["file"])
if mcfg.get("cutoffs") and not os.path.exists(mcfg["cutoffs"]):
    mcfg["cutoffs"] = os.path.basename(mcfg["cutoffs"])

_m = re.search(r"--channels[= ](\d+)", cfg.get("cslc_args", ""))
CHANNELS = int(cfg.get("channels") or (_m.group(1) if _m else 1))
print("=" * 64)
print(" Triangular solve (2D cyclic) — WSE-3")
print("=" * 64)
print(f"  settings: S={S} CHUNK={CHUNK} memcpy channels={CHANNELS} solves={args.solves} "
      f"cslc: {cfg.get('cslc_args', '?')}")
t0 = time.perf_counter()
A, cut = build_matrix(mcfg)
t1 = time.perf_counter()
print(f"  matrix: K={A.shape[0]:,} nnz={A.nnz:,} levels={len(cut)-1}  ({t1-t0:.1f}s)")

pl = plan_partition(A, cut, S, CHUNK)
print(describe(pl))
dp = device_params(pl, TS)
for k, v in dp.items():
    assert int(cparams[k]) == int(v), f"compile-time {k}={cparams[k]} != plan {v} (matrix mismatch?)"
pred = predict_cycles(pl)
print(f"  model: {pred['total']:,} cycles (local {pred['local']:,}, chain {pred['chain']:,}, "
      f"bcast {pred['bcast']:,}, stream {pred['stream']:,})")
t2 = time.perf_counter()
print(f"  plan: {t2-t1:.1f}s")

rhs = None
if args.rhs:
    _r = np.load(args.rhs)
    rhs = dict(labels=[str(v) for v in _r["labels"]], y_grg=_r["y_grg"], mut_node_new=_r["mut_node_new"])
    assert rhs["y_grg"].shape[1] == pl.K, f"rhs file has K={rhs['y_grg'].shape[1]}, matrix K={pl.K}"
    rhs["mut"] = rhs["mut_node_new"][rhs["mut_node_new"] >= 0]
    xs = []
    for r in range(len(rhs["labels"])):
        xr = np.zeros(pl.K, dtype=np.float32); xr[_r["sample_new_ids"]] = _r["w"][r]
        xs.append(xr)
    rhs["flats"] = [_flat_from_scatter(xr, pl.x_pe, pl.x_idx, pl.MAX_XY, n_pes, np.float32) for xr in xs]
    x = xs[0]
    print(f"  rhs: {args.rhs}: {len(xs)} real right-hand sides {rhs['labels']} (b = S^T w on "
          f"{len(_r['sample_new_ids']):,} sample nodes, {int(np.count_nonzero(x)):,} nonzeros in b); "
          f"reference = pygrgl per-node values; {len(rhs['mut']):,} mutation nodes")
    del _r, xs
else:
    x_seed = args.x_seed if args.x_seed is not None else mcfg.get("seed", 0) + 1
    x = np.random.default_rng(x_seed).random(pl.K).astype(np.float32)
    print(f"  rhs: random U(0,1) on all {pl.K:,} nodes, seed {x_seed}")
bufs = build_buffers(pl, x)
if rhs is not None:
    assert np.array_equal(bufs["x_local"][0], rhs["flats"][0]), "x_local packing mismatch"


def grg_check(y_flat_, r):
    """max rel err of the device y vs pygrgl, at all nodes and at the mutation nodes"""
    yd = gather_y(pl, y_flat_).astype(np.float64)
    ref = rhs["y_grg"][r]
    e = np.abs(yd - ref) / np.maximum(1.0, np.abs(ref))
    return float(e.max()), float(e[rhs["mut"]].max()), int((e > args.rtol).sum())

t3 = time.perf_counter()
print(f"  buffers: {t3-t2:.1f}s")

y_ref = None
if not args.no_verify:
    y_ref = reference_solve(A, cut, x)
    t4 = time.perf_counter()
    print(f"  reference solve: {t4-t3:.1f}s")
del A

# ---------------------------------------------------------------- device
runner = SdkRuntime(args.name, cmaddr=args.cmaddr, suppress_simfab_trace=True)
runner.load()
runner.run()

try:
  # Experiment 2a: time every H2D array separately. The A tables (nz_*, red_*,
  # len_*, q_*) are loaded once per matrix; x_local is the per-solve right-hand side.
  t_h2d0 = time.perf_counter()
  h2d_times = {}
  for name, (flat, L) in bufs.items():
      t_a = time.perf_counter()
      runner.memcpy_h2d(runner.get_id(name), flat, 0, 0, S, S, L, streaming=False,
                        order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT,
                        nonblock=False)
      h2d_times[name] = (time.perf_counter() - t_a, flat.nbytes)
  t_h2d1 = time.perf_counter()
  a_names = [n for n in bufs if n != "x_local"]
  a_bytes = sum(h2d_times[n][1] for n in a_names); a_time = sum(h2d_times[n][0] for n in a_names)
  x_time, x_bytes = h2d_times["x_local"]
  print(f"  H2D total: {t_h2d1-t_h2d0:.2f}s")
  print(f"    A tables : {a_bytes/1e6:9.1f} MB in {a_time:8.3f}s  ({a_bytes/1e9/max(a_time,1e-9):.2f} GB/s, once per matrix)")
  print(f"    x (rhs)  : {x_bytes/1e6:9.1f} MB in {x_time:8.3f}s  ({x_bytes/1e9/max(x_time,1e-9):.2f} GB/s, per solve)")
  for n in bufs:
      tt, bb = h2d_times[n]
      print(f"      {n:8s} {bb/1e6:9.1f} MB {tt:8.3f}s {bb/1e9/max(tt,1e-9):6.2f} GB/s")

  _bar = np.zeros(n_pes, dtype=np.uint32)
  def barrier():
      if not args.barrier:
          return 0.0
      t = time.perf_counter()
      runner.memcpy_d2h(_bar, runner.get_id("time_buf"), 0, 0, S, S, 1, streaming=False,
                        order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
      return time.perf_counter() - t

  first_bar_s = barrier()
  if args.barrier:
      print(f"  barrier after H2D (1-word D2H from all PEs): {first_bar_s*1e3:.3f} ms")
  t_k0 = time.perf_counter()
  runner.launch("trsv_solve", nonblock=False)
  t_k1 = time.perf_counter()
  print(f"  kernel (wall, incl. launch): {t_k1-t_k0:.3f}s")

  y_flat = np.zeros(pl.MAX_XY * n_pes, dtype=np.float32)
  t_y0 = time.perf_counter()
  runner.memcpy_d2h(y_flat, runner.get_id("y_local"), 0, 0, S, S, pl.MAX_XY, streaming=False,
                    order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
  t_y1 = time.perf_counter()
  y_first = y_flat.copy()            # repeats overwrite y_flat (and may use other right-hand sides)
  first_s = (t_h2d1 - t_h2d0) + first_bar_s + (t_k1 - t_k0) + (t_y1 - t_y0)
  print(f"  y D2H (first solve): {t_y1-t_y0:.3f}s; first solve end to end (A + x + solve + y): {first_s:.3f}s")
  nw = 3 * (2 + TS)
  tb = np.zeros(nw * n_pes, dtype=np.uint32)
  runner.memcpy_d2h(tb, runner.get_id("time_buf"), 0, 0, S, S, nw, streaming=False,
                    order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)

  # ---- Experiment 2: per-solve host I/O vs kernel time -------------------------
  solve_rows, rep_bar, rep_tsc, rep_grg = [], [], [], []
  if args.solves > 0:
    xflat, xL = bufs["x_local"]
    se = np.zeros(6 * n_pes, dtype=np.uint32)   # first 6 words of time_buf: start and end stamps
    for r in range(args.solves):
      if rhs is not None:
        xflat = rhs["flats"][r % len(rhs["flats"])]
      t_a = time.perf_counter()
      runner.memcpy_h2d(runner.get_id("x_local"), xflat, 0, 0, S, S, xL, streaming=False,
                        order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
      rep_bar.append(barrier())
      t_b = time.perf_counter()
      runner.launch("trsv_solve", nonblock=False)
      t_c = time.perf_counter()
      runner.memcpy_d2h(y_flat, runner.get_id("y_local"), 0, 0, S, S, pl.MAX_XY, streaming=False,
                        order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
      t_d = time.perf_counter()
      solve_rows.append((t_b - t_a, t_c - t_b, t_d - t_c))
      if args.barrier:
        runner.memcpy_d2h(se, runner.get_id("time_buf"), 0, 0, S, S, 6, streaming=False,
                          order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
        w = se.reshape(6, n_pes).astype(np.int64) & 0xFFFF
        d = (w[3] + (w[4] << 16) + (w[5] << 32)) - (w[0] + (w[1] << 16) + (w[2] << 32))
        rep_tsc.append(int(d.max()))
      if rhs is not None:            # untimed: host-side check of this solve
        ri = r % len(rhs["flats"])
        en, em, nb = grg_check(y_flat, ri)
        rep_grg.append((ri, en, em, nb))
        print(f"  repeat {r}: rhs {rhs['labels'][ri]}: x {solve_rows[-1][0]*1e3:.3f} ms (incl. barrier "
              f"{rep_bar[-1]*1e3:.3f}), launch {solve_rows[-1][1]*1e3:.3f} ms, y {solve_rows[-1][2]*1e3:.3f} ms, "
              f"TSC max {rep_tsc[-1] if rep_tsc else -1:,}; vs pygrgl max rel err nodes {en:.3e} "
              f"mutations {em:.3e}, entries > {args.rtol}: {nb}")
finally:
  runner.stop()

# ---------------------------------------------------------------- timing
tb = tb.reshape(nw, n_pes).astype(np.uint64) & np.uint64(0xFFFF)
stamps = tb[0::3] + tb[1::3] * np.uint64(1 << 16) + tb[2::3] * np.uint64(1 << 32)   # (2+TS, n_pes) 48-bit
t_start, t_end = stamps[0], stamps[1]
total = (t_end - t_start).astype(np.int64)
print(f"\n  TSC cycles total: max={total.max():,} mean={total.mean():,.0f} min={total.min():,}")
L = pl.L
lv = stamps[2:2 + min(L, TS)]
bottleneck = int(total.argmax())
# per-level deltas for every PE: level end - previous level end (previous = solve start for level 0)
prev_all = np.vstack([t_start[None, :], lv[:-1]]) if len(lv) else t_start[None, :]
D = (lv - prev_all).astype(np.int64)                      # (levels, n_pes)
print("  per level: 'max' = max over PEs of (level end - previous level end) -- maxima come from")
print("  different PEs, so they do not add up; 'crit' = the same delta on the bottleneck PE (these")
print("  sum to its total, the solve time); 'at' = the PE (px,py) holding the max")
print(f"    {'level':>5} {'max':>9} {'at':>11} {'crit':>9} {'crit cum':>10}   plan")
cum = 0
for m in range(min(L, TS)):
    d = D[m]
    a = int(d.argmax())
    cum += int(d[bottleneck])
    print(f"    {m:5d} {d.max():>9,} {f'({a // S},{a % S})':>11} {int(d[bottleneck]):>9,} {cum:>10,}   "
          f"nodes/residue max {int(pl.n_mp_max[m])}, chunks {int(pl.Q_mp[m].max())}, "
          f"nnz/PE max {int(pl.nnz_pe_lvl_max[m])}")
print(f"  bottleneck PE (px={bottleneck // S}, py={bottleneck % S}): {total[bottleneck]:,} cycles "
      f"(sum of per-level maxima {int(D.max(axis=1).sum()):,})")

# ---------------------------------------------------------------- Experiment 2 report
if solve_rows:
  sr = np.array(solve_rows)
  kern_s = total.max() / 850e6          # on-chip solve, assumed 850 MHz
  xb = bufs["x_local"][0].nbytes; yb = y_flat.nbytes
  print(f"\n  repeated solves (n={len(sr)}): per-solve wall time, min over reps")
  print(f"    x H2D  {xb/1e6:8.1f} MB  {sr[:,0].min()*1e3:9.3f} ms  ({xb/1e9/sr[:,0].min():.2f} GB/s)")
  print(f"    launch+solve        {sr[:,1].min()*1e3:9.3f} ms  (on-chip TSC max {kern_s*1e3:.3f} ms)")
  print(f"    y D2H  {yb/1e6:8.1f} MB  {sr[:,2].min()*1e3:9.3f} ms  ({yb/1e9/sr[:,2].min():.2f} GB/s)")
  io_s = sr[:,0].min() + sr[:,2].min()
  print(f"    host I/O per solve / on-chip solve = {io_s/kern_s:.1f}x ; launch overhead "
        f"{(sr[:,1].min()-kern_s)*1e3:.3f} ms")
  print(f"    A-table load / on-chip solve = {a_time/kern_s:.0f}x (amortized over all solves of this matrix)")
  print(f"RESULT_IO,S={S},K={pl.K},nnz={int(pl.nnz_pe.sum())},A_MB={a_bytes/1e6:.1f},A_h2d_s={a_time:.3f},"
        f"x_MB={x_bytes/1e6:.1f},x_h2d_ms={sr[:,0].min()*1e3:.3f},launch_ms={sr[:,1].min()*1e3:.3f},"
        f"y_d2h_ms={sr[:,2].min()*1e3:.3f},tsc_ms={kern_s*1e3:.3f},xy_over_solve={io_s/kern_s:.2f},"
        f"A_over_solve={a_time/kern_s:.1f}")
  tot = sr.sum(axis=1)                  # per rep: x on (incl. barrier) + launch/solve + y off
  if args.barrier:
    print(f"    barrier (x landed on all PEs) per rep ms={[round(v * 1e3, 2) for v in rep_bar]}")
    print(f"    on-chip solve per rep (TSC max over PEs) ms={[round(v / 850e3, 3) for v in rep_tsc]}")
  print(f"    end to end per solve (x + solve + y): min {tot.min()*1e3:.3f} ms, median {np.median(tot)*1e3:.3f} ms, "
        f"all ms={[round(v * 1e3, 1) for v in tot]}")
  print(f"    first solve end to end (A + x + solve + y): {first_s:.3f} s")
  print(f"RESULT_TOTAL,S={S},K={pl.K},channels={CHANNELS},first_s={first_s:.4f},"
        f"per_solve_min_ms={tot.min()*1e3:.3f},per_solve_median_ms={np.median(tot)*1e3:.3f},tsc_ms={kern_s*1e3:.3f},"
        f"barrier={int(args.barrier)},first_barrier_ms={first_bar_s*1e3:.3f},"
        f"rep_barrier_min_ms={(min(rep_bar)*1e3 if rep_bar else 0):.3f},"
        f"rep_tsc_min_ms={(min(rep_tsc)/850e3 if rep_tsc else float('nan')):.3f},"
        f"rep_tsc_max_ms={(max(rep_tsc)/850e3 if rep_tsc else float('nan')):.3f}")

# ---------------------------------------------------------------- verify
status = "SKIPPED"
if y_ref is not None:
    y = gather_y(pl, y_first).astype(np.float64)
    err = np.abs(y - y_ref) / np.maximum(1.0, np.abs(y_ref))
    bad = int((err > args.rtol).sum())
    status = "PASS" if bad == 0 else "FAIL"
    print(f"\n  verify: max rel err {err.max():.3e}, entries > {args.rtol}: {bad} / {pl.K}  -> {status}")
    if bad:
        idx = np.argsort(err)[-5:]
        for i in idx[::-1]:
            print(f"    node {i} (level {pl.node_lvl[i]}): device {y[i]:.6g} ref {y_ref[i]:.6g}")

if rhs is not None:
    en, em, nb = grg_check(y_first, 0)
    rep_grg.insert(0, (0, en, em, nb))
    print(f"  verify vs pygrgl (first solve, rhs {rhs['labels'][0]}): max rel err nodes {en:.3e}, "
          f"mutations {em:.3e}, entries > {args.rtol}: {nb} / {pl.K}")
    for ri, lab in enumerate(rhs["labels"]):
        rows = [v for v in rep_grg if v[0] == ri]
        if not rows:
            continue
        st = "PASS" if all(v[3] == 0 for v in rows) else "FAIL"
        status = "FAIL" if st == "FAIL" else status
        print(f"RESULT_GRG,S={S},K={pl.K},rhs={lab},solves={len(rows)},nodes_max_rel={max(v[1] for v in rows):.3e},"
              f"muts_max_rel={max(v[2] for v in rows):.3e},mut_nodes={len(rhs['mut'])},status={st}")

print(f"RESULT,S={S},K={pl.K},nnz={bufs['nz_slot'][0].size and int(pl.nnz_pe.sum())},L={L},"
      f"chunk={CHUNK},max_nnz={pl.MAX_NNZ},max_slots={pl.MAX_SLOTS},cycles_max={int(total.max())},"
      f"cycles_mean={total.mean():.0f},model={pred['total']},status={status}")
print(f"\n  wall: matrix {t1-t0:.1f}s plan {t2-t1:.1f}s buffers {t3-t2:.1f}s H2D {t_h2d1-t_h2d0:.1f}s "
      f"kernel {t_k1-t_k0:.3f}s total {time.perf_counter()-t0:.1f}s")
