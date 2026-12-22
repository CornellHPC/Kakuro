#!/usr/bin/env cs_python
"""
run_hop.py — on-appliance driver for the per-hop latency microbenchmark.

For every (mode, k, n) it writes cfg/local/buf, launches run_bench, reads back
PE0's TSC stamps and result vector, verifies the echo, and records the round
trip T = t_done - t_issue on PE0's clock. Then fits T(k) = a + b*k per mode
(per-hop = b/2) and prints the per-hop breakdown:

    mode 4 chain, one op per PE       = the exact SpMV / trsv chain hop (headline number)
    mode 1 router                     link + router transit
    mode 2 relay  - mode 1            down the ramp + CE forward (microthread) + up the ramp
    mode 4 chain  - mode 2            the fadds itself, in-stream
    mode 3 store&forward - mode 2     land in a local array + task activation + re-issue
                                      (+ ~n cycles cut-through loss for n > 1)
    mode 0 chain2 - mode 4            a second concurrent fabric op on the PE

Modes 2-4 issue one fabric op per PE at a time (like SpMV); 2 and 4 deadlock for
n > ~12 (queue depths), so they run only the n <= SEQ_NMAX part of --ns.

Also prints the streaming cost per extra wavelet from the n sweep.
"""
import argparse
import json
import sys
import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder

from fit_hop import SEQ_NMAX, print_fits   # staged next to this script

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--cmaddr", default=None)
ap.add_argument("--ks", default="1,2,4,8,16,31")
ap.add_argument("--ns", default="1,4,16,64,256")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--modes", default="4,1,2,3,0",
                help="4 chain one-op (SpMV-exact), 1 router, 2 relay, 3 store-and-forward, 0 chain two-op")
args = ap.parse_args()
sys.stdout.reconfigure(line_buffering=True)   # keep partial output if the runtime aborts

with open(f"{args.name}/out.json", encoding="utf-8") as f:
    P = json.load(f)["params"]
W = int(P["W"])
NMAX = int(P["NMAX"])
ks = [int(v) for v in args.ks.split(",") if 0 < int(v) <= W - 1]
ns = [int(v) for v in args.ns.split(",") if 0 < int(v) <= NMAX]
modes = [int(v) for v in args.modes.split(",")]

MODE_NAME = {0: "chain, two concurrent ops per PE (fabin -> fadds -> fabout, E and W at once)",
             1: "router (pass-through routes, CE idle)",
             2: "relay, one op at a time (fabin -> fmovs -> fabout, no arithmetic)",
             3: "store-and-forward, one op at a time (fabin -> array, task, array -> fabout)",
             4: "chain, one op at a time = SpMV chain step (fabin -> fadds -> fabout)"}


def mode_ns(mode):
    return [n for n in ns if n <= SEQ_NMAX] if mode in (2, 4) else ns

runner = SdkRuntime(args.name, cmaddr=args.cmaddr, suppress_simfab_trace=True)
runner.load()
runner.run()
cfg_id, loc_id, buf_id, out_id, tb_id, dbg_id = (runner.get_id(s) for s in
                                                ("cfg", "local", "buf", "out", "time_buf", "dbg"))

rng = np.random.default_rng(0)
local = rng.random((W, NMAX)).astype(np.float32)          # local[px, :]
buf0 = rng.random(NMAX).astype(np.float32)                 # PE0's initial vector


def h2d(sym, arr2d, L, dtype):
    flat = np.ascontiguousarray(arr2d.T).reshape(-1).astype(dtype)   # flat[j*W + px]
    dt = MemcpyDataType.MEMCPY_32BIT
    runner.memcpy_h2d(sym, flat, 0, 0, W, 1, L, streaming=False,
                      order=MemcpyOrder.COL_MAJOR, data_type=dt, nonblock=False)


def d2h(sym, L, dtype):
    flat = np.zeros(L * W, dtype=dtype)
    runner.memcpy_d2h(flat, sym, 0, 0, W, 1, L, streaming=False,
                      order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
    return flat.reshape(L, W).T                                         # [px, j]


h2d(loc_id, local, NMAX, np.float32)


def u48(words):
    # 3 x u16 words (zero-extended to u32 on device) -> 48-bit timestamp; use
    # Python ints: numpy refuses uint64 << int under "safe" casting
    w = [int(v) & 0xFFFF for v in words]
    return w[0] + (w[1] << 16) + (w[2] << 32)


def run(mode, k, n):
    cfg = np.zeros((W, 4), dtype=np.int32)
    cfg[:, 0] = mode
    cfg[:, 1] = k
    cfg[:, 2] = n
    h2d(cfg_id, cfg, 4, np.int32)
    b = np.zeros((W, NMAX), dtype=np.float32)
    b[0] = buf0
    h2d(buf_id, b, NMAX, np.float32)
    # clear the echo buffer so a run that never writes it cannot pass on stale data
    h2d(out_id, np.zeros((W, NMAX), dtype=np.float32), NMAX, np.float32)
    runner.launch("run_bench", nonblock=False)
    tb = d2h(tb_id, 15, np.uint32)
    out = d2h(out_id, NMAX, np.float32)
    t0 = u48(tb[0, 0:3])      # run_bench entry
    t2 = u48(tb[0, 6:9])      # all ops done
    t3 = u48(tb[0, 9:12])     # right before the push is issued
    t4 = u48(tb[0, 12:15])    # echo fully landed
    # expected echo
    if mode in (0, 4):
        exp = buf0[:n] + 2 * local[1:k, :n].sum(axis=0) + local[k, :n]
    elif mode == 1:
        exp = buf0[:n] + local[W - 1, :n]
    else:
        exp = buf0[:n]                      # relay / store-and-forward: unchanged payload
    ok = np.allclose(out[0, :n], exp, rtol=1e-5, atol=1e-5)
    if not ok and (mode, n) not in _reported:
        _reported.add((mode, n))
        got = out[0, :n].astype(np.float64)
        m = min(n, 4)
        print(f"  MISMATCH mode {mode} k={k} n={n}: got {np.round(got[:m], 5)} expected {np.round(exp[:m], 5)}")
        print(f"    buf0 {np.round(buf0[:m], 5)}  local[1..k] {np.round(local[1:k + 1, :m].sum(axis=0), 5)}"
              f"  got-buf0 {np.round(got[:m] - buf0[:m], 5)}")
        print_dbg(k if mode != 1 else W - 1)
    return int(t4 - t3), int(t2 - t0), ok


_reported = set()

KIND = {0: "-", 1: "fmovs fo<-mem", 2: "fmovs mem<-fi", 3: "fmovs fo<-fi", 4: "fadds fo<-mem+fi", 5: "fadds#2"}


def print_dbg(last):
    """Per-PE program and op counters from the device debug record (PE0 .. last+1)."""
    dbg = d2h(dbg_id, 33, np.uint32)
    for q in sorted({*range(min(W, last + 2)), W - 1}):
        r = [int(v) for v in dbg[q]]
        prog = []
        for ph in range(r[0]):
            ops = [KIND.get(r[6 + ph], r[6 + ph])] + ([KIND.get(r[10 + ph], r[10 + ph])] if r[2 + ph] > 1 else [])
            prog.append(" + ".join(ops))
        print(f"    PE{q:<2} phases={r[0]} ended_at={r[1]} program=[{' | '.join(prog)}] "
              f"issued/site={r[22:27]} done/site={r[27:32]} invalid={r[32]}")


def sweep(mode):
    """T per (k, n) for a k-sweep mode (0, 2, 3): dict[(k, n)] = (min, median)."""
    res = {}
    print(f"\nmode {mode}: round trip PE0 -> PEk -> PE0, every PE: {MODE_NAME[mode]}")
    print(f"{'k':>4} {'n':>5} {'T min':>8} {'T med':>8} {'total':>7} {'ok':>3}")
    for n in mode_ns(mode):
        for k in ks:
            Ts, totals, oks = [], [], []
            for _ in range(args.reps):
                T, total, ok = run(mode, k, n)
                Ts.append(T); totals.append(total); oks.append(ok)
            res[(k, n)] = (min(Ts), int(np.median(Ts)))
            print(f"{k:>4} {n:>5} {min(Ts):>8} {int(np.median(Ts)):>8} {min(totals):>7} {'y' if all(oks) else 'N':>3}"
                  f"   all T={Ts}")
    return res


sweeps = {}
router = {}
try:
  print(f"settings: W={W} PEs in one row, NMAX={NMAX}, target={'hardware ' + args.cmaddr if args.cmaddr else 'simulator'}")
  print(f"  turnaround PEs k={ks} (chain PE0->PEk->PE0: 2k link hops, 2k-1 PE-processed hops); "
        f"router mode: PE0->PE{W - 1}->PE0, {2 * (W - 2)} pass-through routers")
  print(f"  wavelets per op n={ns} (modes 2 and 4: n <= {SEQ_NMAX}); reps={args.reps} (min reported); modes={modes}")
  print("  T = PE0 TSC when the echo has fully landed - PE0 TSC right before the push op is issued "
        "(one clock; PE0 arms its receive first); 'total' = whole run_bench on PE0, for reference")
  print("  per-hop = half the slope of T(k) over k >= 4; router hop = (T_router - T_chain2(k=1)) / "
        f"{2 * (W - 1) - 2} extra router-only hops")
  for mode in modes:
      if mode == 1:
          print(f"\nmode 1: round trip PE0 -> PE(W-1) -> PE0, {MODE_NAME[1]}")
          for n in ns:
              Ts, oks = [], []
              for _ in range(args.reps):
                  T, _, ok = run(1, W - 1, n)
                  Ts.append(T); oks.append(ok)
              router[n] = min(Ts)
              print(f"  n={n:>4}: T min {min(Ts):>8}  med {int(np.median(Ts)):>8}  {'ok' if all(oks) else 'MISMATCH'}"
                    f"   all T={Ts}")
      else:
          sweeps[mode] = sweep(mode)
finally:
  runner.stop()

print_fits(sweeps, router, ks, ns, W)
print("RESULT," + ",".join(f"m{m}k{k}n{n}={sweeps[m][(k, n)][0]}" for m in sweeps for n in mode_ns(m) for k in ks)
      + ("," + ",".join(f"rn{n}={router[n]}" for n in ns) if router else ""))
