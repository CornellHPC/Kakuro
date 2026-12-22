#!/usr/bin/env cs_python
"""
run_dld_test.py — on-appliance (or local simulator) driver for the DLD sparse triangular solve.

Rebuilds the exact system and plan compile_dld.py was sized for (artifact_path.json: matrix + plan
config), copies the per-PE tables, launches dld_solve, reads back x (y_local) and the per-round TSC
stamps, and verifies against the float64 reference of L x = b:
  err_i = |x_i - ref_i| / max(1, scale_i),  scale = (I - |N|)^{-1} |b~|
(for a binary GRG with b >= 0 this is trsv/ v1's relative error). Same options and RESULT line
layout as ../run_trsv_test.py (--solves, --barrier, --rhs), plus --emulate (host emulator of the
device's float32 order; small grids: reports how many entries differ bit for bit).

Invoked by launch_dld.py / run_dld.sh (needs artifact_path.json next to it).
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
DBG_ITER = os.environ.get("DLD_DEBUG_ITER") == "1"        # progress prints in the dld_iter sequences
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE)); sys.path.insert(0, _HERE)
from dld_matrix import reference_solve_N, scale_solve_N               # noqa: E402
from dld_plan import (build_buffers, gather_y, describe, device_params, pack_x, emulate, table_bits,   # noqa: E402
                      bytes_per_pe, aux_cols, aux_expand, aux_contract, emulate_aux)
from compile_dld import make_plan                                     # noqa: E402
from dld_io import DevIO                                              # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--cmaddr", default=None)
ap.add_argument("--x-seed", type=int, default=None)
ap.add_argument("--rtol", type=float, default=1e-3)
ap.add_argument("--no-verify", action="store_true")
ap.add_argument("--solves", type=int, default=0, help="repeat (x H2D, launch, y D2H) N times: per-solve I/O")
ap.add_argument("--barrier", action="store_true",
                help="1-word D2H from every PE before each launch (the H2D has landed everywhere): for timing the "
                     "kernel alone; it costs 0.5-0.7 ms per solve and forces blocking calls")
ap.add_argument("--io", default="nb", choices=["nb", "block", "legacy"],
                help="per-solve calls of --solves: nb = x H2D, launch and y D2H queued nonblocking and waited on once "
                     "(default); block = the same three calls, each blocking; legacy = the earlier driver "
                     "(whole device rectangle, blocking, host reshapes inside the timed span)")
ap.add_argument("--modes", default=None,
                help="several per-solve sequences in one run, interleaved rep by rep: 'nb:1,nb:8,block,bar,legacy' "
                     "(nb:K = K solves queued per wait; bar = blocking with the barrier, times the kernel). "
                     "'probe' = after the sequences, diagnostics of one solve's time on the link (PROBE lines). "
                     "Overrides --io / --batch")
ap.add_argument("--batch", type=int, default=1,
                help="--io nb: queue this many solves (different right-hand sides) before waiting. Independent "
                     "solves overlap the y of one with the x of the next on the link: per solve max(in, out)")
ap.add_argument("--rhs", default=None, help="real right-hand sides (grg_rhs.py, binary GRG only), checked vs pygrgl")
ap.add_argument("--emulate", action="store_true", help="also run the host emulator and compare bit for bit")
ap.add_argument("--prof-rects", default=None, help="PE rectangles for the event log of a --prof build: 'x,y,w,h;...' "
                "(default: whole grid for S <= 32, else a centre row span and the edge rows)")
group = ap.add_mutually_exclusive_group()
group.add_argument("--down-queries", help="mutation-to-haplotype query archive from down_query.py")
group.add_argument("--up-queries", help="haplotype-to-mutation query archive from down_query.py")
ap.add_argument("--query-atol", type=float, default=0.0)
ap.add_argument("--query-apply", action="store_true", help="compute each input once without a reference and return it")
ap.add_argument("--query-output", help="save genotype product rows as NPY")
ap.add_argument("--query-transfer", choices=["blocking", "queued", "paired"], default="blocking",
                help="issue one biological query with blocking or queued SDK calls, or compare both")
ap.add_argument("--query-rtol", type=float, default=0.0)
ap.add_argument("--query-pack", choices=["bincount", "grouped", "compact", "paired", "paired-compact"], default="bincount",
                help="DOWN input packing. paired compares bincount/grouped; paired-compact compares grouped/compact. Native packers need io_native.so")
ap.add_argument("--prof-cp", action="store_true", help="--prof build (square, --align for one clock): read the event "
                "log of EVERY PE and print the measured critical path of the first solve split into communication "
                "and compute (prof_cp.py); no PROFPE lines unless --prof-rects is given")
ap.add_argument("--save-times", action="store_true", help="save every PE's stamps of the first solve (start, end, "
                "round ends) and its cycles of every timed solve to dld_times.npz (launch_dld.py --save-times "
                "downloads it): the per-PE map a model is compared with, on a build without the event log")
ap.add_argument("--prof-solves", type=int, default=0, help="--prof build: also save the whole grid's event logs of the "
                "first N timed solves (prof_events_s1.npz ...; the kernel restarts its log at every solve): the same "
                "build's solves event by event")
ap.add_argument("--launch-gap-ms", type=float, default=0.0, help="bar sequences and the first solve: sleep this long "
                "between the launch and the next command (the read of y). Without it the read's command reaches the "
                "PEs while the solve runs, at a time the host sets, and costs every PE about 2 cycles there (CS-3"
                ": the solves it lands in differ from the others on half of the PEs in round 0). A study "
                "option: a gap of 1 ms holds the command back until the solve is over")
ap.add_argument("--prof-save", action="store_true", help="with --prof-cp: also save the raw logs to prof_events.npz "
                "(prof_cp.py <file> re-runs the analysis; launch_dld.py --prof-save downloads it)")
args = ap.parse_args()
query = args.down_queries or args.up_queries
if args.query_transfer != "blocking" and (not query or (args.query_apply and args.query_transfer == "paired")):
    ap.error("--query-transfer requires a genotype query and a single transfer mode for --query-apply")
if args.query_apply and (not query or not args.query_output or args.solves or args.query_pack in ("paired", "paired-compact")):
    ap.error("--query-apply requires query inputs, --query-output, one packer and no repeated solves")
if args.query_output and (not query or os.path.abspath(query) == os.path.abspath(args.query_output)):
    ap.error("--query-output requires a query archive and a distinct output file")
sys.stdout.reconfigure(line_buffering=True)
try:
    with open("/proc/meminfo") as _f:
        print("worker " + _f.readline().strip())
except Exception:
    pass

with open("artifact_path.json", encoding="utf-8") as f:
    cfg = json.load(f)
with open(f"{args.name}/out.json", encoding="utf-8") as f:
    cparams = json.load(f)["params"]
mcfg = dict(cfg["matrix"])
pcfg = dict(cfg["plan"])
for k in ("file", "cutoffs", "outputs", "fused_scale"):
    if mcfg.get(k) and str(mcfg[k]).endswith((".npy", ".npz")) and not os.path.exists(mcfg[k]):
        mcfg[k] = os.path.basename(mcfg[k])          # staged into the cwd on the appliance
S = int(cparams["S"])
TS = int(cparams["MAX_TS"])
GOSTART = int(cparams.get("GOSTART", 0))        # > 0: the solve starts on a wavelet from PE (0, S - 1) (kernel go_arm)
NWG = 3 * (2 + TS + (2 if GOSTART else 0))      # words of time_buf: start, end, round ends (+ armed, wavelet's arrival)
T0_ALL = []                                      # --save-times: the start stamp per PE of every timed solve
GO_ALL = []                                      # GOSTART: (armed, arrival) per PE of the first and of every timed solve
GO_T0 = []                                       # ... and slot 0 (the start, after the aligned wait) of every timed solve


def go_stamps(flat):
    """GOSTART: a PE's clock when it was armed and when the start wavelet arrived (its clock restarts at its launch)."""
    w = flat.reshape(NWG, n_dev)[3 * (2 + TS):].astype(np.int64) & 0xFFFF
    return (w[0] + (w[1] << 16) + (w[2] << 32)).astype(np.int32), (w[3] + (w[4] << 16) + (w[5] << 32)).astype(np.int32)
n_pes = S * S                                    # PEs of the plan (class columns x PE rows)
AUX = int(cparams.get("GA", 0))                  # > 0: auxiliary-column kernel on a W x S grid (layout_aux.csl)
RP16 = int(cparams.get("RP16", 0))               # 1: red_pos is a 16-bit table on the device
W = int(cparams.get("W", S))
n_dev = W * S                                    # PEs of the device grid
TR = bool(cfg.get("aux_rows"))                   # the auxiliary layout turned by 90 degrees: physical PE (ly, lx)
DEV_W, DEV_H = (S, W) if TR else (W, S)          # the device rectangle (PE columns, PE rows)


def _to_phys(flat, L):
    """Device array in logical order [word][lx][ly] -> the order memcpy wants (COL_MAJOR: [word][x][y])."""
    return np.ascontiguousarray(np.asarray(flat).reshape(L, W, S).transpose(0, 2, 1)).reshape(-1) if TR else flat


def _from_phys(flat, L):
    return np.ascontiguousarray(np.asarray(flat).reshape(L, S, W).transpose(0, 2, 1)).reshape(-1) if TR else flat
ACOLS = aux_cols(W, AUX) if AUX else None
assert not AUX or len(ACOLS) == S
_m = re.search(r"--channels[= ](\d+)", cfg.get("cslc_args", ""))
CHANNELS = int(cfg.get("channels") or (_m.group(1) if _m else 1))
print("=" * 64)
print(" DLD sparse triangular solve — WSE-3")
print("=" * 64)
if AUX:
    print(f"  auxiliary-column kernel: {W} x {S} PEs, {W - S} auxiliary columns ({AUX} class columns per segment)")
print(f"  settings: S={S} G={pcfg['G']} CHUNK={pcfg['chunk']} classes={pcfg['classes']} rounds={pcfg['rounds']} "
      f"memcpy channels={CHANNELS} solves={args.solves} barrier={int(args.barrier)} cslc: {cfg.get('cslc_args', '?')}")
t0 = time.perf_counter()
sysd, pl, _ts = make_plan(mcfg, pcfg)
t1 = time.perf_counter()
print(describe(pl))
dp = device_params(pl, TS)
for k, v in dp.items():
    if AUX and k == "G":
        continue                                                     # the auxiliary kernel has GA instead
    cv = cparams.get(k, 0 if k == "XTAB" else None)                  # older builds have no XTAB (= 0, strided b~ homes)
    assert cv is not None and int(cv) == int(v), f"compile-time {k}={cv} != plan {v} (system/plan mismatch?)"
K, d = pl.K, sysd["d"]
# the sequences of this driver name their array order and column ranges themselves (letters and /m), so the base
# object is the plain one: COL_MAJOR, one read. An application takes DevIO's defaults: DevIO(pl, ..., channels=n)
YPK = int(getattr(pl, "io16", 0)) & 12                # packed outputs (y24 / y21): ROW_MAJOR arrays in every sequence
if query:
    io = DevIO(pl, W, ACOLS, TR, channels=CHANNELS, prepare_output_orders=False)
    print(io.describe())
else:
    io = DevIO(pl, W, ACOLS, TR, order=("row" if YPK else "col"), y_parts=1)
    print(io.describe())
    _app = DevIO(pl, W, ACOLS, TR, channels=CHANNELS)
    print(f"  DevIO defaults for this build: {_app.memcpy_order}, y read in {len(_app.y_parts)} column range(s) "
          f"(sequence suffix: {'r' if _app.order == 'row' else ''}:K/{len(_app.y_parts)})")
    del _app
import dld_io                                                         # noqa: E402
# DLD_NO_NATIVE=1: numpy pack / unpack even if io_native.so is there (to rule the native loops out of a failure)
_native = os.environ.get("DLD_NO_NATIVE") != "1" and dld_io.load_native()
print(f"  host pack / unpack: {'io_native.so' if _native else 'numpy (no io_native.so staged, or DLD_NO_NATIVE=1)'}")
if os.environ.get("DLD_SIMD") in ("0", "1"):
    dld_io.simd(int(os.environ["DLD_SIMD"]))
# threads for the host pack / unpack (packed outputs: timed on the packed decode itself)
# Timed on the larger host vector. A DOWN solve packs more values (mutation rows) than it unpacks
# (samples): with the 6,404 outputs of a 1000 Genomes build every count timed the same 0.011 ms, the choice was noise
# (4 / 8 / 16 threads over 11 jobs) and the pack ran 0.15 / 0.09 / 0.06 ms per MB. Then the pack itself is timed (its
# own index tables; the DOWN query packers use the same pool). x_useful <= y_useful (every UP solve): as before.
IO_TIMED_ON = "unpack"
if io.x_useful > io.y_useful and not io.yp:
    _cal_v, _cal_x = np.random.default_rng(0).random(io.x_useful, dtype=np.float32), io.new_x()
    NT_CAL = dld_io.calibrate(io.x_useful, io.x_words, fn=lambda: io.pack_x(_cal_v, _cal_x), what="pack")
    IO_TIMED_ON = "pack"
    del _cal_v, _cal_x
else:
    NT_CAL = dld_io.calibrate(io.y_useful, io.y_words * (2 if io.y16 else 1), yp=(io.yp if _native else 0))
if os.environ.get("DLD_IO_THREADS"):
    NT_CAL = dld_io.set_threads(int(os.environ["DLD_IO_THREADS"]))
    IO_TIMED_ON = "DLD_IO_THREADS"
    print(f"  host pack / unpack: DLD_IO_THREADS -> {NT_CAL} thread(s)")
print(f"IO_THREADS,threads={NT_CAL},timed_on={IO_TIMED_ON},x_useful={io.x_useful},y_useful={io.y_useful},"
      f"native={int(bool(_native))}", flush=True)
if os.environ.get("DLD_F16C") in ("0", "1"):
    dld_io.f16c(int(os.environ["DLD_F16C"]))
print(f"  half -> float on the host: {'F16C' if dld_io.f16c() else 'table'}")
if io.yp:
    print(f"  packed outputs on the host: {'AVX2, 4 values per step' if dld_io.simd() else 'scalar'}")
assert int(cparams.get("IO16", 0)) == int(getattr(pl, "io16", 0)), "compile-time IO16 != plan io16"


def f16q(a):
    """float32 values as the device holds them after a half-precision transfer (round to nearest even)."""
    return np.asarray(a, dtype=np.float32).astype(np.float16).astype(np.float32)


def fpq(a, bits):
    """float32 values as the host gets them back from a packed transfer (y24 / y21): the top `bits` bits of each,
    the dropped ones at their midpoint; zero stays zero."""
    drop = 32 - bits
    u = np.asarray(a, dtype=np.float32).view(np.uint32) & np.uint32((0xFFFFFFFF >> drop) << drop)
    return np.where(u != 0, u | np.uint32(1 << (drop - 1)), 0).astype(np.uint32).view(np.float32)


def f16_scale(vals):
    """Power of two that keeps the outputs of a binary GRG solve inside float16 (|x_i| <= sum |b|; f16 max 65504).
    Scaling b by a power of two scales every f32 operation of the solve exactly; the host divides the outputs by it."""
    if not io.y16 or sysd["valued"]:
        return 1.0
    bound = float(np.abs(np.asarray(vals, dtype=np.float64)).sum())
    return 1.0 if bound < 32768.0 else float(2.0 ** -int(np.ceil(np.log2(bound / 32768.0))))

rhs = None
if query:
    if (bool(args.down_queries) != bool(sysd.get("down")) or sysd.get("fused") or getattr(pl, "mirror", False)
            or int(cparams.get("STREAM", 0)) or getattr(pl, "io16", 0) or "alias" in sysd
            or not sysd["kind"].startswith("grg") or not np.all(d == 1) or mcfg.get("val_seed") is not None
            or args.rhs or args.emulate or (not args.query_apply and args.solves < 1)):
        raise ValueError("standalone queries require a matching unfused binary GRG and full-precision copy I/O; "
                         "use --solves to benchmark or --query-apply for new inputs")
    # The XTAB loop reads only x_seg entries; the query packer fills every
    # such input home before the first solve. Strided or batched programs
    # retain their traditional whole-symbol initialization.
    b = None if pl.xtab and int(cparams.get("NB", 1)) == 1 else np.zeros(K, dtype=np.float32)
elif args.rhs:
    assert not sysd["valued"], "--rhs (pygrgl reference) applies to the binary GRG solve only"
    _r = np.load(args.rhs)
    rhs = dict(labels=[str(v) for v in _r["labels"]], y_grg=_r["y_grg"], mut_node_new=_r["mut_node_new"])
    K_full = int(sysd.get("K_full", K))
    alias = sysd.get("alias")
    assert rhs["y_grg"].shape[1] == K_full
    rhs["mut"] = rhs["mut_node_new"][rhs["mut_node_new"] >= 0]
    xs = []
    for r in range(len(rhs["labels"])):
        xr = np.zeros(K, dtype=np.float32)
        xr[_r["sample_new_ids"] if alias is None else alias[_r["sample_new_ids"]]] = _r["w"][r]
        xs.append(f16q(xr) if io.x16 else xr)
    rhs["ref_q"] = None
    if io.x16:
        # half-precision b: the pygrgl values belong to the unrounded weights. Device correctness is checked against
        # the float64 solve of the ROUNDED b; the distance to pygrgl is reported as the accuracy cost of f16 inputs.
        rhs["ref_q"] = [reference_solve_N(sysd["N"], sysd["height"], xr.astype(np.float64)) for xr in xs]
    rhs["flats"] = [pack_x(pl, xr) for xr in xs]
    rhs["vals"] = [np.ascontiguousarray(xr[io.x_rows]) for xr in xs]      # b~ on the b rows (d = 1: binary GRG)
    b = xs[0].astype(np.float64)
    print(f"  rhs: {args.rhs}: {rhs['labels']} (b = S^T w on {len(_r['sample_new_ids']):,} sample rows); "
          f"reference = pygrgl per-node values; {len(rhs['mut']):,} mutation rows")
    del _r, xs
else:
    x_seed = args.x_seed if args.x_seed is not None else mcfg.get("seed", 0) + 1
    rng = np.random.default_rng(x_seed)
    b = rng.random(K)
    if sysd["valued"] and "alias" not in sysd:
        b = b * np.where(rng.random(K) < 0.5, -1.0, 1.0)
    if "alias" in sysd:                                  # contracted system: b only on rows without inputs
        b[np.diff(sysd["N"].indptr) > 0] = 0.0
    if pl.src_rows is not None:                          # --b-sources, or the b rows of a DOWN system: b only there
        _keep = np.zeros(K, dtype=bool)
        _keep[pl.src_rows] = True
        b[~_keep] = 0.0
    _where = (f"the {len(pl.src_rows):,} b rows" if pl.src_rows is not None
              else ("source rows" if "alias" in sysd else f"all {K:,} rows"))
    print(f"  rhs: random {'±' if sysd['valued'] else ''}U(0,1) on {_where}, "
          f"seed {x_seed}; b~ = b / diag(L) on the host")
bt = (b / d).astype(np.float32) if b is not None else None
if io.x16:
    bt = f16q(bt)                                        # b~ as the device will hold it (x_half -> x_local)
bufs = build_buffers(pl, bt, consume=True)        # the per-nonzero plan tables go as their buffers are built
if getattr(pl, "map2", False):                    # MAP2: the device loads both accumulators of a pair before it stores
    from dld_plan import check_map2
    _ok2, _txt2 = check_map2(pl, bufs)
    print(f"MAP2 table: {_txt2}")
    assert _ok2, "MAP2: the paired nonzero table breaks the kernel's rule (two different slots per pair, even segments)"
pl.nz_slot_tab = pl.nz_pos_tab = pl.nz_val_tab = None    # per-nonzero plan arrays: only build_buffers reads them
t2 = time.perf_counter()
from dld_plan import _rss_gb                              # noqa: E402
print(f"  plan {t1-t0:.1f}s, buffers {t2-t1:.1f}s, host peak RSS {_rss_gb():.1f} GB; H2D arrays: " +
      ", ".join(f"{n} {a.nbytes/1e6:.1f} MB" for n, (a, _L) in bufs.items()))


def grg_check(y_flat_, r):
    return grg_check_vals(gather_y(pl, y_flat_), r)


def grg_check_vals(yv, r):
    """yv: x at the output rows pl.y_sel (that order)."""
    yr = np.full(K, np.nan)
    yr[pl.y_sel] = np.asarray(yv).astype(np.float64)
    yd = yr if alias is None else yr[alias]              # x at every original node that has its row's value
    ref = rhs["y_grg"][r]
    have = ~np.isnan(yd)
    e = np.abs(yd[have] - ref[have]) / np.maximum(1.0, np.abs(ref[have]))
    em = np.abs(yd[rhs["mut"]] - ref[rhs["mut"]]) / np.maximum(1.0, np.abs(ref[rhs["mut"]]))
    assert not np.isnan(em).any(), "a mutation row has no output"
    nbad = int((e > args.rtol).sum())
    if rhs.get("ref_q") is not None:
        # half-precision b: pass / fail against the float64 solve of the rounded b (rows of the reduced system)
        rq = rhs["ref_q"][r][pl.y_sel]
        eq = np.abs(np.asarray(yv, dtype=np.float64) - rq) / np.maximum(1.0, np.abs(rq))
        nbad = int((eq > args.rtol).sum())
        Q16["vs_pygrgl"] = max(Q16.get("vs_pygrgl", 0.0), float(e.max()))
        Q16["over_rtol_vs_pygrgl"] = max(Q16.get("over_rtol_vs_pygrgl", 0), int((e > args.rtol).sum()))
        Q16["vs_rounded_b"] = max(Q16.get("vs_rounded_b", 0.0), float(eq.max()))
    return float(e.max()), float(em.max()), nbad


Q16 = {}                                                 # half-precision b: errors against the two references


ref = scale = None
if not args.no_verify and not query:
    ref = reference_solve_N(sysd["N"], sysd["height"], bt.astype(np.float64))
    scale = scale_solve_N(sysd["N"], sysd["height"], bt.astype(np.float64))
    print(f"  reference solve (float64, from the f32 b~): {time.perf_counter()-t2:.1f}s; |x| max "
          f"{np.abs(ref).max():.4g}, scale max {scale.max():.4g}")
emu = None
if args.emulate:
    te = time.perf_counter()
    emu = emulate_aux(pl, bufs, W, AUX) if AUX else emulate(pl, bufs)
    print(f"  host emulator: {time.perf_counter()-te:.1f}s")
N_matrix = sysd.pop("N")
del N_matrix

_rt_kw = {}
if not args.cmaddr and os.environ.get("DLD_SIM_THREADS"):
    # simulator threads (default 5). Two of five runs of one small case died inside the simulator
    # ("Caught signal 11" / "Stopping due to fatal error" in sim.log, no message) while repeats of the same build
    # passed; with one thread the simulator has no races of its own.
    _rt_kw["simfab_numthreads"] = int(os.environ["DLD_SIM_THREADS"])
if not args.cmaddr and os.environ.get("DLD_SIM_MSG"):
    _rt_kw["msg_level"] = os.environ["DLD_SIM_MSG"]          # e.g. DEBUG: the runtime's and simulator's messages
# DLD_SIM_TRACE=1: let the simulator write its traces (large and slow: for a failing small case only)
runner = SdkRuntime(args.name, cmaddr=args.cmaddr,
                    suppress_simfab_trace=(bool(args.cmaddr) or os.environ.get("DLD_SIM_TRACE") != "1"), **_rt_kw)
runner.load()
runner.run()


def h2d(name, flat, L):
    """A plan table (L words per plan PE) to the device grid."""
    if AUX:
        flat = aux_expand(name, flat, L, S, ACOLS, W)
    # RP16 builds hold red_pos as a u16 table: a 16-bit copy (the values, below CHUNK, sit in the low half of the words)
    dt = MemcpyDataType.MEMCPY_16BIT if table_bits(name, cparams) == 16 else MemcpyDataType.MEMCPY_32BIT
    runner.memcpy_h2d(runner.get_id(name), _to_phys(flat, L), 0, 0, DEV_W, DEV_H, L, streaming=False,
                      order=MemcpyOrder.COL_MAJOR, data_type=dt, nonblock=False)


def d2h_dev(out, name, L):
    """L words from every PE of the device grid (out: L * n_dev, logical order [word][lx][ly])."""
    runner.memcpy_d2h(out, runner.get_id(name), 0, 0, DEV_W, DEV_H, L, streaming=False,
                      order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
    if TR:
        out[:] = _from_phys(out, L)


_dev_tmp = {}


def d2h(out, name, L):
    """L words from every plan PE (out: L * n_pes); the auxiliary kernel reads the whole grid and keeps the class columns."""
    if not AUX:
        return d2h_dev(out, name, L)
    tmp = _dev_tmp.setdefault((name, L), np.zeros(L * n_dev, dtype=out.dtype))
    d2h_dev(tmp, name, L)
    out[:] = aux_contract(tmp, L, S, ACOLS, W)


_bar = np.zeros(n_dev, dtype=np.uint32)
TSC_ALL = []                              # --save-times: per-PE cycles of every timed solve
PROF_SV = []                              # --prof-solves: the files written
TSR_ALL = []                              # ... and its stamps: [1 + rounds, PE] = end, round ends, from the PE's start


def barrier(force=False):
    if not (args.barrier or force):
        return 0.0
    t = time.perf_counter()
    d2h_dev(_bar, "time_buf", 1)
    return time.perf_counter() - t


try:
    t_h0 = time.perf_counter()
    h2d_times = {}
    for name, (flat, L) in bufs.items():
        ta = time.perf_counter()
        h2d(name, flat, L)
        h2d_times[name] = (time.perf_counter() - ta, flat.nbytes)
    t_h1 = time.perf_counter()
    a_names = [n for n in bufs if n != "x_local"]
    a_bytes = sum(h2d_times[n][1] for n in a_names); a_time = sum(h2d_times[n][0] for n in a_names)
    print(f"  H2D total: {t_h1-t_h0:.2f}s")
    print(f"    A tables : {a_bytes/1e6:9.1f} MB in {a_time:8.3f}s ({a_bytes/1e9/max(a_time,1e-9):.2f} GB/s, once per matrix)")
    if query:
        print("QUERY_INITIAL_INPUT", json.dumps(dict(placeholder_bytes=h2d_times.get("x_local", (0, 0))[1],
              full_symbol_bytes=int(pl.MAX_X)*n_dev*4, per_query_bytes=int(io.x_words)*4)), flush=True)
    if "x_local" in h2d_times:
        x_time, x_bytes = h2d_times["x_local"]
        print(f"    x (rhs)  : {x_bytes/1e6:9.1f} MB in {x_time:8.3f}s ({x_bytes/1e9/max(x_time,1e-9):.2f} GB/s, per solve)")
    for n in bufs:
        tt, bb = h2d_times[n]
        print(f"      {n:8s} {bb/1e6:9.1f} MB {tt:8.3f}s {bb/1e9/max(tt,1e-9):6.2f} GB/s")
    if io.x16:                                       # the kernel expands x_half into x_local at every start
        runner.memcpy_h2d(runner.get_id("x_half"), io.pack_x(np.ascontiguousarray(bt[io.x_rows]), io.new_x()), *io.xr,
                          io.xL, streaming=False, order=MemcpyOrder.COL_MAJOR,
                          data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
    if cfg.get("init") or (AUX and cfg.get("aux_init")):
        runner.launch("dld_init", nonblock=False)    # roles and piece counts, once per matrix (not part of a solve)
    # the first solve always gets the barrier: its TSC stamps feed the RESULT line and the per-round table, and
    # without it they include the landing of the tables (42 M cycles instead of 49 k). The repeated
    # solves below are timed without it unless a sequence asks for it.
    first_bar = barrier(force=True)
    print(f"  barrier after H2D (1-word D2H from all PEs): {first_bar*1e3:.3f} ms")
    if query:
        from down_query import run_queries
        run_queries(query, pl, io, args.solves, runner, args.query_atol, args.query_rtol,
                    barrier, t0, down=bool(args.down_queries), packing=args.query_pack,
                    output=args.query_output, apply_only=args.query_apply, transfer=args.query_transfer)
        sys.exit(0)                                  # finally below stops the runner
    tk0 = time.perf_counter()
    runner.launch("dld_solve", nonblock=False)
    if args.launch_gap_ms > 0:
        time.sleep(args.launch_gap_ms * 1e-3)
    tk1 = time.perf_counter()
    print(f"  kernel (wall, incl. launch): {tk1-tk0:.3f}s")
    y_flat = np.zeros(pl.MAX_Y * n_pes, dtype=np.float32)
    ty0 = time.perf_counter()
    d2h(y_flat, "y_local", pl.MAX_Y)
    ty1 = time.perf_counter()
    y_first = y_flat.copy()
    # the first solve's output as a hash (every word of the y region in device order, and the outputs alone): two
    # jobs of one build print the same line if the hardware is reproducible bit for bit (the repeats inside a job are
    # compared with the first solve below)
    import hashlib
    print(f"OUT_SHA1,first_raw={hashlib.sha1(y_first.tobytes()).hexdigest()},words={y_first.size},"
          f"first_outputs={hashlib.sha1(np.ascontiguousarray(gather_y(pl, y_first)).tobytes()).hexdigest()}")
    first_s = (t_h1 - t_h0) + first_bar + (tk1 - tk0) + (ty1 - ty0)
    print(f"  y D2H (first solve): {ty1-ty0:.3f}s; first solve end to end (A + x + solve + y): {first_s:.3f}s")
    nw = 3 * (2 + TS)
    tb = np.zeros(NWG * n_dev, dtype=np.uint32)
    d2h_dev(tb, "time_buf", NWG)
    if GOSTART:
        GO_ALL.append(go_stamps(tb))
    tb = tb[: nw * n_dev].copy()                    # [word][PE]: the first nw words

    # event log (PROF > 0): read right after the first solve; printed after the verify section
    PROF = int(cparams.get("PROF", 0))
    prof_lines = []
    if PROF > 0 and args.prof_cp:
        # the whole grid's logs, analysed here: the measured critical path of this first solve
        assert not AUX and not TR, "--prof-cp: the square kernel"
        import prof_cp
        PROFW = int(cparams.get("PROFW", 2))
        pbf, n_ev_, done_ = prof_cp.read_device_log(runner, 0, 0, DEV_W, DEV_H, PROF, PROFW, MemcpyOrder.COL_MAJOR,
                                                    MemcpyDataType.MEMCPY_32BIT)
        print(f"  event logs read: {n_ev_.max()} entries on the fullest PE (PROF {PROF}, {PROFW} word(s) per entry), "
              f"{int((~done_).sum())} PE(s) without the end marker" + (" (a full log drops its last events: build "
              "with a larger --prof)" if (n_ev_ >= PROF).any() else ""))
        tbr = np.ascontiguousarray(tb.reshape(nw, n_dev)[[0, 1, 3, 4]])
        lr_ = bufs["len_row"][0].reshape(-1, n_pes)
        lc_ = bufs["len_col"][0].reshape(-1, n_pes)
        if args.prof_save:
            prof_cp.save_log("prof_events.npz", pbf, tbr, S, pl.G, PROF, lr_, lc_, PROFW=PROFW, kind="solve",
                             n_ev=n_ev_, complete=done_)
            print(f"  event logs saved: prof_events.npz ({pbf.nbytes / 1e6:.0f} MB before compression, "
                  f"{pbf.shape[0] // 2} events per PE)")
        t_cp = time.time()
        prof_cp.analyze(prof_cp.strip_markers(pbf), tbr, S, pl.G, PROF, lr_, lc_)
        print(f"  critical path analysis: {time.time() - t_cp:.1f} s")
        del pbf
    if PROF > 0 and not (args.prof_cp and not args.prof_rects):
        assert not TR, "the event log reads rectangles in device coordinates: not adapted to --aux-rows builds"
        assert int(cparams.get("PROFW", 2)) == 2, "the per-PE print reads two-word logs: use --prof-cp for a compact one"
        if args.prof_rects:
            rects = [tuple(int(v) for v in s.split(",")) for s in args.prof_rects.split(";")]
        elif S <= 32:
            rects = [(0, 0, W, S)]
        else:
            c = S // 2
            G_ = pl.G
            rects = [(max(0, c - 2 * G_), c, min(S, 4 * G_ + 1), 1), (0, S - 1, min(S, 2 * G_), 1),
                     (0, 0, min(S, 2 * G_), 1), (max(0, S - 2 * G_), S - 1, min(2 * G_, S), 1)]
        for (x0, y0, w, h) in rects:
            pb = np.zeros(2 * PROF * w * h, dtype=np.uint32)
            runner.memcpy_d2h(pb, runner.get_id("prof_buf"), x0, y0, w, h, 2 * PROF, streaming=False,
                              order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
            pb = pb.reshape(2 * PROF, w * h)
            ts0 = np.zeros(2 * w * h, dtype=np.uint32)
            runner.memcpy_d2h(ts0, runner.get_id("time_buf"), x0, y0, w, h, 2, streaming=False,
                              order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
            ts0 = ts0.reshape(2, w * h)
            for idx in range(w * h):
                px_, py_ = x0 + idx // h, y0 + idx % h
                t00 = (int(ts0[0, idx]) & 0xFFFF) | ((int(ts0[1, idx]) & 0xFFFF) << 16)
                ids = pb[0::2, idx]; tt = pb[1::2, idx]
                n = int(np.count_nonzero(ids + tt))
                if n >= PROF:                    # events past PROF are dropped (task ends: +~30 %)
                    print(f"  WARNING: PE ({px_}, {py_}) event log full ({PROF}): later events dropped; build with "
                          f"--prof >= 13 * MAX_CH + 2")
                ent = " ".join(f"{int(ids[k]) >> 12}:{int(ids[k]) & 0xFFF}:{(int(tt[k]) - t00) & 0xFFFFFFFF}" for k in range(n))
                prof_lines.append(f"PROFPE,{px_},{py_},{n},{ent}")

    rep_grg = []
    ROWO = {}                                        # tag -> True: ROW_MAJOR host arrays for this sequence
    DEVO = {}                                        # tag -> True: pl with the outputs in device order
    THR = {}                                         # tag -> threads of the host pack / unpack (default: calibrated)
    SPIN = {}                                        # tag -> True: wait by polling is_task_done
    YPARTS = {}                                      # tag -> column ranges of the y read
    FULL = {}                                        # tag -> True: the regions over the full width ('f', A/B)

    def iokey(t_):
        return (ROWO[t_], YPARTS[t_], FULL.get(t_, False))
    MODES = []                                       # (tag, kind, batch): the per-solve sequences of this run
    NBAT = int(cparams.get("NB", 1))                 # right-hand sides per dld_batch launch (--batch)
    BTK = {}                                         # tag -> batches queued per repetition (bt sequences)
    PROBE = False
    OPMAP, XOP = {}, {}                              # op sequences: (didx, sidx) and the next x array per DevIO
    ITST = {}                                        # it sequences: per DevIO state (sigma)
    if args.solves > 0:
        for tok in (args.modes or (("bar" if args.barrier and args.io != "legacy" else args.io)
                                   + f":{max(1, args.batch)}")).split(","):
            if tok == "probe":                       # diagnostics after the sequences (link_probe below)
                PROBE = True
                continue
            kind, _, kb = tok.partition(":")
            kb, _, yp_ = kb.partition("/")           # nb:1/4: the y read as 4 column ranges (/a: DevIO's rule)
            kb, _, nt_ = kb.partition("@")           # nb:8@4, pl:8@4: the host pack / unpack on 4 threads
            # letters after the name, in any order: 'r' (nbr:8, plr:8, blockr, barr) the same sequence with ROW_MAJOR
            # host arrays; 'd' (pld:8, plrd:8) the outputs in device order instead of ascending row order; 's'
            # (nbs:1, nbrs:1) the host polls is_task_done instead of sleeping in task_wait; 'f' (nbf:1, nbrf:1, plrf:8)
            # the regions over the whole width instead of cut to the PE columns with homes (DevIO crop=False)
            # bt:K (btr:K): K batches queued, each one H2D + dld_batch + one D2H for NB right-hand sides (--batch)
            # op (opr): one caller applying the fused operator again and again, its vector kept in the x array's
            # layout: H2D of the vector as it is, launch, D2H, ONE permute pass y array -> next x array
            # it:m (itr:m) / ita:m: m applications in ONE launch, each on the result of the one before (kernel
            # dld_iter, --same-homes); it reads the last result back, ita all m
            base_ = next((b_ for b_ in ("legacy", "block", "bar", "bt", "nb", "pl", "op", "ita", "it")
                          if kind.startswith(b_)), kind)
            flags_ = kind[len(base_):]
            assert set(flags_) <= set("rdsf") and len(set(flags_)) == len(flags_), f"--modes: unknown sequence '{kind}'"
            kind, rowo, devo, spin = base_, ("r" in flags_) or bool(YPK), "d" in flags_, "s" in flags_
            full_ = "f" in flags_
            assert not (full_ and kind == "legacy"), "'f': the legacy sequence is always the whole rectangle"
            assert not (YPK and kind == "legacy"), "legacy sequence: not with packed outputs"
            assert not devo or kind == "pl", "'d' (device order): pl sequences only"
            assert not spin or kind == "nb", "'s' (polling wait): nb sequences only"
            assert kind in ("nb", "pl", "block", "bar", "legacy", "bt", "op", "it", "ita"), \
                f"--modes: unknown sequence '{kind}'"
            assert kind not in ("it", "ita") or sysd.get("fused"), "it / ita: the fused system with --same-homes"
            assert kind != "op" or sysd.get("fused"), "op: the fused system (outputs on the inputs' index set)"
            assert not (rowo and kind == "legacy"), "legacy: COL_MAJOR only"
            kb = int(kb) if kb else 1
            assert kb == 1 or kind in ("nb", "pl", "bt", "it", "ita"), "only nb, pl, bt and it sequences take a count"
            assert kind not in ("it", "ita") or (NBAT > 1 and kb <= NBAT), \
                f"it:{kb}: the kernel was built with --batch {NBAT} (dld_iter is exported with --batch 2 or more)"
            tag_ = ((kind + ("r" if rowo else "") + ("d" if devo else "") + ("s" if spin else "") + ("f" if full_ else ""))
                    + (str(kb) if kind in ("nb", "pl", "bt", "it", "ita") else ""))
            FULL[tag_] = full_
            if kind == "bt":
                assert NBAT > 1, "bt sequences need a kernel built with --batch"
                assert not yp_, "bt: one y read"
                BTK[tag_] = kb
                kb *= NBAT                             # solves per repetition
            if nt_:
                assert kind != "legacy"
                tag_ += f"t{int(nt_)}"
                THR[tag_] = int(nt_)
            yp_n = 1
            if yp_:
                assert kind != "legacy"
                yp_n = (DevIO.auto_y_parts(4 * io.y_head_words, CHANNELS) if yp_ == "a" else int(yp_))
                tag_ += f"p{yp_n}"
            MODES.append((tag_, kind, kb))
            ROWO[tag_] = rowo
            DEVO[tag_] = devo
            SPIN[tag_] = spin
            YPARTS[tag_] = yp_n
    RES = {tag: dict(kind=kind, K=kb, rows=[], bad=0, bar=[], tsc=[], h16=[0, 0]) for tag, kind, kb in MODES}
    if MODES:
        # ---- per-solve I/O. Sequences, interleaved rep by rep so that drift hits all of them alike:
        #   nb:K    x H2D, launch, y D2H queued nonblocking for K solves, one wait (dld_io.DevIO regions)
        #   pl:K    the same calls, with the host work inside the window: solve k + 1 is packed while the link
        #           carries solve k, and solve k is unpacked (row order) as soon as its D2H is done, while the
        #           later ones are still on the link. One wall time per solve; pack and unpack are inside it.
        #   block   the same three calls, each blocking
        #   bar     blocking, with the 1-word barrier before the launch: the only one that times the kernel (TSC)
        #   legacy  the earlier driver: whole device rectangle, blocking, host reshapes in the timed span
        # timed per solve: pack (b~ on the b rows -> x array), the calls, unpack (y array -> outputs in row order, and
        # in device order). Not timed: the checks and the TSC read.
        x_id, y_id = runner.get_id(io.x_sym), runner.get_id(io.y_sym)
        assert not (io.x16 and any(k == "legacy" for _t, k, _b in MODES)), "legacy sequence: not with --io16 x"
        mkw = dict(streaming=False, order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT)
        mkw_row = dict(streaming=False, order=MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT)
        # one DevIO per (host array order, column ranges of the y read) in use; the device arrays are the same size
        IOS = {(bool(YPK), 1, False): io}
        for tag_ in ROWO:
            key_ = iokey(tag_)
            if key_ not in IOS:
                IOS[key_] = DevIO(pl, W, ACOLS, TR, order=("row" if key_[0] else "col"), y_parts=key_[1],
                                  crop=not key_[2])
                print(f"  DevIO for {tag_}: {IOS[key_].memcpy_order}, y read in {len(IOS[key_].y_parts)} column range(s)"
                      f", regions x {IOS[key_].xr} y {IOS[key_].yr}")
        y_ref0 = gather_y(pl, y_first)
        if rhs is not None:
            src, fact = rhs["vals"], None
        else:
            # scaled copies of b~: a power of two scales every float32 operation exactly, so the device result must
            # be the first solve's times the factor, bit for bit; the zero vector shows state left by the solve before
            fact = [1.0, 2.0, 0.0, 0.5, 4.0]
            b0 = np.ascontiguousarray(bt[io.x_rows])
            src = [(b0 * np.float32(f)).astype(np.float32) for f in fact]
        # half-precision outputs: each right-hand side is scaled by a power of two so the outputs fit float16
        ysc = [f16_scale(v) for v in src]
        if any(c != 1.0 for c in ysc):
            src = [(v * np.float32(c)).astype(np.float32) for v, c in zip(src, ysc)]
            print(f"  half-precision outputs: right-hand sides scaled by {ysc} (outputs divided by it on the host)")
        yinv = [np.float32(1.0 / c) for c in ysc]
        KMAX = max(kb for _t, _k, kb in MODES)
        # the per-solve arrays of each DevIO in use: their sizes differ when the regions do ('f': the full width;
        # one shared set sized for the cut regions overflowed on the CS-3)
        XDEV = {key_: [io_k.new_x() for _ in range(KMAX)] for key_, io_k in IOS.items()}
        YDEV = {key_: [io_k.new_y() for _ in range(KMAX)] for key_, io_k in IOS.items()}
        xdev, ydev = XDEV[(bool(YPK), 1, False)], YDEV[(bool(YPK), 1, False)]
        yout = [np.zeros(len(pl.y_sel), dtype=np.float32) for _ in range(KMAX)]
        _btmax = max(BTK.values(), default=0)
        xbat = {key_: [io_k.new_xb() for _ in range(_btmax)] for key_, io_k in IOS.items()} if _btmax else {}
        ybat = {key_: [io_k.new_yb() for _ in range(_btmax)] for key_, io_k in IOS.items()} if _btmax else {}
        xfull = np.zeros(K, dtype=np.float32)
        se = np.zeros(6 * n_dev, dtype=np.uint32)
        _se_all = np.zeros(NWG * n_dev, dtype=np.uint32)
        print(f"  per-solve I/O: sequences {[t for t, _k, _b in MODES]}, {args.solves} reps each (interleaved), "
              f"{len(src)} right-hand side(s)")
        # the first solve's cycles (max over PEs) against a PE row's read: whether queued solves can have rows in
        # two solves at once (information; DLD_PL_SERIAL=1 makes pl:K send solve k + 1 when the y of solve k is in)
        _st = tb.reshape(nw, n_dev).astype(np.uint64) & np.uint64(0xFFFF)
        _t0 = _st[0] + _st[1] * np.uint64(1 << 16) + _st[2] * np.uint64(1 << 32)
        _t1 = _st[3] + _st[4] * np.uint64(1 << 16) + _st[5] * np.uint64(1 << 32)
        KERN0 = int((_t1 - _t0).astype(np.int64).max())
        print(f"  queued solves: a PE row's y read takes about {io.row_read_cycles():,} cycles, the kernel {KERN0:,}: "
              + ("every PE row stays in one solve at a time" if io.can_queue(KERN0) else
                 "a row can start the next solve while others are still in the current one"))

        def read_tsc(res):
            d2h_dev(se, "time_buf", 6)
            w = se.reshape(6, n_dev).astype(np.int64) & 0xFFFF
            dd = (w[3] + (w[4] << 16) + (w[5] << 32)) - (w[0] + (w[1] << 16) + (w[2] << 32))
            res["tsc"].append(int(dd.max()))
            if PROF > 0 and len(PROF_SV) < args.prof_solves:
                # this solve's event log, every PE (the kernel's log index restarts in solve_begin)
                pb_ = np.zeros(2 * PROF * n_dev, dtype=np.uint32)
                runner.memcpy_d2h(pb_, runner.get_id("prof_buf"), 0, 0, DEV_W, DEV_H, 2 * PROF, streaming=False,
                                  order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
                pb_ = pb_.reshape(2 * PROF, n_dev)
                nmx_ = int(((pb_[0::2] | pb_[1::2]) != 0).sum(axis=0).max())
                PROF_SV.append(f"prof_events_s{len(PROF_SV) + 1}.npz")
                np.savez(PROF_SV[-1], pb=pb_[:2 * nmx_], ts=np.ascontiguousarray(se.reshape(6, n_dev)[[0, 1, 3, 4]]),
                         S=S, G=pl.G, PROF=PROF, len_row=bufs["len_row"][0].reshape(-1, n_pes),
                         len_col=bufs["len_col"][0].reshape(-1, n_pes), total=int(dd.max()))
                print(f"  event log of timed solve {len(PROF_SV)} saved: {PROF_SV[-1]} ({nmx_} events per PE, total {int(dd.max()):,})")
                del pb_
            if args.save_times:
                TSC_ALL.append(dd.astype(np.int32))
                d2h_dev(_se_all, "time_buf", NWG)           # every stamp of this solve (start, end, round ends)
                if GOSTART:
                    GO_ALL.append(go_stamps(_se_all))
                    st0_ = _se_all.reshape(NWG, n_dev)[:3].astype(np.int64) & 0xFFFF
                    GO_T0.append(st0_[0] + (st0_[1] << 16) + (st0_[2] << 32))
                w_ = _se_all.reshape(NWG, n_dev)[:nw].astype(np.int64) & 0xFFFF
                st_ = w_[0::3] + (w_[1::3] << 16) + (w_[2::3] << 32)
                TSR_ALL.append((st_[1:] - st_[0][None, :]).astype(np.int32))
                T0_ALL.append(st_[0].copy())                # the PE's own clock at its start (it restarts at the launch)

        # DLD_STALL_DUMP=<s> (simulator): a transfer not done after <s> seconds counts as a stall; the simulator's
        # state is dumped and the kernel's counters of every PE that has not finished are printed. (The runtime's
        # own timeout ends the process without a state: "could be a kernel stall".)
        STALL_S = 0.0 if args.cmaddr else float(os.environ.get("DLD_STALL_DUMP", "0"))

        def wait_handles(hs_):
            if not STALL_S:
                for h_ in hs_:
                    runner.task_wait(h_)
                return
            for h_ in hs_:
                t_ = time.perf_counter()
                while not runner.is_task_done(h_):
                    if time.perf_counter() - t_ > STALL_S:
                        print(f"STALL: a transfer is not done after {STALL_S:.0f} s; dumping the simulator state",
                              flush=True)
                        try:
                            runner.dump_core("corefile.cs1")
                            from cerebras.sdk.debug.debug_util import debug_util
                            dm = debug_util(args.name)
                            names = [("finished", np.uint8), ("c_row", np.uint16), ("n_row", np.uint16),
                                     ("c_col", np.uint16), ("col_applied", np.uint16), ("n_col", np.uint16),
                                     ("n_pack", np.uint16), ("s1_busy", np.uint8), ("s2_busy", np.uint8),
                                     ("col_busy", np.uint8), ("bc_busy", np.uint8), ("bc_pending", np.uint8),
                                     ("bc_done_n", np.uint16), ("s2_next", np.uint16), ("ts_r", np.uint16)]
                            nstuck = 0
                            for py_ in range(DEV_H):
                                for px_ in range(DEV_W):
                                    v = {}
                                    for nm_, dt_ in names:
                                        try:
                                            v[nm_] = int(np.asarray(dm.get_symbol(4 + px_, 1 + py_, nm_, dt_)).ravel()[0])
                                        except Exception as e_:
                                            v[nm_] = f"? ({type(e_).__name__})"
                                    if v["finished"] != 1:
                                        nstuck += 1
                                        print(f"STALLPE,px={px_},py={py_}," + ",".join(f"{k_}={v_}" for k_, v_ in v.items()),
                                              flush=True)
                            print(f"STALL: {nstuck} of {DEV_H * DEV_W} PEs have not finished", flush=True)
                        except Exception as e_:
                            print(f"STALL: state dump failed: {type(e_).__name__}: {e_}", flush=True)
                        os._exit(3)
                    time.sleep(0.02)

        def link_probe():
            """'--modes ...,probe': where the time of ONE solve goes. One solve at a time costs the
            link's two transfers plus the kernel, and each transfer has a cost that does not depend on its bytes
            (docs/io_optimization.md §4). This prints what that cost depends on: the host's idle states and its
            wake-up latency after an idle gap, the moment each of the three calls is done, and the same solve
            issued back to back, after a host gap (sleeping, or busy as an application would be), and with every
            core kept awake. Diagnostics only: PROBE lines, no RESULT."""
            import ctypes
            import struct
            lib = dld_io._LIB
            tagp = next((t for t, k, _b in MODES if k == "nb"), MODES[0][0])
            io_p = IOS[iokey(tagp)]
            xdev, ydev = XDEV[iokey(tagp)], YDEV[iokey(tagp)]
            mkw_p = mkw_row if ROWO[tagp] else mkw
            io_p.pack_x(src[0], xdev[0])

            def rd(fn_):
                try:
                    with open(fn_) as f_:
                        return f_.read().strip()
                except OSError as e_:
                    return f"? ({e_.strerror})"
            try:
                ncpu = len(os.sched_getaffinity(0))
            except AttributeError:
                ncpu = os.cpu_count() or 1
            quota = rd("/sys/fs/cgroup/cpu.max")
            if quota.startswith("?"):
                quota = rd("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") + " " + rd("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
            qcpu = float(ncpu)
            try:
                q_, per_ = quota.split()[:2]
                if q_ not in ("max", "-1"):
                    qcpu = float(q_) / float(per_)
            except (ValueError, IndexError):
                pass
            states = []
            base = "/sys/devices/system/cpu/cpu0/cpuidle"
            try:
                for d_ in sorted(os.listdir(base)):
                    states.append(f"{rd(f'{base}/{d_}/name')}:{rd(f'{base}/{d_}/latency')}us"
                                  + ("(off)" if rd(f"{base}/{d_}/disable") not in ("0",) else ""))
            except OSError as e_:
                states = [f"not readable ({e_.strerror})"]
            dma_fd = -1
            try:
                dma_fd = os.open("/dev/cpu_dma_latency", os.O_WRONLY)
                dma = "writable"
            except OSError as e_:
                dma = f"not writable ({e_.strerror})"
            print(f"PROBE,host,cpus={ncpu},cpu_quota={quota.replace(' ', '/')},quota_cpus={qcpu:g},"
                  f"cpuidle_driver={rd('/sys/devices/system/cpu/cpuidle/current_driver')},"
                  f"governor={rd('/sys/devices/system/cpu/cpuidle/current_governor_ro')},"
                  f"states={'|'.join(states)},cpu_dma_latency={dma},uid={os.getuid()}", flush=True)
            have = lib is not None and hasattr(lib, "io_wake_probe")
            if have:
                lib.io_wake_probe.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
                lib.io_wake_probe.restype = ctypes.c_int
                lib.io_spin_start.argtypes, lib.io_spin_start.restype = [ctypes.c_int], ctypes.c_int
                lib.io_spin_stop.restype = None

            def wake(label):
                if not have:
                    return
                for gap in (0, 200, 1000, 10000):
                    out = np.zeros(60)
                    lib.io_wake_probe(60, gap, out.ctypes.data)
                    print(f"PROBE,wake,{label},gap_us={gap},min_us={out.min():.1f},median_us={np.median(out):.1f},"
                          f"p90_us={np.percentile(out, 90):.1f}", flush=True)

            st = dict(launch_handle=True, c_h2d=[], c_launch=[])

            def one(gap=0.0, burn=0.0, timeline=False):
                if gap:
                    time.sleep(gap)
                if burn:
                    t_ = time.perf_counter()
                    while time.perf_counter() - t_ < burn:
                        pass
                t0 = time.perf_counter()
                h1 = runner.memcpy_h2d(x_id, xdev[0], *io_p.xr, io_p.xL, nonblock=True, **mkw_p)
                st["c_h2d"].append(time.perf_counter() - t0)
                hl = runner.launch("dld_solve", nonblock=True)
                st["c_launch"].append(time.perf_counter() - t0)
                hy = io_p.d2h_y(runner, ydev[0], y_id, mkw_p, True)
                ti = time.perf_counter() - t0
                th = tl_ = float("nan")
                if timeline:
                    while True:
                        if th != th and runner.is_task_done(h1):
                            th = time.perf_counter() - t0
                        if tl_ != tl_ and st["launch_handle"]:
                            try:
                                if runner.is_task_done(hl):
                                    tl_ = time.perf_counter() - t0
                            except Exception:
                                st["launch_handle"] = False
                        if all(runner.is_task_done(h_) for h_ in hy):
                            break
                    if th != th:
                        th = time.perf_counter() - t0
                else:
                    for h_ in [h1] + hy:
                        runner.task_wait(h_)
                return time.perf_counter() - t0, ti, th, tl_

            CASES = [("back_to_back", {}), ("gap_0.3ms_sleep", dict(gap=3e-4)), ("gap_2ms_sleep", dict(gap=2e-3)),
                     ("gap_20ms_sleep", dict(gap=2e-2)), ("gap_0.3ms_busy", dict(burn=3e-4)),
                     ("gap_2ms_busy", dict(burn=2e-3)), ("timeline_back_to_back", dict(timeline=True)),
                     ("timeline_gap_2ms_busy", dict(burn=2e-3, timeline=True))]

            def block(label, cases=CASES, n=24):
                for name, kw in cases:
                    rows = np.array([one(**kw) for _ in range(n)][2:]) * 1e3
                    tot = rows[:, 0]
                    extra = ""
                    if kw.get("timeline"):
                        extra = (f",h2d_done_ms={np.median(rows[:, 2]):.3f},launch_done_ms="
                                 f"{np.nanmedian(rows[:, 3]) if st['launch_handle'] else float('nan'):.3f}")
                    print(f"PROBE,solve,{label},case={name},n={len(tot)},min_ms={tot.min():.3f},"
                          f"median_ms={np.median(tot):.3f},issue_ms={np.median(rows[:, 1]):.3f}{extra}", flush=True)
                    if kw.get("timeline") or name == "back_to_back":     # every trial
                        for _i, _r in enumerate(rows):
                            print(f"PROBE,trial,{label},case={name},rep={_i},total_ms={_r[0]:.4f},issue_ms={_r[1]:.4f},"
                                  f"h2d_done_ms={_r[2]:.4f},launch_done_ms={_r[3]:.4f}", flush=True)

            one()
            y_keep = ydev[0].copy()
            wake("plain")
            block("plain")
            block("plain2", CASES[:4])
            print(f"PROBE,calls,the nonblocking calls return after (median, ms): h2d {np.median(st['c_h2d']) * 1e3:.3f}, "
                  f"+ launch {np.median(st['c_launch']) * 1e3:.3f} (cumulative)", flush=True)
            # (first run of this probe) spinner threads on 58 of the worker's 64 cores made every solve
            # take 22-33 ms: the runtime needs its own threads scheduled at once. DLD_PROBE_SPIN=<n> repeats that.
            ns = int(os.environ.get("DLD_PROBE_SPIN", "0") or 0)
            if have and ns >= 1:
                got = lib.io_spin_start(ns)
                time.sleep(0.05)
                print(f"PROBE,spin,threads={got} of {ncpu} cpus (quota {qcpu:g})", flush=True)
                block(f"spin{got}", CASES[:2])
                lib.io_spin_stop()

            # one transfer alone, blocking, by size: what its time depends on (the call, the PE rows = channels, the
            # bytes). The x region is w PE columns x h PE rows x L words, the y region likewise with 1 word.
            def sweep(name, fn, shapes, n=16):
                shapes = [t_ for i_, t_ in enumerate(shapes) if min(t_) >= 1 and t_ not in shapes[:i_]]
                for (w_, h_, L_) in shapes:
                    arr = np.zeros(w_ * h_ * L_, dtype=np.float32)
                    ts_ = []
                    for _ in range(n):
                        t_ = time.perf_counter()
                        fn(arr, w_, h_, L_)
                        ts_.append(time.perf_counter() - t_)
                    ts_ = np.array(ts_[2:]) * 1e3
                    print(f"PROBE,{name},w={w_},h={h_},L={L_},MB={arr.nbytes * 1e-6:.4f},min_ms={ts_.min():.3f},"
                          f"median_ms={np.median(ts_):.3f}", flush=True)
            x0_, y0_, xw_, xh_ = io_p.xr
            u0_, v0_, yw_, yh_ = io_p.yr
            # a kernel built with --batch NB has NB times the words per PE: the same bytes over 1/2 and 1/4 of the PE
            # rows (fewer rows = fewer per-row set-ups, but fewer channels carry the bytes), and rows alone
            nbp = int(getattr(io_p, "NB", 1) or 1)
            more_x = [(xw_, xh_ // f_, io_p.xL * f_) for f_ in (2, 4) if f_ <= nbp]
            more_y = [(yw_, yh_ // f_, io_p.yL_head * f_) for f_ in (2, 4) if f_ <= nbp]
            sweep("h2d", lambda a_, w_, h_, L_: runner.memcpy_h2d(x_id, a_, x0_, y0_, w_, h_, L_, nonblock=False, **mkw_p),
                  [(1, 1, 1), (1, 16, 1), (1, 64, 1), (1, 256, 1), (1, xh_, 1), (xw_, xh_, 1), (xw_, xh_, io_p.xL // 2),
                   (xw_, xh_, io_p.xL)] + more_x)
            sweep("d2h", lambda a_, w_, h_, L_: runner.memcpy_d2h(a_, y_id, u0_, v0_, w_, h_, L_, nonblock=False, **mkw_p),
                  [(1, 1, 1), (1, 16, 1), (1, 64, 1), (1, 256, 1), (1, yh_, 1), (yw_ // 8, yh_, 1), (yw_ // 2, yh_, 1),
                   (yw_, yh_, io_p.yL_head)] + more_y)
            # an H2D shaped like the y region (many PE columns, 1 word per PE) against the x region (few columns,
            # many words): what the input would cost if its homes were the outputs' homes. It writes y_local, which
            # the next solve overwrites.
            sweep("h2d_yshape", lambda a_, w_, h_, L_: runner.memcpy_h2d(y_id, a_, u0_, v0_, w_, h_, L_, nonblock=False,
                                                                        **mkw_p),
                  [(yw_, yh_, io_p.yL_head), (yw_ // 2, yh_, io_p.yL_head)])

            def seq_yshape():
                """the whole sequence with the input sent in the y region's shape (into y_local: the solve's result
                is not used; x_local keeps the last right-hand side, so the kernel does the same work)"""
                ya_ = np.zeros(yw_ * yh_ * io_p.yL_head, dtype=np.float32)
                ts_ = []
                for _ in range(16):
                    t_ = time.perf_counter()
                    h1 = runner.memcpy_h2d(y_id, ya_, u0_, v0_, yw_, yh_, io_p.yL_head, nonblock=True, **mkw_p)
                    runner.launch("dld_solve", nonblock=True)
                    hy = io_p.d2h_y(runner, ydev[0], y_id, mkw_p, True)
                    for h_ in [h1] + hy:
                        runner.task_wait(h_)
                    ts_.append(time.perf_counter() - t_)
                ts_ = np.array(ts_[2:]) * 1e3
                print(f"PROBE,seq_yshape,min_ms={ts_.min():.3f},median_ms={np.median(ts_):.3f}", flush=True)
            one()                                        # the right-hand side back in x_local after the sweeps
            seq_yshape()

            def seq_rows(f_):
                """the whole sequence with both transfers over 1 / f_ of the PE rows and f_ times the words per PE
                (the same bytes; needs a kernel built with --batch >= f_ for the words). The solve's result is
                not used: what is timed is the link around the same kernel work."""
                xa_ = np.zeros(xw_ * (xh_ // f_) * io_p.xL * f_, dtype=np.float32)
                ya_ = np.zeros(yw_ * (yh_ // f_) * io_p.yL_head * f_, dtype=np.float32)
                ts_ = []
                for _ in range(22):
                    t_ = time.perf_counter()
                    h1 = runner.memcpy_h2d(x_id, xa_, x0_, y0_, xw_, xh_ // f_, io_p.xL * f_, nonblock=True, **mkw_p)
                    runner.launch("dld_solve", nonblock=True)
                    h2 = runner.memcpy_d2h(ya_, y_id, u0_, v0_, yw_, yh_ // f_, io_p.yL_head * f_, nonblock=True,
                                           **mkw_p)
                    runner.task_wait(h1)
                    runner.task_wait(h2)
                    ts_.append(time.perf_counter() - t_)
                ts_ = np.array(ts_[2:]) * 1e3
                print(f"PROBE,seq_rows,rows=1/{f_},min_ms={ts_.min():.3f},median_ms={np.median(ts_):.3f}", flush=True)
            for rep_ in range(3):                        # interleaved with the usual sequence: A B A B A B
                block(f"rows_ref{rep_}", CASES[:1])
                for f_ in (2, 4):
                    if f_ <= nbp:
                        seq_rows(f_)
            one()
            block("plain_after_yshape", CASES[:1])
            # the same full transfers from / into arrays on huge pages (2 MB aligned, MADV_HUGEPAGE)
            try:
                import mmap
                def huge(nwords):
                    m_ = mmap.mmap(-1, ((4 * nwords + (2 << 20) - 1) // (2 << 20) + 1) * (2 << 20))
                    if hasattr(mmap, "MADV_HUGEPAGE"):
                        m_.madvise(mmap.MADV_HUGEPAGE)
                    a_ = np.frombuffer(m_, dtype=np.float32, count=nwords)
                    a_[:] = 0.0
                    return a_, m_
                xh_a, _m1 = huge(xw_ * xh_ * io_p.xL)
                yh_a, _m2 = huge(yw_ * yh_ * io_p.yL_head)
                for nm_, fn_ in (("h2d_huge", lambda: runner.memcpy_h2d(x_id, xh_a, x0_, y0_, xw_, xh_, io_p.xL,
                                                                       nonblock=False, **mkw_p)),
                                 ("d2h_huge", lambda: runner.memcpy_d2h(yh_a, y_id, u0_, v0_, yw_, yh_, io_p.yL_head,
                                                                       nonblock=False, **mkw_p))):
                    ts_ = []
                    for _ in range(16):
                        t_ = time.perf_counter()
                        fn_()
                        ts_.append(time.perf_counter() - t_)
                    ts_ = np.array(ts_[2:]) * 1e3
                    print(f"PROBE,{nm_},min_ms={ts_.min():.3f},median_ms={np.median(ts_):.3f}", flush=True)
            except Exception as e_:
                print(f"PROBE,huge,skipped ({type(e_).__name__}: {e_})", flush=True)
            # the full H2D as two halves (PE columns) from two threads at once, against one call
            try:
                import threading
                wa_ = xw_ // 2
                ha_ = [np.zeros(wa_ * xh_ * io_p.xL, dtype=np.float32),
                       np.zeros((xw_ - wa_) * xh_ * io_p.xL, dtype=np.float32)]
                ts_ = []
                for _ in range(16):
                    bar_ = threading.Barrier(3)

                    def half(i_):
                        bar_.wait()
                        runner.memcpy_h2d(x_id, ha_[i_], x0_ + (0 if i_ == 0 else wa_), y0_,
                                          (wa_ if i_ == 0 else xw_ - wa_), xh_, io_p.xL, nonblock=False, **mkw_p)
                    th_ = [threading.Thread(target=half, args=(i_,)) for i_ in (0, 1)]
                    for t__ in th_:
                        t__.start()
                    bar_.wait()
                    t_ = time.perf_counter()
                    for t__ in th_:
                        t__.join()
                    ts_.append(time.perf_counter() - t_)
                ts_ = np.array(ts_[2:]) * 1e3
                print(f"PROBE,h2d_2threads,min_ms={ts_.min():.3f},median_ms={np.median(ts_):.3f}", flush=True)
            except Exception as e_:
                print(f"PROBE,h2d_2threads,skipped ({type(e_).__name__}: {e_})", flush=True)
            if dma_fd >= 0:
                os.write(dma_fd, struct.pack("i", 0))
                time.sleep(0.05)
                wake("dma0")
                block("dma0", CASES[:6])
                os.close(dma_fd)
            block("plain3", CASES[:4])
            one()
            print(f"PROBE,check,outputs of the last probe solve equal the first: {bool((ydev[0] == y_keep).all())}",
                  flush=True)

        nsolve = 0
        for r in range(args.solves):
            for tag, kind, KB in MODES:
                res = RES[tag]
                ids = [(nsolve + k) % len(src) for k in range(KB)]
                nsolve += KB
                if kind == "legacy":
                    xfull[:] = 0.0
                    xfull[io.x_rows] = src[ids[0]]
                    ta = time.perf_counter()
                    xflat = pack_x(pl, xfull)
                    tb_ = time.perf_counter()
                    h2d("x_local", xflat, pl.MAX_X)
                    if args.barrier:
                        res["bar"].append(barrier())
                    runner.launch("dld_solve", nonblock=False)
                    d2h(y_flat, "y_local", pl.MAX_Y)
                    tc = time.perf_counter()
                    yout[0][:] = gather_y(pl, y_flat)
                    td = time.perf_counter()
                    res["rows"].append((tb_ - ta, tc - tb_, td - tc, td - tc))
                    if args.barrier:
                        read_tsc(res)
                else:
                    nb = kind in ("nb", "pl")
                    io_, mkw_ = IOS[iokey(tag)], (mkw_row if ROWO[tag] else mkw)
                    xdev, ydev = XDEV[iokey(tag)], YDEV[iokey(tag)]
                    if THR:
                        dld_io.set_threads(THR.get(tag, NT_CAL))
                    ta = time.perf_counter()
                    if kind in ("it", "ita"):
                        # m applications in one launch (kernel dld_iter): v_k = sigma * A v_{k-1}. Timed: the H2D of
                        # v_0, the launch and the D2H of v_m (it) or of all m results (ita); per application =
                        # the total / m. sigma: a power of two near 1 / (growth of one application), so f32 stays
                        # in range and the scaling is exact.
                        st_ = ITST.setdefault(id(io_), {})
                        if "sig" not in st_:
                            # sigma from a short power iteration with single launches (same homes: the y array is
                            # the next x array): the growth of the LAST step estimates the dominant eigenvalue;
                            # the first step alone underestimated it about 1000 times on chr21, and 16
                            # applications then overflowed f32
                            u_ = io_.new_x()
                            io_.pack_x(src[0], u_)
                            y1_ = io_.new_y()
                            gs_ = []
                            for _k in range(10):
                                if DBG_ITER:
                                    print(f"  [debug] {tag}: power step {_k}", flush=True)
                                hs = [runner.memcpy_h2d(x_id, u_, *io_.xr, io_.xL, nonblock=True, **mkw_)]
                                runner.launch("dld_solve", nonblock=True)
                                hs.extend(io_.d2h_y(runner, y1_, y_id, mkw_, True))
                                wait_handles(hs)
                                n0_, n1_ = float(np.abs(u_).max()), float(np.abs(y1_).max())
                                gs_.append(n1_ / max(n0_, 1e-30))
                                u_ = (y1_ / np.float32(max(n1_, 1e-30))).astype(np.float32)
                            g_ = max(gs_[-3:])
                            st_["sig"] = float(2.0 ** (-int(np.ceil(np.log2(max(g_, 1e-30))))))
                            print(f"  {tag}: growth per application over 10 power steps {[f'{v:.3g}' for v in gs_]}: "
                                  f"sigma = {st_['sig']:.3e}")
                        sig_ = st_["sig"]
                        # a nonzero right-hand side: the rotation through the scaled copies (one of them zero) can
                        # give one sequence the zero vector in every repetition
                        i_ = ids[0] if np.any(src[ids[0]]) else 0
                        io_.pack_x(src[i_], xdev[0])
                        yit_ = io_.new_yi(KB) if kind == "ita" else ydev[0]
                        if DBG_ITER:
                            print(f"  [debug] {tag}: dld_iter m={KB}, sigma {sig_:.3e}, x {len(xdev[0])} words, y "
                                  f"{len(yit_)} words, regions {io_.xr} / {io_.yr} x {io_.xL} / {io_.yL}", flush=True)
                        tb_ = time.perf_counter()
                        wait_handles(io_.apply_iter(runner, x_id, y_id, xdev[0], yit_, KB, mkw_, sigma=sig_,
                                                    wait=False))
                        tc = time.perf_counter()
                        res["rows"].append((0.0, (tc - tb_) / KB, 0.0, 0.0))
                        if True:
                            # the check, every repetition (the right-hand sides rotate through scaled copies, one of
                            # them zero, so checking only some repetitions can leave an m checked on zeros alone):
                            # the same m applications one launch at a time (H2D, dld_solve, D2H), the scale and
                            # shift done here with the kernel's three f32 operations: bit for bit
                            def stepwise(theta_):
                                u_, out_ = xdev[0].copy(), []
                                y1_ = io_.new_y()
                                for _k in range(KB):
                                    hs = [runner.memcpy_h2d(x_id, u_, *io_.xr, io_.xL, nonblock=True, **mkw_)]
                                    runner.launch("dld_solve", nonblock=True)
                                    hs.extend(io_.d2h_y(runner, y1_, y_id, mkw_, True))
                                    wait_handles(hs)
                                    t_ = (np.float32(theta_) * u_).astype(np.float32)
                                    u_ = (np.float32(sig_) * (y1_ - t_).astype(np.float32)).astype(np.float32)
                                    out_.append(u_)
                                return out_
                            ref_ = stepwise(0.0)
                            def eqn(a_, b_):           # bit for bit; two NaNs count as equal
                                return bool(((a_ == b_) | (np.isnan(a_) & np.isnan(b_))).all())
                            if kind == "ita":
                                got_ = yit_.reshape(io_.yr[3], io_.yr[2], KB, io_.yL)    # block j = v_{KB-j}
                                same_ = [eqn(got_[:, :, KB - 1 - k_].ravel(), ref_[k_]) for k_ in range(KB)]
                            else:
                                same_ = [eqn(yit_, ref_[-1])]
                            nf_ = int((~np.isfinite(ref_[-1])).sum())
                            if nf_:
                                print(f"  {tag} rep {r}: {nf_:,} values of v_{KB} are not finite (sigma too large for "
                                      f"{KB} applications)")
                            res["bad"] += int(not all(same_))
                            nz_ = int((ref_[-1] != 0).sum())
                            if nz_:
                                ITST.setdefault("nonzero_ok", {}).setdefault(tag, []).append(all(same_))
                            print(f"  {tag} rep {r}: {KB} applications in one launch, {(tc - tb_) * 1e3:.3f} ms "
                                  f"({(tc - tb_) / KB * 1e3:.3f} per application); equal to {KB} single launches "
                                  f"bit for bit: {same_} ({nz_:,} nonzero values in v_{KB}, max "
                                  f"{float(np.abs(ref_[-1]).max()):.3e})" + ("" if all(same_) else "  <-- MISMATCH"))
                            if kind == "ita" and r == 0:
                                # a shift as well: v_k = sigma * (A v_{k-1} - theta * v_{k-1})
                                th_ = 0.25 / sig_
                                y2_ = io_.new_yi(KB)
                                wait_handles(io_.apply_iter(runner, x_id, y_id, xdev[0], y2_, KB, mkw_, sigma=sig_,
                                                            theta=th_, wait=False))
                                ref2_ = stepwise(th_)
                                g2_ = y2_.reshape(io_.yr[3], io_.yr[2], KB, io_.yL)
                                d_ = max(float(np.abs(g2_[:, :, KB - 1 - k_].ravel() - ref2_[k_]).max())
                                         / max(float(np.abs(ref2_[k_]).max()), 1e-30) for k_ in range(KB))
                                ex_ = all(bool((g2_[:, :, KB - 1 - k_].ravel() == ref2_[k_]).all()) for k_ in range(KB))
                                res["bad"] += int(d_ > 1e-6)
                                print(f"  {tag}: with the shift theta = {th_:.3e}: bit for bit {ex_}, max difference "
                                      f"relative to the largest value {d_:.1e}" + ("" if d_ <= 1e-6 else "  <-- MISMATCH"))
                        continue
                    if kind == "op":
                        # the caller's vector is already in the x array's layout (packed here, not timed); timed:
                        # the three calls, then one pass from the y array to the next x array
                        if OPMAP.get(id(io_)) is None:
                            _kh = K // 2                 # fused: sample at UP row i -> output row 2K - 1 - i
                            OPMAP[id(io_)] = io_.operator_map(K - 1 - np.asarray(io_.x_rows, dtype=np.int64))
                            XOP[id(io_)] = io_.new_x()
                            assert int(np.asarray(io_.x_rows).max()) < _kh
                        io_.pack_x(src[ids[0]], xdev[0])
                        tb_ = time.perf_counter()               # = DevIO.apply_device, the two parts timed apart
                        hs = [runner.memcpy_h2d(x_id, xdev[0], *io_.xr, io_.xL, nonblock=True, **mkw_)]
                        runner.launch("dld_solve", nonblock=True)
                        hs.extend(io_.d2h_y(runner, ydev[0], y_id, mkw_, True))
                        wait_handles(hs)
                        tc = time.perf_counter()
                        if io_.same_layout:
                            # --same-homes: the y array IS the next x array; nothing to do on the host
                            XOP[id(io_)] = ydev[0]
                        else:
                            dld_io.par_permute(XOP[id(io_)], OPMAP[id(io_)][0], ydev[0], OPMAP[id(io_)][1])
                        td = time.perf_counter()
                        res["rows"].append((0.0, tc - tb_, td - tc, td - tc))     # "unpack" = the one pass
                        if r == 0:
                            _yo = io_.unpack_y(ydev[0])                       # the slow way: unpack, reorder, pack
                            _yr = np.asarray(io_.y_rows, dtype=np.int64)
                            _o = np.argsort(_yr)
                            _z = _yo[_o][np.searchsorted(_yr[_o], K - 1 - np.asarray(io_.x_rows, dtype=np.int64))]
                            _xc = io_.new_x()
                            io_.pack_x(_z, _xc)
                            print(f"  {tag}: the next input by "
                                  + ("NO pass (same homes: the y array)" if io_.same_layout else "one pass")
                                  + f" equals unpack + pack: {bool((_xc == XOP[id(io_)]).all())}")
                            res["bad"] += int(not (_xc == XOP[id(io_)]).all())
                    elif kind == "bt":
                        # K batches of NB right-hand sides: one H2D, one launch (dld_batch), one D2H per batch
                        KQ = BTK[tag]
                        xb_, yb_ = xbat[iokey(tag)], ybat[iokey(tag)]
                        for j in range(KQ):
                            io_.pack_xb([src[i] for i in ids[j * NBAT:(j + 1) * NBAT]], xb_[j])
                        tb_ = time.perf_counter()
                        io_.check_mkw(mkw_)
                        hs = []
                        for j in range(KQ):
                            hs.append(runner.memcpy_h2d(x_id, xb_[j], *io_.xr, io_.xbL, nonblock=True, **mkw_))
                            runner.launch("dld_batch", nonblock=True)
                            hs.append(runner.memcpy_d2h(yb_[j], y_id, *io_.yr, io_.ybL, nonblock=True, **mkw_))
                        wait_handles(hs)
                        tc = time.perf_counter()
                        for j in range(KQ):
                            io_.unpack_yb(yb_[j], yout[j * NBAT:(j + 1) * NBAT],
                                          [yinv[i] for i in ids[j * NBAT:(j + 1) * NBAT]], "nat")
                        td = time.perf_counter()
                        for j in range(KQ):
                            io_.unpack_yb(yb_[j], yout[j * NBAT:(j + 1) * NBAT],
                                          [yinv[i] for i in ids[j * NBAT:(j + 1) * NBAT]], "dev")
                        te_ = time.perf_counter()
                        res["rows"].append(((tb_ - ta) / KB, (tc - tb_) / KB, (td - tc) / KB, (te_ - td) / KB))
                        for j in range(KQ):
                            io_.unpack_yb(yb_[j], yout[j * NBAT:(j + 1) * NBAT],
                                          [yinv[i] for i in ids[j * NBAT:(j + 1) * NBAT]], "plan")
                    elif kind == "pl":
                        io_.solve_queued(runner, x_id, y_id, [src[i] for i in ids], yout, xdev, ydev, mkw_,
                                        scales=[yinv[i] for i in ids], order=("dev" if DEVO[tag] else "nat"),
                                        queue=os.environ.get("DLD_PL_SERIAL") != "1")
                        te_ = time.perf_counter()
                        res["rows"].append((0.0, (te_ - ta) / KB, 0.0, 0.0))     # one wall time: all of it
                    else:
                        for k in range(KB):
                            io_.pack_x(src[ids[k]], xdev[k])
                        tb_ = time.perf_counter()
                        hs = []
                        for k in range(KB):
                            io_.check_mkw(mkw_)
                            hs.append(runner.memcpy_h2d(x_id, xdev[k], *io_.xr, io_.xL, nonblock=nb, **mkw_))
                            if kind == "bar":
                                _t = time.perf_counter()
                                d2h_dev(_bar, "time_buf", 1)
                                res["bar"].append(time.perf_counter() - _t)
                            runner.launch("dld_solve", nonblock=nb)
                            if kind == "bar" and args.launch_gap_ms > 0:
                                time.sleep(args.launch_gap_ms * 1e-3)      # the read's command after the solve's end
                            hs.extend(io_.d2h_y(runner, ydev[k], y_id, mkw_, nb))
                        if nb and SPIN[tag]:
                            for h_ in hs:
                                while not runner.is_task_done(h_):
                                    pass
                        elif nb:
                            wait_handles(hs)
                        tc = time.perf_counter()
                        for k in range(KB):
                            io_.unpack_y_nat(ydev[k], yout[k], yinv[ids[k]])   # ascending row order: a caller's numbering
                        td = time.perf_counter()
                        for k in range(KB):
                            io_.unpack_y_dev(ydev[k], yout[k], yinv[ids[k]])   # device order: the cheap gather
                        te_ = time.perf_counter()
                        res["rows"].append(((tb_ - ta) / KB, (tc - tb_) / KB, (td - tc) / KB, (te_ - td) / KB))
                    for k in range(KB if kind != "bt" else 0):
                        io_.unpack_y(ydev[k], yout[k], yinv[ids[k]])       # the plan's order, for the checks (not timed)
                    if kind == "bar":
                        read_tsc(res)
                    if io.y16 or io.yp:
                        # not timed: the f32 outputs of the last solve are still on the PEs (y_local). What came
                        # back as f16 must be exactly their rounding (packed: their top 24 / 21 bits).
                        yfull = np.zeros(io.yL_full * io.yr[2] * io.yr[3], dtype=np.float32)
                        runner.memcpy_d2h(yfull, runner.get_id("y_local"), *io.yr, io.yL_full, nonblock=False, **mkw)
                        want = (fpq(yfull[io.y_src_full], io.y_bits) if io.yp else f16q(yfull[io.y_src_full])) \
                            * yinv[ids[KB - 1]]
                        res["h16"][0] += 1
                        res["h16"][1] += int(not np.array_equal(want, yout[KB - 1]))
                row = res["rows"][-1]
                for k in range(KB):
                    if rhs is not None:
                        en, em, nbad = grg_check_vals(yout[k], ids[k])
                        rep_grg.append((ids[k], en, em, nbad))
                        res["bad"] += int(nbad > 0)
                        if r < 2 or nbad:
                            print(f"  {tag} solve {r}.{k}: rhs {rhs['labels'][ids[k]]}: pack {row[0]*1e3:.3f} io "
                                  f"{row[1]*1e3:.3f} unpack {row[2]*1e3:.3f} ms per solve; vs pygrgl max rel err nodes "
                                  f"{en:.3e} mutations {em:.3e}, entries > {args.rtol}: {nbad}")
                    else:
                        exp = y_ref0 * np.float32(fact[ids[k]])
                        if io.y16 and kind != "legacy":          # what a correct device returns: the f32 result as f16
                            exp = f16q(exp * np.float32(ysc[ids[k]])) * yinv[ids[k]]
                        elif io.yp:                              # ... or its top 24 / 21 bits
                            exp = fpq(exp, io.y_bits)
                        ndiff = int((yout[k] != exp).sum())
                        res["bad"] += int(ndiff > 0)
                        if r < 2 or ndiff:
                            print(f"  {tag} solve {r}.{k}: b~ x {fact[ids[k]]:g}: pack {row[0]*1e3:.3f} io {row[1]*1e3:.3f} "
                                  f"unpack {row[2]*1e3:.3f} ms per solve; {ndiff} of {len(exp)} outputs differ from the "
                                  f"first solve x {fact[ids[k]]:g}" + ("" if ndiff == 0 else "  <-- MISMATCH"))
        if ITST.get("nonzero_ok"):
            print("  it / ita: launches checked bit for bit on NONZERO vectors: "
                  + ", ".join(f"{t_} {sum(v_)} of {len(v_)}" for t_, v_ in ITST["nonzero_ok"].items()))
        if PROBE:
            link_probe()
finally:
    runner.stop()

# ------------------------------------------------------------------------------- timing
tb = tb.reshape(nw, n_dev).astype(np.uint64) & np.uint64(0xFFFF)
stamps = tb[0::3] + tb[1::3] * np.uint64(1 << 16) + tb[2::3] * np.uint64(1 << 32)
t_start, t_end = stamps[0], stamps[1]
total = (t_end - t_start).astype(np.int64)
if args.save_times:
    # rel[0] = end - start, rel[1 + r] = end of round r - start, per device PE (index px * S + py on the square);
    # solves[k] = end - start of the k-th timed solve
    _rel = (stamps[1:] - stamps[0][None, :]).astype(np.int64)
    np.savez("dld_times.npz", rel=_rel.astype(np.int32), S=S, G=pl.G, TS=TS, NR=pl.NR, dev_w=DEV_W, dev_h=DEV_H,
             solves=np.array(TSC_ALL, dtype=np.int32).reshape(len(TSC_ALL), -1),
             **({"go_armed": np.array([g[0] for g in GO_ALL], dtype=np.int32),      # [first + timed solves, PE]
                 "go_arrival": np.array([g[1] for g in GO_ALL], dtype=np.int32), "gostart": GOSTART,
                 # the PE's own clock at its start (slot 0) in every timed solve: go_start - go_arrival[1:] = the
                 # aligned wait as it ran
                 "go_start": np.array(GO_T0, dtype=np.int64)} if GOSTART else {}),
             # the PE's own clock at its start: of the first solve, and of every timed solve. The clock restarts
             # at the PE's launch, so this is launch -> start (the aligned wait as it ran; with GOSTART it
             # includes the wait for the wavelet)
             t0_first=stamps[0].astype(np.int64), solves_t0=np.array(T0_ALL, dtype=np.int64).reshape(len(T0_ALL), -1),
             solves_rel=np.array(TSR_ALL, dtype=np.int32).reshape(len(TSR_ALL), _rel.shape[0], -1))
    print(f"  per-PE stamps saved: dld_times.npz (first solve: start, end, {min(pl.NR, TS)} round ends; "
          f"{len(TSC_ALL)} timed solves)")
print(f"\n  TSC cycles total: max={total.max():,} mean={total.mean():,.0f} min={total.min():,}")
GO_BAD = False
if GOSTART:
    # the start wavelet must find every PE armed and idle: margin = its arrival - the end of the launch's work, on the
    # PE's own clock (which restarts at the PE's launch). The source's own margin is its wait. Between solves the
    # arrival's spread on one PE is the spread of the launch's arrival there (the wavelet's travel does not change).
    _arm = np.array([g[0] for g in GO_ALL], dtype=np.int64)
    _arr = np.array([g[1] for g in GO_ALL], dtype=np.int64)
    _mg = _arr - _arm
    GO_BAD = bool(_mg.min() < 256)
    _sp = (_arr[1:].max(axis=0) - _arr[1:].min(axis=0)) if len(GO_ALL) > 2 else np.zeros(1, dtype=np.int64)
    print(f"GO_START,gostart={GOSTART},launches={len(GO_ALL)},margin_min={int(_mg.min())},margin_median={int(np.median(_mg))},"
          f"margin_max={int(_mg.max())},first_launch_margin_min={int(_mg[0].min())},armed_after_launch_max={int(_arm.max())},"
          f"armed_after_launch_max_first={int(_arm[0].max())},arrival_spread_between_solves_mean={_sp.mean():.2f},"
          f"arrival_spread_between_solves_max={int(_sp.max())},ok={int(not GO_BAD)}")
    if GO_BAD:
        print("ERROR: GOSTART: the start wavelet reached a PE less than 256 cycles after it was armed (or before): that "
              "PE's start depended on the launch; build with a larger --go-start")
ALIGN = int(cparams.get("ALIGN", 0))
ALIGNX = int(cparams.get("ALIGNX", 0))
if ALIGN or ALIGNX:
    # aligned start: PE (x, y) waited (ALIGNX * (width - 1 - x) + ALIGN * y) / 16 cycles after its launch before slot
    # 0 was stamped (physical coordinates)
    _idx = np.arange(n_dev, dtype=np.int64)
    _fx, _fy = ((_idx % S), (_idx // S)) if TR else ((_idx // S), (_idx % S))
    wait = (ALIGNX * (DEV_W - 1 - _fx) + ALIGN * _fy) // 16
    print(f"  aligned start: PE (x, y) waits {ALIGNX / 16:.3f} * ({DEV_W - 1} - x) + {ALIGN / 16:.3f} * y cycles (max "
          f"{int(wait.max()):,}); the total above is from the aligned start. From each PE's own launch: "
          f"max={int((total + wait).max()):,} mean={float((total + wait).mean()):,.0f}")
NRr = pl.NR
nts = min(NRr, TS)
lv = stamps[2:2 + nts]
bott = int(total.argmax())
prev = np.vstack([t_start[None, :], lv[:-1]]) if nts else t_start[None, :]
D = (lv - prev).astype(np.int64)
print("  per round: 'max' = max over PEs of (round end - previous round end); 'crit' = the same delta on the")
print("  bottleneck PE (sums to its total); 'at' = PE (px,py) holding the max. A PE's round ends when it has")
print("  reduced all its row chunks and applied all its column chunks of that round")
print(f"    {'round':>5} {'max':>9} {'at':>11} {'crit':>9} {'crit cum':>10}   plan")
cum = 0
for r in range(nts):
    dr = D[r]
    a = int(dr.argmax())
    cum += int(dr[bott])
    print(f"    {r:5d} {dr.max():>9,} {f'({a // S},{a % S})':>11} {int(dr[bott]):>9,} {cum:>10,}   "
          f"rows/class max {int(pl.rows_class_rnd_max[r])}, pieces {int(pl.pieces_rnd_max[r])}, "
          f"nnz/PE max {int(pl.nnz_pe_rnd_max[r])}, local edges {int(pl.loc_rnd[r])}")
if NRr > TS:
    print(f"    (rounds {TS}..{NRr-1} not stamped; total includes them)")
print(f"  bottleneck PE (px={bott // S}, py={bott % S}): {total[bott]:,} cycles "
      f"(sum of per-round maxima {int(D.max(axis=1).sum()) if nts else 0:,})")


def launch_stagger():
    """Where the launch went, from the PEs' own clocks (every run prints it; no kernel support needed).

    The PEs do not start together, and each PE's clock starts at its own launch. Say the launch reaches PE (x, y) at
    a x + b (rows - 1 - y): a cycles later per PE column to the east, b per PE row up. Round 0 ends on a PE when the
    first piece of its column class cx has arrived and is applied. That piece leaves its root when row cx is reduced:
    the row's east end starts last (for a > 0) and its stream then travels the columns between the east end and the
    root at the reduce's transit r per column (router + one leader per segment: about 2.07 + 12.1 / G). The piece
    then travels |y - cx| routers. On the PE's own clock:
        round 0 ends at  const - (a + r) x + b (y - cx) + h |y - cx|
    A least-squares fit over the class PEs off the diagonal gives a + r, b and the router hop h (expected 2.07).
    So the coefficient on x is NOT the launch alone: the launch is that minus r (printed with the model's r).
    With a wait (--align) the stamps are taken after it. The coefficient is then not linear in what is left: once
    the west end of a row starts last instead of the east end the transit term changes sign, so a perfectly
    aligned start reads between -r and +r, and an over-waited one about -(r + excess)."""
    if nts < 1:
        return
    idx = np.arange(n_dev, dtype=np.int64)
    lx, ly = idx // S, idx % S                                   # logical: position along the lane, lane (= row class)
    if AUX:
        cls_of = np.full(W, -1, dtype=np.int64)
        cls_of[np.asarray(ACOLS)] = np.arange(S)
        cx = cls_of[lx]
    else:
        cx = lx
    r0 = (lv[0] - t_start).astype(np.float64)
    ok = (cx >= 0) & (cx != ly) & (r0 > 0)
    if ok.sum() < 100:
        return
    x_, d_ = lx[ok].astype(np.float64), (ly[ok] - cx[ok]).astype(np.float64)
    A = np.stack([np.ones(len(x_)), x_, d_, np.abs(d_)], axis=1)
    y_ = r0[ok]
    keep = np.ones(len(y_), dtype=bool)
    for _ in range(2):                                           # one refit without the 3-sigma outliers
        c, *_r = np.linalg.lstsq(A[keep], y_[keep], rcond=None)
        res = y_ - A @ c
        sd = float(res[keep].std())
        keep = np.abs(res) < 3 * sd
    how = "logical lane position / lane (the layout is turned: position = physical row, lane = physical column)" if TR \
        else "PE column x / PE row y"
    print(f"\n  launch stagger, from the end of round 0 on each PE's own clock ({int(keep.sum()):,} class PEs, {how}):")
    print(f"    fit: {c[0]:,.0f} {c[1]:+.3f} * position {c[2]:+.3f} * (lane - column class) {c[3]:+.3f} * |lane - column class|"
          f"   residual sd {sd:,.0f}")
    if not TR:
        r_tr = 2.07 + 12.1 / max(1, (AUX + 1) if AUX else int(pl.G))      # one join per segment on the way
        print(f"    -> per PE column: {-c[1]:.2f} = launch + row-reduce transit ({r_tr:.2f} in the model: launch about "
              f"{-c[1] - r_tr:.2f} later per column to the east); per PE row up: {c[2]:.2f}; router hop {c[3]:.2f}"
              + (f"  (what is left after the kernel's wait: --align {ALIGNX / 16:.3f},{ALIGN / 16:.3f})"
                 if (ALIGN or ALIGNX) else ""))
    if TR:
        # turned layout: a lane is a PE column and its TOP end starts last. The same algebra with the coordinates
        # swapped: round 0 ends at const + (b + r) * position - a * (lane - column class) + h |lane - column class|
        r_tr = 2.07 + 12.1 / max(1, AUX + 1)
        print(f"    -> turned layout: per PE row up + reduce transit: {c[1]:.2f} ({r_tr:.2f} of it transit in the model: "
              f"launch about {c[1] - r_tr:.2f} per row); per PE column to the east: {-c[2]:.2f}; router hop {c[3]:.2f}")
        print(f"LAUNCH_STAGGER,per_column={-c[2]:.3f},per_row_up_plus_transit={c[1]:.3f},hop={c[3]:.3f},resid_sd={sd:.0f},"
              f"n={int(keep.sum())},turned=1,alignx16={ALIGNX},aligny16={ALIGN}")
        return
    print(f"LAUNCH_STAGGER,per_column_plus_transit={-c[1]:.3f},per_row_up={c[2]:.3f},hop={c[3]:.3f},resid_sd={sd:.0f},n={int(keep.sum())},"
          f"turned={int(TR)},alignx16={ALIGNX},aligny16={ALIGN}")


try:
    launch_stagger()
except Exception as ex:                                          # a diagnostic must never stop the run's report
    print(f"  launch stagger fit skipped: {type(ex).__name__}: {ex}")


def rounds_dump():
    """The end of every round on the root PE of every class, on the root's own clock (cycles after its launch; in a
    build that waits, after its stamped start): one line per round, ROUNDS_ROOT,<round>,<base64 of int32[classes]>.
    The root of class c is PE (c, c) of the square, and the class PE of lane c in column ACOLS[c] of the auxiliary
    layouts (logical coordinates). root_cmp.py compares this field with the model, class by class and round by round:
    the per-round table above follows one PE, this follows every lane."""
    import base64
    if nts < 1:
        return
    cls_ = np.arange(S, dtype=np.int64)
    ridx = (np.asarray(ACOLS, dtype=np.int64) if AUX else cls_) * S + cls_
    for r in range(nts):
        v = (lv[r][ridx].astype(np.int64) - t_start[ridx].astype(np.int64)).astype(np.int32)
        print(f"ROUNDS_ROOT,{r},{base64.b64encode(v.tobytes()).decode()}")


try:
    rounds_dump()
except Exception as ex:
    print(f"  rounds dump skipped: {type(ex).__name__}: {ex}")

io_bad = 0
kern_s = total.max() / 850e6
if MODES:
    _io_threads = dld_io._NT
    xb, yb = io.x_words * 4, io.y_words * 4
    print(f"\n  repeated solves: wall time per solve, min / median over {args.solves} reps (ms); on-chip TSC max "
          f"{kern_s*1e3:.3f} ms; host pack / unpack on {_io_threads} thread(s)")
    print(f"    x H2D {xb/1e6:.2f} MB for {io.x_useful*4e-6:.2f} MB of b, y D2H {yb/1e6:.2f} MB for "
          f"{io.y_useful*4e-6:.2f} MB of outputs (legacy: the whole device rectangle, {pl.MAX_X} + {pl.MAX_Y} words "
          f"on {n_dev:,} PEs)")
    print(f"    {'sequence':>9} {'pack':>15} {'I/O (x, solve, y)':>19} {'unpack rows':>15} {'unpack dev':>15} "
          f"{'complete rows':>17} {'complete dev':>17}")
    for tag, kind, KB in MODES:
        res = RES[tag]
        ir = np.array(res["rows"]) * 1e3
        tot_io, tot_all, tot_dev = ir[:, 1], ir[:, :3].sum(axis=1), ir[:, 0] + ir[:, 1] + ir[:, 3]
        mm = lambda v: f"{v.min():7.3f}/{np.median(v):7.3f}"                               # noqa: E731
        print(f"    {tag:>9} {mm(ir[:, 0])} {mm(tot_io):>19} {mm(ir[:, 2])} {mm(ir[:, 3])} {mm(tot_all):>17} "
              f"{mm(tot_dev):>17}")
        if res["bar"]:
            print(f"              barrier ms={[round(v*1e3, 2) for v in res['bar'][:12]]}  on-chip solve (TSC max, "
                  f"cycles)={res['tsc'][:12]}")
        if res["h16"][0]:
            print(f"              half-precision outputs equal f16(y_local on the PEs): {res['h16'][0] - res['h16'][1]} "
                  f"of {res['h16'][0]} solves checked")
            res["bad"] += res["h16"][1]
        io_bad += res["bad"]
        st_io = "PASS" if res["bad"] == 0 else "FAIL"
        legacy = kind == "legacy"
        print(f"RESULT_SOLVE,solver=dld,S={S},K={K},channels={CHANNELS},seq={tag},batch={KB},"
              f"barrier={int(kind == 'bar' or (legacy and args.barrier))},solves={len(ir) * KB},"
              f"x_MB={(pl.MAX_X * n_dev * 4 if legacy else xb)/1e6:.3f},"
              f"y_MB={(pl.MAX_Y * n_dev * 4 if legacy else yb)/1e6:.3f},x_useful_MB={io.x_useful*4e-6:.3f},"
              f"y_useful_MB={io.y_useful*4e-6:.3f},pack_ms={ir[:,0].min():.3f},io_min_ms={tot_io.min():.3f},"
              f"io_median_ms={np.median(tot_io):.3f},unpack_ms={ir[:,2].min():.3f},unpack_dev_ms={ir[:,3].min():.3f},"
              f"complete_min_ms={tot_all.min():.3f},complete_median_ms={np.median(tot_all):.3f},"
              f"complete_dev_min_ms={tot_dev.min():.3f},complete_dev_median_ms={np.median(tot_dev):.3f},"
              f"tsc_ms={kern_s*1e3:.3f},rep_tsc_min_ms={(min(res['tsc'])/850e3 if res['tsc'] else float('nan')):.3f},"
              f"rep_tsc_max_ms={(max(res['tsc'])/850e3 if res['tsc'] else float('nan')):.3f},"
              f"rep_cycles_min={(min(res['tsc']) if res['tsc'] else -1)},rep_cycles_max={(max(res['tsc']) if res['tsc'] else -1)},"
              f"rep_cycles_median={(int(np.median(res['tsc'])) if res['tsc'] else -1)},"
              f"y16_exact={('%d/%d' % (res['h16'][0] - res['h16'][1], res['h16'][0])) if res['h16'][0] else 'na'},"
              f"checked={st_io}")
        try:    # every trial: mean, variance and error bars need all reps; RESULT_SOLVE has min / median
            _cy = res["tsc"] if len(res["tsc"]) == len(ir) else [-1] * len(ir)
            _br = res["bar"] if len(res["bar"]) == len(ir) else [float("nan")] * len(ir)
            for _i in range(len(ir)):
                print(f"RESULT_SOLVE_TRIAL,seq={tag},batch={KB},rep={_i},pack_ms={ir[_i, 0]:.4f},io_ms={ir[_i, 1]:.4f},"
                      f"unpack_ms={ir[_i, 2]:.4f},unpack_dev_ms={ir[_i, 3]:.4f},complete_ms={tot_all[_i]:.4f},"
                      f"complete_dev_ms={tot_dev[_i]:.4f},cycles={int(_cy[_i])},barrier_ms={float(_br[_i]) * 1e3:.4f}")
        except Exception as _ex:
            print(f"  RESULT_SOLVE_TRIAL lines skipped: {type(_ex).__name__}: {_ex}")
    t0_, k0_, _b0 = MODES[0]
    r0_ = RES[t0_]
    io0 = np.array(r0_["rows"])[:, 1] * 1e3
    print(f"RESULT_TOTAL,solver=dld,S={S},K={K},channels={CHANNELS},first_s={first_s:.4f},seq={t0_},"
          f"per_solve_min_ms={io0.min():.3f},per_solve_median_ms={np.median(io0):.3f},"
          f"tsc_ms={kern_s*1e3:.3f},barrier={int(bool(r0_['bar']))},first_barrier_ms={first_bar*1e3:.3f},"
          f"rep_barrier_min_ms={(min(r0_['bar'])*1e3 if r0_['bar'] else 0):.3f},"
          f"rep_tsc_min_ms={(min(r0_['tsc'])/850e3 if r0_['tsc'] else float('nan')):.3f},"
          f"rep_tsc_max_ms={(max(r0_['tsc'])/850e3 if r0_['tsc'] else float('nan')):.3f}")

# ------------------------------------------------------------------------------- verify
status = "SKIPPED"
x_dev = gather_y(pl, y_first).astype(np.float64)
if ref is not None:
    ref, scale = ref[pl.y_sel], scale[pl.y_sel]
    err = np.abs(x_dev - ref) / np.maximum(1.0, scale)
    bad = int((err > args.rtol).sum())
    status = "PASS" if bad == 0 else "FAIL"
    rel = np.abs(x_dev - ref) / np.maximum(1.0, np.abs(ref))
    print(f"\n  verify: max err {err.max():.3e} (|x - ref| / max(1, scale)), max rel err {rel.max():.3e}, "
          f"entries > {args.rtol}: {bad} / {len(pl.y_sel)} output rows  -> {status}")
    if bad:
        for i in np.argsort(err)[-5:][::-1]:
            q = pl.y_sel[i]
            print(f"    row {q} (round {pl.rnd[q]}, class {pl.pi[q]}, chunk {pl.node_cidx[q]}, pos {pl.node_cpos[q]}): "
                  f"device {x_dev[i]:.7g} ref {ref[i]:.7g} scale {scale[i]:.4g}")
if emu is not None:
    xe = gather_y(pl, emu)
    neq = int((xe != gather_y(pl, y_first)).sum())
    print(f"  device vs host emulator: {neq} of {len(pl.y_sel)} entries differ bit for bit "
          f"(max |diff| {np.abs(xe.astype(np.float64) - x_dev).max():.3e})")
if rhs is not None:
    en, em, nb = grg_check(y_first, 0)
    rep_grg.insert(0, (0, en, em, nb))
    print(f"  verify vs pygrgl (first solve, rhs {rhs['labels'][0]}): max rel err nodes {en:.3e}, mutations {em:.3e}, "
          f"entries > {args.rtol}: {nb} / {K_full}")
    for ri, lab in enumerate(rhs["labels"]):
        rows = [v for v in rep_grg if v[0] == ri]
        if not rows:
            continue
        st = "PASS" if all(v[3] == 0 for v in rows) else "FAIL"
        status = "FAIL" if st == "FAIL" else status
        print(f"RESULT_GRG,solver=dld,S={S},K={K},rhs={lab},solves={len(rows)},nodes_max_rel={max(v[1] for v in rows):.3e},"
              f"muts_max_rel={max(v[2] for v in rows):.3e},mut_nodes={len(rhs['mut'])},status={st}")
if Q16:
    print(f"RESULT_IO16,solver=dld,S={S},K={K},x16={int(io.x16)},y16={int(io.y16)},y_bits={io.y_bits},"
          f"max_rel_vs_rounded_b={Q16['vs_rounded_b']:.3e},max_rel_vs_pygrgl={Q16['vs_pygrgl']:.3e},"
          f"entries_over_rtol_vs_pygrgl={Q16['over_rtol_vs_pygrgl']},rtol={args.rtol}")
if io_bad:
    print(f"  per-solve I/O: {io_bad} repeated solve(s) did not match -> FAIL")
    status = "FAIL"
if GO_BAD:
    status = "FAIL"
if PROF > 0:
    print(f"PROF_META,S={S},G={pl.G},CHUNK={pl.CHUNK},PROF={PROF},n_pe={len(prof_lines)}")
    for ln in prof_lines:
        print(ln)
print(f"RESULT,solver=dld,S={S},G={pl.G},K={K},nnz={sysd['nnz']},values={'f32' if pl.valued else 'binary'},"
      f"classes={pcfg['classes']},rounds={NRr},chunk={pl.CHUNK},max_nnz={pl.MAX_NNZ},max_slots={pl.MAX_SLOTS},"
      f"max_loc={pl.MAX_LOC},bytes_pe={bytes_per_pe(pl, TS)},cycles_max={int(total.max())},"
      f"cycles_mean={total.mean():.0f},status={status}")
print(f"\n  wall: plan {t1-t0:.1f}s buffers {t2-t1:.1f}s H2D {t_h1-t_h0:.1f}s kernel {tk1-tk0:.3f}s "
      f"total {time.perf_counter()-t0:.1f}s")
