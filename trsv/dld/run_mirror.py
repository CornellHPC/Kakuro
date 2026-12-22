#!/usr/bin/env cs_python
"""
run_mirror.py — the single-storage fused operator (compile_dld.py --mirror, kernel MIRROR) on the device: z = G D G^T w
with the graph stored once and DOWN run on UP's tables (dld_mirror.py).

Per application (w on the samples): H2D x_local, dld_solve (UP then the mirrored DOWN on every PE), D2H w_out (the
outputs at the samples' own homes, the x layout). The first application is checked against float64 G D G^T
(dld_pca.MirrorOp) and, with --emulate, bit for bit against the host emulator (dld_mirror.emulate_mirror).

Per-application I/O sequences (the I/O sequences of run_dld_test.py on this operator; --modes,
interleaved rep by rep so that drift hits all of them alike; every result is checked):
  legacy   the earlier driver: the whole S x S rectangle, MAX_X words, COL_MAJOR, every call blocking, the
           plan's pack_x / gather_out (host work timed)
  bar      DevIO arrays, blocking, the 1-word barrier from every PE before the launch: the kernel's cycles (TSC)
  nbr:1    one application at a time as an application calls it: pack (b on the samples -> x array), H2D + launch +
           D2H nonblocking, one wait, unpack into ascending sample order. Timed: pack, the calls, unpack
  opr:1    a caller that keeps its vector in the x array's layout (Lanczos-like, power iteration on the host): the
           y array of an application IS the x array of the next one (DevIO.operator_map: same layout), so between
           applications there is no host work at all. Timed: the calls
  plr:K    K independent applications queued (DevIO.solve_queued): solve k + 1 is packed while the link carries
           solve k, k is unpacked as soon as its D2H is in. Time per application = the window / K
  btr:K    (a build with --batch NB) K batches queued, each one H2D + dld_batch + one D2H for NB right-hand sides
           (DevIO.solve_batched; w_out's NB blocks follow x_local's). Time per application = window / (K * NB)
  itr:m    (--batch NB, m <= NB) m applications in ONE launch, each on the result of the one before (dld_iter:
           v_k = sigma (A v_{k-1} - theta v_{k-1}); the output of a sample is on the PE that reads its next input),
           the last result read back; itar:m reads all m. Each checked bit for bit against m single launches with
           the same host steps in float32. Time per application = window / m
DevIO for a mirror build (dld_io.py): ROW_MAJOR arrays, the x region = the w_out region = the PE columns with homes
(x_cols "auto": chr21 530 x 755 PEs x 1 word, against 755 x 755 before).
Right-hand sides: the first one times 1, 2, 0, 0.5, 4 in turn: every result must equal the first one's times the
factor, bit for bit (a power of two scales every float32 operation exactly), and the zero vector shows anything a
solve leaves behind.

    cs_python run_mirror.py --name out [--cmaddr ...] [--solves 6] [--modes legacy,bar,nbr:1,opr:1,plr:8] [--emulate]
    (--batch builds: --modes ...,btr:2,itr:8,itar:4)
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE)); sys.path.insert(0, _HERE)
from dld_plan import build_buffers, describe, device_params, pack_x, table_bits     # noqa: E402
from compile_dld import make_plan                                        # noqa: E402
from dld_io import DevIO                                                 # noqa: E402
import dld_io                                                            # noqa: E402
import dld_pca as dp                                                     # noqa: E402
import dld_mirror as dm                                                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--cmaddr", default=None)
ap.add_argument("--solves", type=int, default=3, help="repetitions of every sequence")
ap.add_argument("--modes", default=None,
                help="sequences (see the docstring): legacy, bar, nbr:1, opr:1, plr:K, btr:K, itr:m, itar:m (default "
                     "legacy,bar,nbr:1,opr:1,plr:8, plus btr:2,itr:8,itar:4 on a --batch build)")
ap.add_argument("--emulate", action="store_true", help="bit for bit against the host emulator (small systems)")
ap.add_argument("--seed", type=int, default=5)
ap.add_argument("--prof-save", action="store_true", help="a --prof build: save the whole grid's event log of the "
                "first application (UP and DOWN halves, phase markers) as prof_mirror.npz (prof_cp.py)")
ap.add_argument("--no-barrier", action="store_true", help="the first (checked) application without the 1-word "
                "barrier between the H2D and the launch")
args = ap.parse_args()
sys.stdout.reconfigure(line_buffering=True)
f32 = np.float32

with open("artifact_path.json", encoding="utf-8") as f:
    cfg = json.load(f)
with open(f"{args.name}/out.json", encoding="utf-8") as f:
    cparams = json.load(f)["params"]
mcfg, pcfg = dict(cfg["matrix"]), dict(cfg["plan"])
for k in ("file", "cutoffs", "outputs", "fused_scale"):
    if mcfg.get(k) and str(mcfg[k]).endswith((".npy", ".npz")) and not os.path.exists(mcfg[k]):
        mcfg[k] = os.path.basename(mcfg[k])
S = int(cparams["S"])
assert int(cparams.get("MIRROR", 0)) == 1, "run_mirror.py: a compile_dld.py --mirror build"
n_pes = S * S
_m = re.search(r"--channels[= ](\d+)", cfg.get("cslc_args", ""))
CHANNELS = int(cfg.get("channels") or (_m.group(1) if _m else 1))
print("=" * 64)
print(" fused operator, graph stored once (MIRROR) — WSE-3")
print("=" * 64)
print(f"  cslc: {cfg.get('cslc_args', '?')}")
t0 = time.perf_counter()
sysd, pl, _ts = make_plan(mcfg, pcfg)
print(describe(pl))
dpar = device_params(pl, int(cparams["MAX_TS"]))
for k, v in dpar.items():
    assert int(cparams.get(k)) == int(v), f"compile-time {k}={cparams.get(k)} != plan {v}"
K = pl.K
src = np.flatnonzero(np.diff(sysd["N"].indptr) == 0)
mut = np.asarray(pl.y_sel, dtype=np.int64)
op = dp.MirrorOp(sysd["N"], sysd["height"], src, mut, pl.mirror_D)
rng = np.random.default_rng(args.seed)
b0 = np.zeros(K, dtype=f32)
b0[src] = rng.random(len(src)).astype(f32)
bufs = build_buffers(pl, b0)
dv = getattr(pl, "mval_home", None)
io = DevIO(pl, channels=CHANNELS)
assert io.mirror and io.y_sym == "w_out"
_native = os.environ.get("DLD_NO_NATIVE") != "1" and dld_io.load_native()
print(f"  plan + buffers + float64 operator: {time.perf_counter() - t0:.1f} s; samples {len(src):,}, mutation rows "
      f"{len(mut):,}, MAX_X {pl.MAX_X}, MAX_Y {pl.MAX_Y}, MVAL {int(cparams.get('MVAL', 0))}, channels {CHANNELS}")
print(io.describe())
print(f"  host gather: {'io_native.so' if _native else 'numpy (no io_native.so staged)'}")
# the samples in DevIO's order (x_rows) and in ascending order (the outputs of unpack_y_nat)
xr_ = np.asarray(io.x_rows, dtype=np.int64)
assert np.array_equal(np.sort(xr_), src), "DevIO's inputs are the samples"
nat_ = np.asarray(io.y_rows_nat, dtype=np.int64)

runner = SdkRuntime(args.name, cmaddr=args.cmaddr, suppress_simfab_trace=True)
runner.load()
runner.run()
MD32 = MemcpyDataType.MEMCPY_32BIT
COL = MemcpyOrder.COL_MAJOR
mkw = dict(streaming=False, order=getattr(MemcpyOrder, io.memcpy_order), data_type=MD32)
io.check_mkw(mkw)
t_up = time.perf_counter()
for name_, (flat_, L_) in bufs.items():
    # RP16 / PT16: the 16-bit tables are written with a 16-bit memcpy (as run_pca.py / run_dld_test.py do)
    dt_ = MemcpyDataType.MEMCPY_16BIT if table_bits(name_, cparams) == 16 else MD32
    runner.memcpy_h2d(runner.get_id(name_), flat_, 0, 0, S, S, L_, streaming=False, order=COL, data_type=dt_,
                      nonblock=False)
if cfg.get("init"):
    runner.launch("dld_init", nonblock=False)
print(f"  tables to the wafer: {time.perf_counter() - t_up:.2f} s (once)")
x_id, w_id, t_id = runner.get_id("x_local"), runner.get_id("w_out"), runner.get_id("time_buf")

NR_, MAX_TS_ = int(cparams["NR"]), int(cparams["MAX_TS"])
TBW = 3 * (2 + MAX_TS_)
_bar = np.zeros(n_pes, dtype=f32)


def total_cycles():
    """(launch total, UP part) = max over PEs of (end - start) and of (last UP round stamp - start): every PE stamps
    the end of each of its UP rounds (slots 2 ..), so slot 2 + NR - 1 is where its UP half ended and DOWN began"""
    tb = np.zeros(TBW * n_pes, dtype=np.uint32)
    runner.memcpy_d2h(tb, t_id, 0, 0, S, S, TBW, streaming=False, order=COL, data_type=MD32, nonblock=False)
    w = tb.reshape(TBW, n_pes).astype(np.int64) & 0xFFFF
    st = [w[3 * k] + (w[3 * k + 1] << 16) + (w[3 * k + 2] << 32) for k in range(2 + MAX_TS_)]
    tot = int((st[1] - st[0]).max())
    up = int((st[2 + NR_ - 1] - st[0]).max()) if NR_ <= MAX_TS_ else -1
    return tot, up


def barrier():
    """1 word from every PE: a blocking H2D returns before its data has landed on every PE"""
    runner.memcpy_d2h(_bar, x_id, 0, 0, S, S, 1, streaming=False, order=COL, data_type=MD32, nonblock=False)


def legacy_apply(b):
    """the earlier driver: whole rectangle, MAX_X words, COL_MAJOR, blocking; outputs in x_rows order"""
    runner.memcpy_h2d(x_id, pack_x(pl, b), 0, 0, S, S, pl.MAX_X, streaming=False, order=COL, data_type=MD32,
                      nonblock=False)
    runner.launch("dld_solve", nonblock=False)
    wb = np.zeros(pl.MAX_X * n_pes, dtype=f32)
    runner.memcpy_d2h(wb, w_id, 0, 0, S, S, pl.MAX_X, streaming=False, order=COL, data_type=MD32, nonblock=False)
    return dm.gather_out(pl, wb.reshape(pl.MAX_X, n_pes), xr_)


# ---------------- the first application: float64, the emulator, legacy path = DevIO path ----------------
ok = True
b = np.zeros(K, dtype=f32)
b[src] = rng.standard_normal(len(src)).astype(f32)
xa = io.new_x()
io.pack_x(b[xr_], xa)
runner.memcpy_h2d(x_id, xa, *io.xr, io.xL, nonblock=False, **mkw)
if not args.no_barrier:
    barrier()
runner.launch("dld_solve", nonblock=False)
ya = io.new_y()
for h_ in io.d2h_y(runner, ya, w_id, mkw, nonblock=False):
    pass
cyc, cyc_up = total_cycles()
if args.prof_save and int(cparams.get("PROF", 0)) > 0:
    import prof_cp
    PROF_, PROFW_ = int(cparams["PROF"]), int(cparams.get("PROFW", 2))
    pbf_, n_ev_, done_ = prof_cp.read_device_log(runner, 0, 0, S, S, PROF_, PROFW_, COL, MD32)
    tb_ = np.zeros(TBW * n_pes, dtype=np.uint32)
    runner.memcpy_d2h(tb_, t_id, 0, 0, S, S, TBW, streaming=False, order=COL, data_type=MD32, nonblock=False)
    prof_cp.save_log("prof_mirror.npz", pbf_, np.ascontiguousarray(tb_.reshape(TBW, n_pes)[[0, 1, 3, 4]]), S, pl.G,
                     PROF_, bufs["len_row"][0].reshape(-1, n_pes), bufs["len_col"][0].reshape(-1, n_pes),
                     PROFW=PROFW_, kind="mirror", n_ev=n_ev_, complete=done_, launch_total=cyc, up_cycles=cyc_up,
                     time_buf=tb_.reshape(TBW, n_pes), mirror=1)
    print(f"PROFSTEP_LOG,file=prof_mirror.npz,entries_max={int(n_ev_.max())},PROF={PROF_},words={PROFW_},"
          f"no_end_marker={int((~done_).sum())},full={int((n_ev_ >= PROF_).sum())}")
    del pbf_, tb_
z_nat = io.unpack_y_nat(ya)                       # ascending sample order
got = z_nat.astype(np.float64)
ref_x = op(b[src].astype(np.float64))             # MirrorOp: on the samples in ascending order (= src)
err = float(np.abs(got - ref_x).max() / max(1e-30, np.abs(ref_x).max()))
line = (f"MIRROR_SOLVE,solve=0,cycles={cyc},up_cycles={cyc_up},down_cycles={cyc - cyc_up if cyc_up >= 0 else -1},"
        f"max_rel_err={err:.2e}")
good = err < 1e-5
z_leg = legacy_apply(b)                           # the same input through the old path: the same bits
same_leg = bool(np.array_equal(z_leg.view(np.uint32), io.unpack_y(ya).view(np.uint32)))
line += f",legacy_path_equal={int(same_leg)}"
good &= same_leg
if args.emulate:
    bb = dict(bufs)
    bb["x_local"] = (pack_x(pl, b), pl.MAX_X)
    out_e, _ = dm.emulate_mirror(pl, bb, dv)
    ge = dm.gather_out(pl, out_e, nat_)
    nd = int((ge.view(np.uint32) != z_nat.view(np.uint32)).sum())
    line += f",emulator_bit_diffs={nd}"
    good &= nd == 0
print(line + f",{'PASS' if good else 'FAIL'}")
ok &= good

# ---------------- per-application sequences ----------------
FACT = [1.0, 2.0, 0.0, 0.5, 4.0]
bsrc = [(b[xr_] * f32(fc)).astype(f32) for fc in FACT]                     # x_rows order
want_nat = [(z_nat * f32(fc)).astype(f32) for fc in FACT]                  # ascending sample order
want_x = [(io.unpack_y(ya) * f32(fc)).astype(f32) for fc in FACT]          # x_rows order
NBAT = int(cparams.get("NB", 1))
if args.modes is None:
    args.modes = "legacy,bar,nbr:1,opr:1,plr:8" + (f",btr:2,itr:{min(8, NBAT)},itar:{min(4, NBAT)}" if NBAT > 1 else "")
MODES = []
for tok in args.modes.split(","):
    tok = tok.strip()
    if not tok:
        continue
    kind, _, kb = tok.partition(":")
    assert kind in ("legacy", "bar", "nbr", "opr", "plr", "btr", "itr", "itar"), f"--modes: unknown sequence '{tok}'"
    kb = int(kb) if kb else 1
    assert kb == 1 or kind in ("plr", "btr", "itr", "itar"), "only plr, btr, itr and itar take a count"
    assert kind not in ("btr", "itr", "itar") or NBAT > 1, f"{tok}: a build with --batch (dld_batch / dld_iter)"
    assert kind not in ("itr", "itar") or kb <= NBAT, f"{tok}: m <= the build's --batch {NBAT}"
    MODES.append((kind + (str(kb) if kind in ("nbr", "opr", "plr", "btr", "itr", "itar") else ""), kind, kb))
KMAX = max([kb for _t, k_, kb in MODES if k_ in ("plr", "nbr", "opr")] + [1])
BTK = max([kb for _t, k_, kb in MODES if k_ == "btr"] + [0])
xbat = [io.new_xb() for _ in range(BTK)] if BTK else []
ybat = [io.new_yb() for _ in range(BTK)] if BTK else []
bouts = [np.zeros(len(xr_), dtype=f32) for _ in range(BTK * NBAT)] if BTK else []
MIT = max([kb for _t, k_, kb in MODES if k_ in ("itr", "itar")] + [0])
SIG = THE = None
it_refs = []
if MIT:
    # sigma from a power iteration of single launches (the first step alone underestimates the growth: 16
    # applications overflowed f32 on the two-copy operator), theta = lambda / 8; then the reference chain from the
    # first right-hand side: m single launches with the kernel's three float32 steps on the host
    def single(xarr):
        runner.memcpy_h2d(x_id, xarr, *io.xr, io.xL, nonblock=False, **mkw)
        runner.launch("dld_solve", nonblock=False)
        y_ = io.new_y()
        for h_ in io.d2h_y(runner, y_, w_id, mkw, nonblock=False):
            pass
        return y_
    v_ = io.new_x()
    io.pack_x(b[xr_], v_)
    lam = 1.0
    for _ in range(10):
        y_ = single(v_)
        lam = float(np.linalg.norm(y_.astype(np.float64)) / max(1e-30, np.linalg.norm(v_.astype(np.float64))))
        v_ = (y_ / f32(np.linalg.norm(y_.astype(np.float64)))).astype(f32)
    SIG, THE = f32(1.0 / lam), f32(lam / 8.0)
    v_ = io.new_x()
    io.pack_x(b[xr_], v_)
    for _k in range(MIT):
        y_ = single(v_)
        t_ = (THE * v_).astype(f32)
        u_ = (y_ - t_).astype(f32)
        v_ = (SIG * u_).astype(f32)
        it_refs.append(v_.copy())
    print(f"  dld_iter: sigma {float(SIG):.6e} (1 / {lam:.6e} from 10 power steps), theta {float(THE):.6e}; reference "
          f"chain of {MIT} single launches: |v_{MIT}| / |v_0| = "
          f"{float(np.linalg.norm(v_.astype(np.float64)) / max(1e-30, np.linalg.norm(b[xr_].astype(np.float64)))):.3e}")
    yit = {(k_, kb): (io.new_yi(kb) if k_ == "itar" else io.new_y()) for _t, k_, kb in MODES if k_ in ("itr", "itar")}
xdev = [io.new_x() for _ in range(KMAX)]
ydev = [io.new_y() for _ in range(KMAX)]
outs = [np.zeros(len(xr_), dtype=f32) for _ in range(KMAX)]
for a_ in xdev + ydev + outs:                         # touch every page once (first-run page faults)
    a_.fill(1.0)
    a_.fill(0.0)
xop = io.new_x()
io.operator_map(xr_)                                  # mirror: the output of sample j is sample j's (same layout)
print(f"  sequences {[t for t, _k, _b in MODES]}, {args.solves} reps each (interleaved); the y array is the next x "
      f"array: {io.same_layout}")
RES = {t: dict(kind=k, K=kb, rows=[], bad=0, tsc=[]) for t, k, kb in MODES}
for r in range(args.solves):
    for tag, kind, kb in MODES:
        res = RES[tag]
        ids = [(r * kb + j) % len(FACT) for j in range(kb)]
        if kind == "legacy":
            # pack in the plan's layout (whole rectangle), the three blocking calls, gather (all timed)
            bf = np.zeros(K, dtype=f32)
            bf[xr_] = bsrc[ids[0]]
            ta = time.perf_counter()
            z = legacy_apply(bf)
            tb_ = time.perf_counter()
            res["rows"].append((0.0, tb_ - ta, 0.0))
            res["bad"] += int(not np.array_equal(z, want_x[ids[0]]))
        elif kind == "bar":
            ta = time.perf_counter()
            io.pack_x(bsrc[ids[0]], xdev[0])
            tb_ = time.perf_counter()
            runner.memcpy_h2d(x_id, xdev[0], *io.xr, io.xL, nonblock=False, **mkw)
            barrier()
            runner.launch("dld_solve", nonblock=False)
            for h_ in io.d2h_y(runner, ydev[0], w_id, mkw, nonblock=False):
                pass
            tc = time.perf_counter()
            io.unpack_y_nat(ydev[0], outs[0])
            td = time.perf_counter()
            res["rows"].append((tb_ - ta, tc - tb_, td - tc))
            res["tsc"].append(total_cycles()[0])
            res["bad"] += int(not np.array_equal(outs[0], want_nat[ids[0]]))
        elif kind == "nbr":
            ta = time.perf_counter()
            io.pack_x(bsrc[ids[0]], xdev[0])
            tb_ = time.perf_counter()
            hs = [runner.memcpy_h2d(x_id, xdev[0], *io.xr, io.xL, nonblock=True, **mkw)]
            runner.launch("dld_solve", nonblock=True)
            hs.extend(io.d2h_y(runner, ydev[0], w_id, mkw, True))
            for h_ in hs:
                runner.task_wait(h_)
            tc = time.perf_counter()
            io.unpack_y_nat(ydev[0], outs[0])
            td = time.perf_counter()
            res["rows"].append((tb_ - ta, tc - tb_, td - tc))
            res["bad"] += int(not np.array_equal(outs[0], want_nat[ids[0]]))
        elif kind == "opr":
            # the caller's vector is in the x array's layout already (packed here, not timed); timed: the calls.
            # Its next input is this y array as it is (same layout): no host pass
            io.pack_x(bsrc[ids[0]], xop)
            tb_ = time.perf_counter()
            hs = [runner.memcpy_h2d(x_id, xop, *io.xr, io.xL, nonblock=True, **mkw)]
            runner.launch("dld_solve", nonblock=True)
            hs.extend(io.d2h_y(runner, ydev[0], w_id, mkw, True))
            for h_ in hs:
                runner.task_wait(h_)
            tc = time.perf_counter()
            res["rows"].append((0.0, tc - tb_, 0.0))
            xe = io.new_x()
            io.pack_x(want_x[ids[0]], xe)                 # the next input the slow way (unpack + pack) = the y array
            res["bad"] += int(not np.array_equal(xe, ydev[0]))
        elif kind == "btr":                               # K batches of NB right-hand sides, all queued
            nr_ = kb * NBAT
            ids = [(r * nr_ + j) % len(FACT) for j in range(nr_)]
            ta = time.perf_counter()
            io.solve_batched(runner, x_id, w_id, [bsrc[i] for i in ids], bouts[:nr_], xbat[:kb], ybat[:kb], mkw,
                             order="nat")
            tb_ = time.perf_counter()
            res["rows"].append((0.0, (tb_ - ta) / nr_, 0.0))
            res["bad"] += sum(int(not np.array_equal(bouts[j], want_nat[i])) for j, i in enumerate(ids))
        elif kind in ("itr", "itar"):                     # m applications in one launch (dld_iter)
            fc = f32(FACT[ids[0]])
            io.pack_x(bsrc[ids[0]], xop)                  # v_0 (packed, not timed)
            yb_ = yit[(kind, kb)]
            tb_ = time.perf_counter()
            io.apply_iter(runner, x_id, w_id, xop, yb_, kb, mkw, sigma=SIG, theta=THE)
            tc = time.perf_counter()
            res["rows"].append((0.0, (tc - tb_) / kb, 0.0))
            if kind == "itr":
                res["bad"] += int(not np.array_equal(yb_, (it_refs[kb - 1] * fc).astype(f32)))
            else:
                h_, w_ = io.yr[3], io.yr[2]
                blk = yb_.reshape(h_, w_, kb, io.yL)      # block j = v_{m - j}
                for j in range(kb):
                    res["bad"] += int(not np.array_equal(blk[:, :, j, :],
                                                         (it_refs[kb - 1 - j] * fc).astype(f32).reshape(h_, w_, io.yL)))
        else:                                             # plr:K
            ta = time.perf_counter()
            io.solve_queued(runner, x_id, w_id, [bsrc[i] for i in ids], outs[:kb], xdev[:kb], ydev[:kb], mkw,
                            order="nat")
            tb_ = time.perf_counter()
            res["rows"].append((0.0, (tb_ - ta) / kb, 0.0))
            res["bad"] += sum(int(not np.array_equal(outs[j], want_nat[i])) for j, i in enumerate(ids))
x_mb, y_mb = io.x_words * 4e-6, io.y_words * 4e-6
for tag, kind, kb in MODES:
    res = RES[tag]
    ir = np.asarray(res["rows"], dtype=np.float64) * 1e3
    tot_io = ir[:, 1]
    tot_all = ir.sum(axis=1)
    leg = kind == "legacy"
    st_ = "PASS" if res["bad"] == 0 else "FAIL"
    ok &= res["bad"] == 0
    cy = res["tsc"]
    print(f"RESULT_MIRROR_IO,S={S},K={K},channels={CHANNELS},seq={tag},batch={kb},barrier={int(kind == 'bar')},"
          f"solves={len(ir) * kb * (NBAT if kind == 'btr' else 1)},x_MB={(pl.MAX_X * n_pes * 4e-6 if leg else x_mb):.3f},"
          f"y_MB={(pl.MAX_X * n_pes * 4e-6 if leg else y_mb):.3f},useful_MB={io.x_useful * 4e-6:.3f},"
          f"pack_ms={ir[:, 0].min():.3f},io_min_ms={tot_io.min():.3f},io_median_ms={np.median(tot_io):.3f},"
          f"unpack_ms={ir[:, 2].min():.3f},complete_min_ms={tot_all.min():.3f},"
          f"complete_median_ms={np.median(tot_all):.3f},"
          f"rep_cycles_min={min(cy) if cy else -1},rep_cycles_median={int(np.median(cy)) if cy else -1},"
          f"checked={st_}")
    try:    # every trial: mean, variance and error bars need all reps
        _cy = cy if len(cy) == len(ir) else [-1] * len(ir)
        for _i in range(len(ir)):
            print(f"RESULT_MIRROR_TRIAL,seq={tag},batch={kb},rep={_i},pack_ms={ir[_i, 0]:.4f},io_ms={ir[_i, 1]:.4f},"
                  f"unpack_ms={ir[_i, 2]:.4f},complete_ms={tot_all[_i]:.4f},cycles={int(_cy[_i])}")
    except Exception as _ex:
        print(f"  RESULT_MIRROR_TRIAL lines skipped: {type(_ex).__name__}: {_ex}")
print(f"RESULT_MIRROR,S={S},K={K},samples={len(src)},solves={args.solves},{'PASS' if ok else 'FAIL'}")
runner.stop()
