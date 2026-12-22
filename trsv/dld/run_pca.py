#!/usr/bin/env cs_python
"""
run_pca.py — PCA on the wafer with the DLD solver (kernel NPC > 0: compile_dld.py --fused --same-homes --pca NPC).
The port of an earlier on-wafer PCA prototype (power iteration with
the batched projection = demean + deflation + normalization in one all-reduce) onto the current SpTRSV kernel:
the operator K = G^T D G is ONE solve of the fused 2K system (placement, rounds UP then DOWN, the fused rung, same
homes), and the projection runs on the solve's own routes (pe_program.csl, dld_pca).

Per component j (nothing but scalars and the found components cross the link; the mean never leaves the wafer):
  H2D a random start vector            (the host's only input; demeaned on the wafer)
  pca_project(j)                       x <- normalize(Q x): out of the ones vector and the j stored components
  dld_pca(m, j), repeated              m steps per launch; the per-step Rayleigh quotients from one PE column
                                       (pca_hist; a 1 x 1 read between launches ends both simulators)
  pca_store(j)                         the component stays on the wafer for the next deflations
  D2H x                                the component (the result of the PCA)

Checks: --check runs single steps against float64 elementwise first (pca_project and dld_pca with nf = 0 and 2
synthetic stored components; with --emulate also the solve bit for bit against the host emulator); every component
against the float64 reference (--ref, from dld_pca.py ref; or dense here for small systems): eigenvalue, cosine,
residual || P K P v - lambda v || / lambda, and the share of v in the span of the reference vectors (all, and j-2 .. j+2).
The verdict checks eigenvalues and residuals. Exported components must also be centered and orthonormal.
kx_gate= is the prototype's gate (also cos > 0.999). Lines as the prototype's:
PCARES_PC, PCARES_TIME, PCARES_STEPS, then RESULT_PCA. PCARES_STEPS stage rows are each a maximum over PEs (their
sum is the like-for-like figure to the prototype's TOTAL); "launch total" is the maximum over PEs of the whole launch.

    cs_python run_pca.py --name out [--cmaddr ...] --npc 10 --m 8 --tol 1e-6 --check --ref ref.npz
"""
import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time

import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE)); sys.path.insert(0, _HERE)
from dld_plan import build_buffers, describe, device_params, emulate, pack_x, table_bits      # noqa: E402
from compile_dld import make_plan                                         # noqa: E402
from dld_io import DevIO                                                  # noqa: E402
import dld_io                                                             # noqa: E402
import dld_pca as dp                                                      # noqa: E402
import dld_mirror as dmr                                                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--cmaddr", default=None)
ap.add_argument("--npc", type=int, default=10, help="components to find (at most the kernel's NPC)")
ap.add_argument("--iters", type=int, default=400, help="most power-iteration steps per component")
ap.add_argument("--m", type=int, default=8, help="steps per launch (1..64)")
ap.add_argument("--tol", type=float, default=1e-6, help="stop: relative change of the Rayleigh quotient in one step")
ap.add_argument("--seed", type=int, default=2024)
ap.add_argument("--lanczos-seed", type=int, help="use this same starting vector for every Lanczos call and its replay")
ap.add_argument("--ref", default=None, help="float64 reference (dld_pca.py ref --build ...): lam, vec, x_rows")
ap.add_argument("--check", action="store_true", help="single steps against float64 first (elementwise)")
ap.add_argument("--emulate", action="store_true", help="with --check: the solve bit for bit against the emulator")
ap.add_argument("--time-iters", type=int, default=0, help="timing after the PCA: this many steps with nf = npc, as "
                "launches of m steps and as launches of 1 step (the prototype's PCARES_TIME), drained")
ap.add_argument("--fp64-operator", choices=("auto", "scipy"), default="auto")
ap.add_argument("--no-resid", action="store_true", help="skip the float64 residual per component")
ap.add_argument("--resid-runs", choices=("all", "last"), default="all",
                help="last: the float64 residuals (one float64 operator application per component, on the worker, "
                     "while the job holds the wafer) only for the last power run and the last Lanczos run; the "
                     "earlier runs keep the checks against --ref. For several runs from fresh starts on a large graph")
ap.add_argument("--residual-backend", choices=("fp64", "device", "both"), default="fp64",
                help="check residuals with the FP64 host operator, the loaded FP32 fabric, or both on the same vectors")
ap.add_argument("--prof-steps", default=None, help="after everything else: single-step launches 'op,pca:NF,lz:J0,...' "
                "(the operator alone, one power-iteration step with NF stored components, one Lanczos step on a basis of J0), each from "
                "the aligned start of a --align build. Prints the step's cycles (PROFSTEP lines) and, on a --prof "
                "build, saves the whole grid's event log of the step: prof_pca_NF.npz / prof_lz_J0.npz (prof_cp.py)")
ap.add_argument("--probe", default=None, help="debug: launches 'sK,pK,dM:K,...' (store K synthetic components, "
                "project with nf = K, M steps with nf = K), each followed by a read of every PE's x and a float64 check")
ap.add_argument("--lanczos", default=None, help="Lanczos runs 'mmax:tol:steps_per_launch,...' (e.g. '190:1e-6:16'):"
                " dld_lanczos until the Ritz residual estimates of the top --npc are <= tol, Ritz vectors on the wafer "
                "(lz_ritz); mmax < the build's NPC. With --runs none: Lanczos only. A 4th field 's' ('190:1e-6:32:s') "
                "reads the Ritz vectors serially (one batch at a time, blocking, 8 words per PE from the "
                "whole S x S rectangle): an A/B of the read in the same job")
ap.add_argument("--lz-gate", type=float, default=1e-5, help="Lanczos verdict: eigenvalue and residual within this")
ap.add_argument("--runs", default=None, help="several PCA settings in one job, 'iters:tol,...' (e.g. '50:1e-4,3000:1e-6':"
                " the prototype's defaults, then converged); overrides --iters / --tol")
ap.add_argument("--output", help="write the last converged, checked result as an NPZ (lam, vec, x_rows, run)")
ap.add_argument("--skip-replay", action="store_true", help="skip the separate cycle-profiling replay after each Lanczos run")
ap.add_argument("--orth", default=None, help="after the runs: loss of orthogonality of the Krylov basis ON THE WAFER, "
                "'2p:M,1p:M' (M steps without a stop, then the basis read back from pcs; ORTH_* lines). 2p = "
                "dld_lanczos, the kernel's two projections per step; 1p = one projection per step against every "
                "stored vector, norm by Pythagoras (the kernel's power step used as the Lanczos step: dld_pca(1, j) + "
                "pca_store(j) from the host)")
ap.add_argument("--orth-seed", type=int, default=77, help="--orth: the start vector (the same for every mode)")
args = ap.parse_args()
if args.no_resid and args.residual_backend != "fp64":
    ap.error("the selected residual backend requires residual checks")
if args.output and (args.no_resid or args.probe or (args.runs == "none" and not args.lanczos)):
    ap.error("--output requires a PCA run with residual checks")
sys.stdout.reconfigure(line_buffering=True)
f32 = np.float32

with open("artifact_path.json", encoding="utf-8") as f:
    cfg = json.load(f)
with open(f"{args.name}/out.json", encoding="utf-8") as f:
    cparams = json.load(f)["params"]
mcfg, pcfg = dict(cfg["matrix"]), dict(cfg["plan"])
for k in ("file", "cutoffs", "outputs", "fused_scale"):
    if mcfg.get(k) and str(mcfg[k]).endswith((".npy", ".npz")) and not os.path.exists(mcfg[k]):
        mcfg[k] = os.path.basename(mcfg[k])          # staged into the cwd on the appliance
S = int(cparams["S"])
NPC = int(cparams.get("NPC", 0))
assert NPC > 0, "run_pca.py: a build with compile_dld.py --pca NPC"
assert int(cparams.get("GA", 0)) == 0, "run_pca.py: the square kernel"
n_pes = S * S
_m = re.search(r"--channels[= ](\d+)", cfg.get("cslc_args", ""))
CHANNELS = int(cfg.get("channels") or (_m.group(1) if _m else 1))
NPCR = min(int(args.npc), NPC)
if args.output and not 1 <= args.npc <= NPC:
    ap.error(f"--output requested {args.npc} components but the build supports 1..{NPC}")
M = max(1, min(int(args.m), 32))
print("=" * 64)
print(" PCA on the wafer (DLD fused operator, same homes) — WSE-3")
print("=" * 64)
print(f"  settings: S={S} G={pcfg['G']} CHUNK={pcfg['chunk']} NPC={NPC} components={NPCR} steps/launch={M} "
      f"tol={args.tol} iters<={args.iters} channels={CHANNELS} classes={pcfg['classes']}")
print(f"  cslc: {cfg.get('cslc_args', '?')}")
t0 = time.perf_counter()
sysd, pl, _ts = make_plan(mcfg, pcfg)
print(describe(pl))
if int(cparams.get("MIRROR", 0)) == 1 and int(cparams.get("MVAL", 0)) == 1 and getattr(pl, "mval_home", None) is None:
    # A --mirror build takes D as a table at run time (m_val, D at the y homes; the plan and the ELFs do
    # not depend on its values), so a build made with weights also runs D = I (artifact_path.json: fused_scale null):
    # the table of ones. The kernel is the weighted one (one multiply per mutation row, as for any D).
    pl.mval_home = np.ones((pl.MAX_Y, pl.n_pes), dtype=np.float32)
    pl.mval = True
    print("  weights: D = I on a build with the m_val table (MVAL = 1): a table of ones")
dpar = device_params(pl, int(cparams["MAX_TS"]))
for k, v in dpar.items():
    cv = cparams.get(k)
    assert cv is not None and int(cv) == int(v), f"compile-time {k}={cv} != plan {v}"
K = pl.K
io = DevIO(pl, channels=CHANNELS, prepare_output_orders=False)
_native = os.environ.get("DLD_NO_NATIVE") != "1" and dld_io.load_native()
print(f"  host gather: {'io_native.so' if _native else 'numpy (no io_native.so staged)'}")
MIRROR = int(cparams.get("MIRROR", 0)) == 1
if MIRROR:
    # the graph stored once (compile_dld.py --mirror): a sample's output is word k of w_out on its input's PE, so the
    # output region IS the x region (balanced x homes, one sample per PE)
    assert io.xL == pl.MAX_X, "mirror PCA: the x region carries MAX_X words per PE"
    xr, outr = np.asarray(io.x_rows, dtype=np.int64), None
    n = len(xr)
    print(f"  mirror (graph stored once): {n:,} samples, {pl.MAX_X} per PE at most; outputs (w_out) in the x region "
          f"{io.xr} ({io.memcpy_order}); weights: {mcfg.get('fused_scale')}")
else:
    assert io.paired and io.xr == io.yr and io.xL == io.yL == pl.MAX_X == pl.MAX_Y, "a --same-homes build"
    xr, outr = dp.check_paired(pl, io)
    n = len(xr)
    print(f"  same homes: {n:,} samples, {int(dp.own_words(pl).max())} per PE at most; x region = y region {io.xr} "
          f"({io.memcpy_order}); weights: {mcfg.get('fused_scale')}")
op = None
if args.residual_backend != "device" or args.check or args.probe or (not args.ref and n <= 3000):
    if MIRROR:
        op = dp.make_mirror_op(sysd["N"], sysd["height"], xr, np.asarray(pl.y_sel, dtype=np.int64),
                               pl.mirror_D, args.fp64_operator)
    else:
        op = dp.FusedOp(sysd["N"], sysd["height"], xr)
    print(f"PCA_FP64_OPERATOR {type(op).__name__}", flush=True)
del sysd
bufs = build_buffers(pl, None, consume=True)
bufs["x_local"] = (np.zeros(pl.MAX_X * pl.n_pes, dtype=f32), pl.MAX_X)
setup_stages = "plan + buffers + float64 operator" if op is not None else "plan + buffers"
print(f"  {setup_stages}: {time.perf_counter() - t0:.1f} s")

ref = None
if args.ref:
    r_ = np.load(args.ref)
    rr_ = np.asarray(r_["x_rows"], dtype=np.int64)
    vec_ = np.asarray(r_["vec"])
    if not (len(rr_) == len(xr) and (rr_ == xr).all()):
        # the same samples in another order (e.g. a reference made for a --same-homes build used by a --mirror one)
        assert len(rr_) == len(xr) and np.array_equal(np.sort(rr_), np.sort(xr)), "--ref: other samples"
        at_ = np.full(int(max(rr_.max(), xr.max())) + 1, -1, dtype=np.int64)
        at_[rr_] = np.arange(len(rr_))
        vec_ = vec_[at_[xr]]
        print("  reference: sample order mapped to this build's")
    ref = dict(lam=np.asarray(r_["lam"]), vec=vec_)
    print(f"  reference {args.ref}: {len(ref['lam'])} eigenpairs, lambda {ref['lam'][0]:.6e} .. {ref['lam'][-1]:.6e}")
elif n <= 3000:
    Md = np.column_stack([op(e) for e in np.eye(n)])
    J = np.eye(n) - 1.0 / n
    lam_, vec_ = np.linalg.eigh(J @ Md @ J)
    o_ = np.argsort(lam_)[::-1]
    ref = dict(lam=lam_[o_], vec=vec_[:, o_])
    print(f"  reference: dense float64 eigh of P K P ({n} samples)")

_rt_kw = {}
if not args.cmaddr and os.environ.get("DLD_SIM_MSG"):
    _rt_kw["msg_level"] = os.environ["DLD_SIM_MSG"]          # e.g. DEBUG: the runtime's and simulator's messages
if not args.cmaddr and os.environ.get("DLD_SIM_THREADS"):
    _rt_kw["simfab_numthreads"] = int(os.environ["DLD_SIM_THREADS"])
t_rt = time.perf_counter()
runner = SdkRuntime(args.name, cmaddr=args.cmaddr,
                    suppress_simfab_trace=(bool(args.cmaddr) or os.environ.get("DLD_SIM_TRACE") != "1"), **_rt_kw)
t_rt1 = time.perf_counter()
runner.load()
t_rt2 = time.perf_counter()
runner.run()
t_rt3 = time.perf_counter()
# cold costs of a session, once: the runtime object, the program onto the wafer, the start
print(f"PCA_LOAD,runtime_s={t_rt1 - t_rt:.3f},load_s={t_rt2 - t_rt1:.3f},run_s={t_rt3 - t_rt2:.3f},"
      f"program_s={t_rt3 - t_rt:.3f} (SdkRuntime(), load(), run())")
MD32 = MemcpyDataType.MEMCPY_32BIT
mkw = dict(streaming=False, order=MemcpyOrder.ROW_MAJOR, data_type=MD32)       # the x / y region arrays
io.check_mkw(mkw)
x_id, y_id = runner.get_id("x_local"), runner.get_id("w_out" if MIRROR else "y_local")
h_id, c_id = runner.get_id("pca_hist"), runner.get_id("pca_cyc")
RP16 = int(cparams.get("RP16", 0))


def h2d_table(name, flat, L):
    dt = MemcpyDataType.MEMCPY_16BIT if table_bits(name, cparams) == 16 else MD32
    runner.memcpy_h2d(runner.get_id(name), flat, 0, 0, S, S, L, streaming=False, order=MemcpyOrder.COL_MAJOR,
                      data_type=dt, nonblock=False)


# PCA_STALL=<s> (simulator): reads poll; a read not done after <s> seconds counts as a stall: the simulator's core is
# dumped and the solve / PCA state of every PE that has not finished is printed (STALLPE lines), then the run ends
STALL_S = 0.0 if args.cmaddr else float(os.environ.get("PCA_STALL", "0"))


def _wait(h_):
    if not STALL_S:
        return
    t_ = time.perf_counter()
    while not runner.is_task_done(h_):
        if time.perf_counter() - t_ > STALL_S:
            print(f"STALL: a read is not done after {STALL_S:.0f} s; dumping the simulator state", flush=True)
            try:
                runner.dump_core("corefile.cs1")
                from cerebras.sdk.debug.debug_util import debug_util
                dm = debug_util(args.name)
                names = [("finished", np.uint8), ("pca_on", np.uint8), ("ar_on", np.uint8), ("pca_state", np.uint16),
                         ("pca_k", np.uint16), ("pca_m", np.uint16), ("pca_nf", np.uint16), ("ar_B", np.uint16),
                         ("c_row", np.uint16), ("n_row", np.uint16), ("c_col", np.uint16),
                         ("col_applied", np.uint16), ("n_col", np.uint16), ("n_pack", np.uint16),
                         ("s1_busy", np.uint8), ("s2_busy", np.uint8), ("col_busy", np.uint8), ("bc_busy", np.uint8),
                         ("bc_pending", np.uint8), ("bc_done_n", np.uint16), ("s2_next", np.uint16),
                         ("s1_fin", np.uint16), ("ts_r", np.uint16), ("n_own", np.uint16)]
                nstuck = 0
                for py_ in range(S):
                    for px_ in range(S):
                        v = {}
                        for nm_, dt_ in names:
                            try:
                                v[nm_] = int(np.asarray(dm.get_symbol(4 + px_, 1 + py_, nm_, dt_)).ravel()[0])
                            except Exception as e_:
                                v[nm_] = f"?({type(e_).__name__})"
                        if v["finished"] != 1:
                            nstuck += 1
                        print(f"STALLPE,px={px_},py={py_}," + ",".join(f"{k_}={v_}" for k_, v_ in v.items()), flush=True)
                print(f"STALL: {nstuck} of {S * S} PEs have not finished", flush=True)
            except Exception as e_:
                print(f"STALL: state dump failed: {type(e_).__name__}: {e_}", flush=True)
            os._exit(3)
        time.sleep(0.05)


def put_x(vals):
    xb = io.new_x()
    io.pack_x(np.asarray(vals, dtype=f32), xb)
    runner.memcpy_h2d(x_id, xb, *io.xr, io.xL, nonblock=False, **mkw)


def get_x():
    xb = io.new_x()
    h_ = runner.memcpy_d2h(xb, x_id, *io.xr, io.xL, nonblock=bool(STALL_S), **mkw)
    _wait(h_)
    return xb[io.x_dst].copy()


def get_y():
    if MIRROR:                                            # w_out: the x region's layout
        xb = io.new_x()
        h_ = runner.memcpy_d2h(xb, y_id, *io.xr, io.xL, nonblock=bool(STALL_S), **mkw)
        _wait(h_)
        return xb[io.x_dst].copy()
    yb = io.new_y()
    for h_ in io.d2h_y(runner, yb, y_id, mkw, nonblock=False):
        pass
    yv = io.unpack_y(yb)                                  # pl.y_sel order
    ypos = np.full(K, -1, dtype=np.int64)
    ypos[np.asarray(pl.y_sel, dtype=np.int64)] = np.arange(len(pl.y_sel))
    return yv[ypos[outr]]


# the per-step estimates are read from ONE FULL PE column (any PE has them: the totals agree to the last bits), not
# from one PE: a 1 x 1 region read between launches ended both SDK simulators (2.10.1 and 1.4.0: "Caught signal 11"
# after 5-16 such reads, sim_pca.sh probes), and full columns are the region shape every other transfer of
# this solver uses. S x 4 m words (chr21, m = 8: 97 KB).
HX = int(io.xr[0])


def get_hist(m, all_rows=False):
    hb = np.zeros(4 * m * S, dtype=f32)
    h_ = runner.memcpy_d2h(hb, h_id, HX, 0, 1, S, 4 * m, nonblock=bool(STALL_S), **mkw)
    _wait(h_)
    hb = hb.reshape(S, m, 4)                                # ROW_MAJOR: [PE row][word]
    return hb if all_rows else hb[0]


def hist_idle_s(m, reps=8):
    """The history read alone, the wafer idle (median of reps). A blocking launch returns to the host at once (CS-3
    and simulator: the runtime queues it), so the read that follows a launch waits for the wafer's work: the timers
    around a launch and its read give the work in the read. Work of a launch = launch call + read - this."""
    v = []
    for _ in range(reps):
        t_ = time.perf_counter()
        get_hist(m)
        v.append(time.perf_counter() - t_)
    return float(np.median(v))


def get_cyc():
    cb = np.zeros(4 * n_pes, dtype=np.uint32)
    runner.memcpy_d2h(cb, c_id, 0, 0, S, S, 4, streaming=False, order=MemcpyOrder.COL_MAJOR, data_type=MD32,
                      nonblock=False)
    return cb.reshape(4, n_pes).astype(np.int64)


def get_total():
    tb = np.zeros(6 * n_pes, dtype=np.uint32)
    runner.memcpy_d2h(tb, runner.get_id("time_buf"), 0, 0, S, S, 6, streaming=False, order=MemcpyOrder.COL_MAJOR,
                      data_type=MD32, nonblock=False)
    w = tb.reshape(6, n_pes).astype(np.int64) & 0xFFFF
    return int(((w[3] + (w[4] << 16) + (w[5] << 32)) - (w[0] + (w[1] << 16) + (w[2] << 32))).max())


def project64(y, V, nf):
    u = np.asarray(y, dtype=np.float64)
    u = u - u.mean()
    for i in range(nf):
        u = u - (u @ V[:, i]) * V[:, i]
    return u / np.linalg.norm(u)


ok_all = True
t_up = time.perf_counter()
tab_words, tab_bytes = 0, 0
for name_, (flat_, L_) in bufs.items():
    h2d_table(name_, flat_, L_)
    tab_words += int(flat_.size)
    tab_bytes += int(flat_.size) * (2 if table_bits(name_, cparams) == 16 else 4)
n_tabs = len(bufs)
emu_bufs = bufs if args.check and args.emulate else None
# --prof-steps saves the two piece-length tables with every log (prof_cp.save_log): keep them, they are small
prof_len = (bufs["len_row"][0], bufs["len_col"][0]) if args.prof_steps else None
del bufs, flat_       # every table memcpy above completed before its host input is released
runner.memcpy_h2d(runner.get_id("pca_cfg"), np.tile(np.array([1.0 / n, 0.0], dtype=f32)[:, None], (1, n_pes)).ravel(),
                  0, 0, S, S, 2, streaming=False, order=MemcpyOrder.COL_MAJOR, data_type=MD32, nonblock=False)
print(f"  tables + 1/N to the wafer: {time.perf_counter() - t_up:.2f} s (once)")
print(f"PCA_TABLES,tables={n_tabs},words={tab_words},wire_bytes={tab_bytes},seconds={time.perf_counter() - t_up:.3f},"
      f"setup_s={t_up - t0:.1f} (setup = {setup_stages}, the reference, program load)")
rng = np.random.default_rng(args.seed)

# ---------------- probe: a sequence of launches, each followed by a full read and a float64 check ----------------
if args.probe:
    Qp, _r = np.linalg.qr(np.column_stack([np.ones(n), rng.standard_normal((n, 8))]))
    Vp = Qp[:, 1:]
    cur = None
    for tok in args.probe.split(","):
        t_ = time.perf_counter()
        if tok[0] == "s":                                      # sK: store K synthetic components in slots 0..K-1
            for i in range(int(tok[1:])):
                put_x(Vp[:, i])
                runner.launch("pca_store", np.uint16(i), nonblock=False)
            cur = get_x()
            print(f"PROBE,{tok},stored,{time.perf_counter() - t_:.2f}s", flush=True)
            continue
        if tok[0] == "S":                                      # SK: pca_store(K) of the x on the wafer
            k_ = int(tok[1:])
            runner.launch("pca_store", np.uint16(k_), nonblock=False)
            cur = get_x()                                      # as the PCA loop does after pca_store
            Vp[:, k_] = cur / np.linalg.norm(cur)
            print(f"PROBE,{tok},launched", flush=True)
            continue
        if tok[0] == "D":                                      # DM:K: dld_pca(M, K), the 1-PE history read only
            m_, nf = (int(v) for v in tok[1:].split(":"))
            runner.launch("dld_pca", np.uint16(m_), np.uint16(nf), nonblock=False)
            h = get_hist(m_)
            cur = None
            print(f"PROBE,{tok},rayleigh={float(h[-1, 0]):.6e},{time.perf_counter() - t_:.2f}s", flush=True)
            continue
        if tok[0] == "e":                                      # eM:K: dld_pca(M, K), then a read of every PE's x only
            m_, nf = (int(v) for v in tok[1:].split(":"))
            runner.launch("dld_pca", np.uint16(m_), np.uint16(nf), nonblock=False)
            cur = get_x()
            print(f"PROBE,{tok},read,{time.perf_counter() - t_:.2f}s", flush=True)
            continue
        if tok[0] == "x":                                      # x: read every PE's x (waits for all of them)
            cur = get_x()
            print(f"PROBE,{tok},read,{time.perf_counter() - t_:.2f}s", flush=True)
            continue
        if tok[0] == "p":                                      # pK: random x, pca_project(K)
            nf = int(tok[1:])
            x0 = rng.standard_normal(n).astype(f32)
            put_x(x0)
            runner.launch("pca_project", np.uint16(nf), nonblock=False)
            cur = get_x()
            e = float(np.abs(cur - project64(x0, Vp, nf)).max() / np.abs(cur).max())
        else:                                                  # dM:K: dld_pca(M, K) from the current x
            m_, nf = (int(v) for v in tok[1:].split(":"))
            want = cur.astype(np.float64)
            for _k in range(m_):
                want = project64(op(want.astype(f32).astype(np.float64)), Vp, nf)
            runner.launch("dld_pca", np.uint16(m_), np.uint16(nf), nonblock=False)
            h = get_hist(m_)
            cur = get_x()
            e = float(np.abs(cur - want).max() / np.abs(cur).max())
        print(f"PROBE,{tok},err={e:.2e},{'PASS' if e < 1e-3 else 'FAIL'},{time.perf_counter() - t_:.2f}s", flush=True)
    runner.stop()
    sys.exit(0)

# ---------------- single steps against float64 ----------------
if args.check:
    Q_, _r = np.linalg.qr(np.column_stack([np.ones(n), rng.standard_normal((n, 2))]))
    V = Q_[:, 1:3]
    for i in range(2):                                      # two synthetic stored components (slots 0, 1)
        put_x(V[:, i])
        runner.launch("pca_store", np.uint16(i), nonblock=False)
    for nf in (0, 2):
        x0 = rng.standard_normal(n).astype(f32)
        put_x(x0)
        runner.launch("pca_project", np.uint16(nf), nonblock=False)
        xp = get_x()
        e_p = float(np.abs(xp - project64(x0, V, nf)).max() / np.abs(xp).max())
        runner.launch("dld_pca", np.uint16(1), np.uint16(nf), nonblock=False)
        h = get_hist(1)
        yd, xd = get_y(), get_x()
        y64 = op(xp.astype(np.float64))
        e_y = float(np.abs(yd - y64).max() / np.abs(y64).max())
        e_x = float(np.abs(xd - project64(y64, V, nf)).max() / np.abs(xd).max())
        rq64 = float(xp.astype(np.float64) @ y64 / (xp.astype(np.float64) @ xp.astype(np.float64)))
        e_rq = abs(float(h[0, 0]) - rq64) / abs(rq64)
        bits = ""
        if emu_bufs is not None:
            bt = np.zeros(K, dtype=f32)
            bt[xr] = xp
            emu_bufs["x_local"] = (pack_x(pl, bt), pl.MAX_X)
            if MIRROR:
                oe, _ = dmr.emulate_mirror(pl, emu_bufs, getattr(pl, "mval_home", None))
                neq = int((dmr.gather_out(pl, oe, xr) != yd).sum())
            else:
                ye = emulate(pl, emu_bufs).reshape(pl.MAX_Y, pl.n_pes)
                yv = ye[np.asarray(pl.y_local_idx), np.asarray(pl.y_pe)]
                ypos = np.full(K, -1, dtype=np.int64)
                ypos[np.asarray(pl.y_sel, dtype=np.int64)] = np.arange(len(pl.y_sel))
                neq = int((yv[ypos[outr]] != yd).sum())
            bits = f", solve vs host emulator: {neq} of {n} differ bit for bit"
            ok_all &= neq == 0
        good = e_p < 1e-5 and e_y < 1e-5 and e_x < 1e-4 and e_rq < 1e-5
        ok_all &= good
        print(f"RESULT_PCA_STEP,nf={nf},project={e_p:.2e},Kx={e_y:.2e},step={e_x:.2e},rayleigh={e_rq:.2e}"
              f"{bits},{'PASS' if good else 'FAIL'}")
del emu_bufs

# ---------------- the PCA (one or more settings: --runs iters:tol,...) ----------------
def centered_device_product(v):
    # P K P v: project in FP64 before and after reapplying the loaded FP32
    # solve. No iteration or normalization is part of this residual check.
    put_x(v - v.mean())
    runner.launch("dld_solve", nonblock=False)
    product = get_y().astype(np.float64)
    return product - product.mean()


RESID_SKIP = False


def check_pcs(tag, rows_, found, gate=1e-2):
    """Per component against float64: eigenvalue, cosine, share in the reference span (all; j-2 .. j+2), residual
    ||P K P v - lambda v|| / lambda; PCARES_PC lines. Returns (ok, worst eigenvalue error, worst residual)."""
    ok = True
    worst_l, worst_r = 0.0, 0.0
    backend_times = {"fp64": 0.0, "device": 0.0}
    verify_start = time.perf_counter()
    no_resid = args.no_resid or RESID_SKIP          # --resid-runs last: an earlier run of several
    # every check in float64 (outside the timers): a float32 column sum over 400,000 rows (Vf.sum(axis=0), norms along
    # axis 0 accumulate row by row) is off by ~1e-4 (chr21 CS-3: "norms 0.999420" for the same vectors that are
    # 1.000000 in float64)
    if len(found) != len(rows_) or len(found) != NPCR:
        print(f"PCARES_INVALID,run={tag},expected={NPCR},rows={len(rows_)},vectors={len(found)}")
        return False, float("inf"), float("inf")
    vectors = np.asarray(found, dtype=np.float64).T
    fp64_products = dp.centered_products(op, vectors.T) if args.residual_backend == "fp64" and not no_resid else None
    gram = vectors.T @ vectors
    norms = np.sqrt(gram.diagonal())
    if ref is not None:
        reference_vectors = ref["vec"]
        reference_products = reference_vectors.T @ vectors
        reference_norms = np.sqrt(np.einsum("ij,ij->j", reference_vectors, reference_vectors, dtype=np.float64))
    for col, (j, steps, lam, tj, conv) in enumerate(rows_):
        v, nv = vectors[:, col], norms[col]
        if not np.isfinite(nv) or nv == 0 or not np.isfinite(lam):
            print(f"PCARES_INVALID,run={tag},j={j + 1},norm={nv},eigenvalue={lam}")
            return False, float("inf"), float("inf")
        resid = float("nan")
        if not no_resid:
            if args.residual_backend == "both":
                backends = ("fp64", "device") if col % 2 == 0 else ("device", "fp64")
            else:
                backends = (args.residual_backend,)
            residuals = {}
            for backend in backends:
                mark = time.perf_counter()
                if backend == "device":
                    av = centered_device_product(v)
                elif fp64_products is not None:
                    av = next(fp64_products)
                else:
                    av = op.centered(v)
                relative = float(np.linalg.norm(av - lam * v) / (abs(lam) * nv)) if lam != 0 else float("inf")
                backend_times[backend] += time.perf_counter() - mark
                residuals[backend] = relative if np.isfinite(relative) else float("inf")
            resid = max(residuals.values())
            if args.residual_backend == "both":
                print(f"PCA_RESIDUAL_PAIR,run={tag},j={j + 1},fp64={residuals['fp64']:.9e},device={residuals['device']:.9e}")
            worst_r = max(worst_r, resid) if np.isfinite(resid) else float("inf")
        lref, cos, lrel = float("nan"), float("nan"), float("nan")
        e_all, e_loc = float("nan"), float("nan")
        has_ref = ref is not None and j < len(ref["lam"])
        if has_ref:
            lref = float(ref["lam"][j])
            products = reference_products[:, col]
            cos = abs(float(products[j])) / (nv * reference_norms[j])
            lrel = abs(lam - lref) / abs(lref) if lref != 0 else float("inf")
            worst_l = max(worst_l, lrel) if np.isfinite(lrel) else float("inf")
            # where the component lies: its share in the span of all reference vectors, and in the span of the
            # reference vectors j-2 .. j+2 (a close pair mixes inside its span; the single cosine cannot show that)
            e_all = float(np.linalg.norm(products) / nv)
            lo_, hi_ = max(0, j - 2), min(len(products), j + 3)
            e_loc = float(np.linalg.norm(products[lo_:hi_]) / nv)
        okj = (not has_ref or lrel < gate) and (no_resid or resid < gate)
        okkx = okj and (not has_ref or cos > 0.999)       # the prototype's gate: also cos > 0.999
        ok &= okj
        print(f"PCARES_PC,run={tag},j={j + 1},iters={steps},lam_wafer={lam:.6e},lam_ref={lref:.6e},"
              f"lam_rel_err={lrel:.3e},vec_cos={cos:.6f},span_all={e_all:.6f},span_j2={e_loc:.6f},resid={resid:.2e},"
              f"converged={int(conv)},s={tj:.4f},{'OK' if okj else 'CHECK'},kx_gate={'OK' if okkx else 'CHECK'}")
    if len(found) > 1 or args.output:
        orth = float(np.abs(gram - np.diag(gram.diagonal())).max())
        centering = float(np.abs(vectors.sum(axis=0)).max() / np.sqrt(n))
        print(f"  [{tag}] components: max |v_i . v_j| (i != j) {orth:.1e}, max |1 . v| / sqrt(n) "
              f"{centering:.1e}, norms {norms.min():.6f}"
              f" .. {norms.max():.6f}")
        if args.output and max(float(np.abs(norms - 1).max()), orth, centering) > gate:
            print(f"PCARES_INVALID,run={tag},reason=component_basis,tolerance={gate}")
            ok = False
    checked_lam = min(len(ref["lam"]), len(found)) if ref is not None else 0
    checked_resid = 0 if no_resid else len(found)
    if RESID_SKIP and not args.no_resid:
        worst_r = float("nan")                    # not computed for this run (--resid-runs last)
    print(f"PCA_VERIFY,run={tag},components={len(found)},eigenvalue_checks={checked_lam},"
          f"residual_checks={checked_resid},seconds={time.perf_counter() - verify_start:.6f},"
          f"residual_backend={args.residual_backend},fp64_residual_s={backend_times['fp64']:.6f},"
          f"device_residual_s={backend_times['device']:.6f}")
    return ok, worst_l, worst_r


def pca_run(iters, tol, tag):
    """All components with this setting (fresh: slot j is overwritten by component j). Returns (found, ok, steps,
    seconds, worst eigenvalue error, worst residual)."""
    found, rows_ = [], []
    ok = True
    t_pca0 = time.perf_counter()
    steps_total = 0
    tq = dict(start=0.0, launch=0.0, hist=0.0, store=0.0, read=0.0)       # where the host's clock goes
    n_launch = 0
    for j in range(NPCR):
        tj = time.perf_counter()
        put_x(rng.standard_normal(n).astype(f32))           # random start; demeaned + deflated on the wafer
        runner.launch("pca_project", np.uint16(j), nonblock=False)
        tq["start"] += time.perf_counter() - tj
        rq, steps, conv = [], 0, False
        while steps < iters and not conv:
            mm = min(M, iters - steps)
            ta_ = time.perf_counter()
            runner.launch("dld_pca", np.uint16(mm), np.uint16(j), nonblock=False)
            tb_ = time.perf_counter()
            h = get_hist(mm)
            tq["launch"] += tb_ - ta_
            tq["hist"] += time.perf_counter() - tb_
            n_launch += 1
            for k_ in range(mm):
                rq.append(float(h[k_, 0]))
                if len(rq) > 1 and abs(rq[-1] - rq[-2]) <= tol * abs(rq[-1]):
                    conv = True
            steps += mm
        ta_ = time.perf_counter()
        runner.launch("pca_store", np.uint16(j), nonblock=False)
        tb_ = time.perf_counter()
        v = get_x().astype(np.float64)
        tq["store"] += tb_ - ta_
        tq["read"] += time.perf_counter() - tb_
        tj = time.perf_counter() - tj
        steps_total += steps
        lam = rq[-1]
        found.append(v)
        rows_.append((j, steps, lam, tj, conv))
        print(f"  [{tag}] component {j + 1}: {steps} steps, {'converged' if conv else 'NOT converged'}, lambda "
              f"{lam:.6e}, {tj:.3f} s" + (f" (reference {ref['lam'][j]:.6e})" if ref is not None and j < len(ref["lam"])
                                         else ""))
    t_pca = time.perf_counter() - t_pca0
    print(f"  [{tag}] PCA: {NPCR} components, {steps_total} steps in {t_pca:.3f} s on the host's clock "
          f"({t_pca / max(steps_total, 1) * 1e3:.3f} ms per step, everything included)")
    hi_ = hist_idle_s(M)
    print(f"PCA_PARTS,run={tag},step_launches={n_launch},steps_per_launch={M},start_s={tq['start']:.4f},"
          f"step_launch_s={tq['launch']:.4f},hist_read_s={tq['hist']:.4f},hist_read_idle_ms={hi_ * 1e3:.4f},"
          f"store_s={tq['store']:.4f},vector_read_s={tq['read']:.4f},total_s={t_pca:.4f} (start = random x H2D + "
          f"pca_project per component; a launch call returns at once, so hist_read_s = the steps on the wafer + the "
          f"read of their history, and hist_read_idle = that read with the wafer idle, per launch; store = pca_store "
          f"call; vector read = the store + the component's D2H)")
    st_ = [r_[1] for r_ in rows_]
    print(f"PCA_CONV,run={tag},converged={sum(1 for r_ in rows_ if r_[4])},of={NPCR},tol={tol:g},iters_max={iters},"
          f"steps_min={min(st_)},steps_max={max(st_)},steps_per_component={';'.join(str(v_) for v_ in st_)}")
    ok, worst_l, worst_r = check_pcs(tag, rows_, found)
    print(f"PCARES_DONE,run={tag},npc={NPCR},src={'ref' if args.ref else ('eigh' if ref is not None else 'none')}")
    print(f"RESULT_PCA,run={tag},S={S},K={K},samples={n},npc={NPCR},iters_max={iters},tol={tol:g},steps={steps_total},"
          f"pca_s={t_pca:.4f},ms_per_step={t_pca / max(steps_total, 1) * 1e3:.4f},max_lam_rel={worst_l:.2e},"
          f"max_resid={worst_r:.2e},{'PASS' if ok else 'FAIL'}")
    return found, rows_, ok


if args.runs == "none":
    runs = []
else:
    runs = [(int(r.split(":")[0]), float(r.split(":")[1])) for r in args.runs.split(",")] if args.runs else \
        [(int(args.iters), float(args.tol))]
found = []
for ir, (it_, tol_) in enumerate(runs):
    result_tag = f"{ir}:{it_}:{tol_:g}"
    RESID_SKIP = args.resid_runs == "last" and ir < len(runs) - 1
    found, result_rows, ok_r = pca_run(it_, tol_, result_tag)
    RESID_SKIP = False
    result_vectors = found
    if ir == len(runs) - 1 and not args.lanczos:
        ok_all &= ok_r          # the verdict: the checks and the LAST setting (earlier ones: e.g. the prototype's loose
                                # settings for the timing comparison, which can stop before a close pair separates)

# ---------------- Lanczos (dld_lanczos + lz_ritz): all components from one Krylov basis ----------------
CHUNKP = int(cparams["CHUNK"])
LZ_L, LZ_KB = -(-CHUNKP // S), 8                       # the kernel's lz_in words per PE / Ritz vectors per launch


def tri_eig(al, be):
    """Eigenpairs of the Lanczos tridiagonal (float64), descending."""
    T = np.diag(np.asarray(al)) + np.diag(np.asarray(be[:-1]), 1) + np.diag(np.asarray(be[:-1]), -1)
    th, Sv = np.linalg.eigh(T)
    o = np.argsort(th)[::-1]
    return th[o], Sv[:, o]


def lanczos_run(mmax, tol, mstep, tag, serial=False):
    """q_1 = the projected random start (pca_project, pca_store 0); dld_lanczos launches of mstep steps until the
    Ritz residual estimates |beta_m s_{m,i}| / theta_i of the top NPCR are <= tol (checked after every launch from the
    alpha / beta of pca_hist) or mmax steps; then the Ritz vectors on the wafer (lz_ritz, kb per launch) and their
    D2H. Returns (vectors, ok)."""
    assert MIRROR or (pl.MAX_Y == 1 and io.xL == 1), "lanczos (same homes): one sample per PE"
    lzi_id, lzo_id = runner.get_id("lz_in"), runner.get_id("lz_out")
    mmax = dp.centered_basis_limit(n, NPCR, min(int(mmax), NPC - 1))
    mstep = max(1, min(int(mstep), 32))                     # the kernel's pca_hist holds 32 steps
    t0 = time.perf_counter()
    start_rng = rng if args.lanczos_seed is None else np.random.default_rng(args.lanczos_seed)
    start = start_rng.standard_normal(n).astype(f32)
    tq = dict(start=0.0, launch=0.0, hist=0.0, tri=0.0, tri_n=0, tri_final=0.0)   # the host's clock by part
    put_x(start)                                            # demeaned on the wafer
    runner.launch("pca_project", np.uint16(0), nonblock=False)
    runner.launch("pca_store", np.uint16(0), nonblock=False)
    tq["start"] = time.perf_counter() - t0
    al, be, jb, conv, est, launches = [], [], 1, False, None, 0
    plan_ = []
    while len(al) < mmax and not conv:
        mm = min(mstep, mmax - len(al))
        plan_.append((mm, jb))
        ta_ = time.perf_counter()
        runner.launch("dld_lanczos", np.uint16(mm), np.uint16(jb), nonblock=False)
        tb_ = time.perf_counter()
        h = get_hist(mm)
        tc_ = time.perf_counter()
        tq["launch"] += tb_ - ta_
        tq["hist"] += tc_ - tb_
        launches += 1
        al.extend(float(v) for v in h[:, 0])
        be.extend(float(v) for v in h[:, 1])
        jb += mm
        if len(al) >= NPCR:
            th, Sv = tri_eig(al, be)
            est = np.abs(be[-1] * Sv[-1, :NPCR]) / np.abs(th[:NPCR])
            conv = bool(est.max() <= tol)
            tq["tri"] += time.perf_counter() - tc_
            tq["tri_n"] += 1
    t_steps = time.perf_counter() - t0
    m = len(al)
    th, Sv = tri_eig(al, be)
    est = np.abs(be[-1] * Sv[-1, :NPCR]) / np.abs(th[:NPCR])
    tq["tri_final"] = time.perf_counter() - t0 - t_steps
    kb = max(1, min(LZ_KB, CHUNKP // m))
    vecs = []
    tp = dict(h2d=0.0, launch=0.0, d2h=0.0, unpack=0.0)
    # A batch's read carries only its kk vectors (kk * SMP words per PE: vector t is words t * SMP ..,
    # so the first kk * SMP words are vectors 0 .. kk - 1), and batch b + 1 is issued (nonblocking H2D, launch, D2H
    # into the other buffer) as soon as batch b's read is in: the host gathers batch b while the wafer forms batch
    # b + 1. One launch on the wafer at a time, as before (the next one is issued after the read of this one).
    batches = [(b0, min(kb, NPCR - b0)) for b0 in range(0, NPCR, kb)]
    if serial:
        # the earlier read: per batch H2D, launch, D2H of LZ_KB * SMP words from every PE of the S x S
        # rectangle, all blocking, then the gather
        for b0, kk in batches:
            ta = time.perf_counter()
            flat = np.zeros(LZ_L * S, dtype=f32)
            vals = np.ascontiguousarray(Sv[:, b0:b0 + kk].T).reshape(-1).astype(f32)
            flat[:len(vals)] = vals
            runner.memcpy_h2d(lzi_id, flat, HX, 0, 1, S, LZ_L, nonblock=False, **mkw)
            tb = time.perf_counter()
            runner.launch("lz_ritz", np.uint16(m), np.uint16(kk), np.uint16(HX), nonblock=False)
            tc = time.perf_counter()
            runner.memcpy_d2h(LZ_OB_FULL, lzo_id, 0, 0, S, S, LZ_W, nonblock=False, **mkw)
            td = time.perf_counter()
            for t in range(kk):
                vt = np.empty(n, dtype=f32)
                dld_io.par_gather(LZ_OB_FULL[t * SMP_:], LZ_GIDX_FULL, vt)
                vecs.append(vt)
            te = time.perf_counter()
            tp["h2d"] += tb - ta; tp["launch"] += tc - tb; tp["d2h"] += td - tc; tp["unpack"] += te - td
        batches = []
    flats = []
    for b0, kk in batches:
        flat = np.zeros(LZ_L * S, dtype=f32)
        vals = np.ascontiguousarray(Sv[:, b0:b0 + kk].T).reshape(-1).astype(f32)      # column t at t * m
        flat[:len(vals)] = vals
        flats.append(flat)

    def issue(bi):
        kk_ = batches[bi][1]
        L_ = kk_ * SMP_
        ob_ = LZ_OBS[bi % 2][:io.xr[2] * io.xr[3] * L_]
        hs_ = [runner.memcpy_h2d(lzi_id, flats[bi], HX, 0, 1, S, LZ_L, nonblock=True, **mkw)]  # PE (HX, r): r * LZ_L
        runner.launch("lz_ritz", np.uint16(m), np.uint16(kk_), np.uint16(HX), nonblock=True)
        hs_.append(runner.memcpy_d2h(ob_, lzo_id, *io.xr, L_, nonblock=True, **mkw))
        return hs_, ob_, L_
    ta = time.perf_counter()
    cur = issue(0) if batches else None
    tp["h2d"] += time.perf_counter() - ta                                  # the three calls issued
    for bi, (b0, kk) in enumerate(batches):
        tc = time.perf_counter()
        for h_ in cur[0]:
            runner.task_wait(h_)
        td = time.perf_counter()
        hs_, ob, L_ = cur
        if bi + 1 < len(batches):
            cur = issue(bi + 1)                                            # the wafer works on the next batch ...
        te0 = time.perf_counter()
        gidx = LZ_GIDX[L_]
        vb = [LZ_VECS[b0 + t] for t in range(kk)]                          # ... while this one is gathered (into rows
                                                                           # touched at setup: no first-touch faults)
        if LZ_COLS:
            dld_io.par_gather_cols(ob, gidx, vb, SMP_)                     # the kk vectors in one pass
        else:
            for t in range(kk):
                dld_io.par_gather(ob[t * SMP_:], gidx, vb[t])              # vector t: word t * SMP + j of each PE
        vecs.extend(vb)
        te = time.perf_counter()
        tp["d2h"] += td - tc; tp["launch"] += te0 - td; tp["unpack"] += te - te0
    t_tot = time.perf_counter() - t0
    if args.lanczos_seed is not None:
        print(f"LANCZOS_START,run={tag},seed={args.lanczos_seed},sha256={hashlib.sha256(start).hexdigest()}")
    print(f"  [{tag}] Lanczos: {m} steps in {launches} launches, {t_steps:.4f} s ({t_steps / m * 1e3:.3f} ms per step, "
          f"host reads and checks included); Ritz vectors on the wafer {t_tot - t_steps:.4f} s ({-(-NPCR // kb)} "
          f"launches of {kb}); estimates max {est.max():.2e}; {'converged' if conv else 'NOT converged'}")
    if serial:
        print(f"  [{tag}] Ritz parts (serial): H2D {tp['h2d'] * 1e3:.2f} ms, launch "
              f"{tp['launch'] * 1e3:.2f}, D2H ({LZ_KB} * {SMP_} words per PE, region (0, 0, {S}, {S})) "
              f"{tp['d2h'] * 1e3:.2f}, unpack {tp['unpack'] * 1e3:.2f}")
    else:
        print(f"  [{tag}] Ritz parts: first issue {tp['h2d'] * 1e3:.2f} ms, issue of the next batches "
              f"{tp['launch'] * 1e3:.2f}, wait for each batch (its launch + its read of kk * {SMP_} words per PE, "
              f"region {io.xr}) {tp['d2h'] * 1e3:.2f}, unpack (overlapping the next batch) {tp['unpack'] * 1e3:.2f}")
    hi_ = hist_idle_s(mstep)
    print(f"LANCZOS_PARTS,run={tag},steps={m},launches={launches},start_s={tq['start']:.5f},"
          f"step_launch_s={tq['launch']:.5f},hist_read_s={tq['hist']:.5f},hist_read_idle_ms={hi_ * 1e3:.4f},"
          f"tridiag_s={tq['tri']:.5f},tridiag_calls={tq['tri_n']},tridiag_final_s={tq['tri_final']:.5f},"
          f"ritz_s={t_tot - t_steps - tq['tri_final']:.5f},total_s={t_tot:.5f} (start = random x H2D + pca_project + "
          f"pca_store; a launch call returns at once, so hist_read_s = the steps on the wafer (operator, two "
          f"all-reduces, projections) + the read of alpha, beta from one PE column, and hist_read_idle = that read "
          f"with the wafer idle, per launch; tridiag = the host's float64 eigensolve and convergence test after each "
          f"launch, and the final one; ritz = S to the wafer, lz_ritz launches, vectors D2H and unpack)")
    print(f"LANCZOS_CONV,run={tag},steps={m},steps_cap={mmax},basis_slots={NPC},headroom_steps={mmax - m},"
          f"components={NPCR},tol={tol:g},est_le_1e-4={int((est <= 1e-4).sum())},est_le_1e-5={int((est <= 1e-5).sum())},"
          f"est_le_1e-6={int((est <= 1e-6).sum())},est_le_1e-8={int((est <= 1e-8).sum())},converged={int(conv)}")
    print(f"LANCZOS_RITZ,run={tag},theta={';'.join(f'{float(v_):.9e}' for v_ in th[:NPCR])}")
    print(f"LANCZOS_EST,run={tag},est={';'.join(f'{float(v_):.3e}' for v_ in est)}")
    rows_ = [(j, m, float(th[j]), t_tot / NPCR, conv) for j in range(NPCR)]
    ok, wl, wr = check_pcs(tag, rows_, vecs, gate=args.lz_gate)
    if not args.skip_replay:
        # untimed replay of the same launches, each followed by its launch total (max over PEs, the kernel's stamps): the
        # whole run's wafer cycles, start projection + steps + Ritz vectors (the results above are already on the host)
        put_x(start if args.lanczos_seed is not None else rng.standard_normal(n).astype(f32))
        runner.launch("pca_project", np.uint16(0), nonblock=False)
        c_proj = get_total()
        runner.launch("pca_store", np.uint16(0), nonblock=False)
        c_steps = []
        for mm_, jb_ in plan_:
            runner.launch("dld_lanczos", np.uint16(mm_), np.uint16(jb_), nonblock=False)
            c_steps.append(get_total())
        c_ritz = []
        for b0 in range(0, NPCR, kb):
            kk = min(kb, NPCR - b0)
            runner.launch("lz_ritz", np.uint16(m), np.uint16(kk), np.uint16(HX), nonblock=False)
            c_ritz.append(get_total())
        c_all = c_proj + sum(c_steps) + sum(c_ritz)
        print(f"LANCZOS_WAFER,run={tag},project={c_proj},steps={sum(c_steps)},per_step={sum(c_steps) / m:.0f},"
              f"ritz={sum(c_ritz)},per_ritz_launch={sum(c_ritz) / max(len(c_ritz), 1):.0f},total={c_all},"
              f"total_ms={c_all / 0.85e6:.3f} (cycles, max over PEs per launch, summed over the run's "
              f"{1 + len(c_steps) + len(c_ritz)} launches; untimed replay)")
    print(f"PCARES_DONE,run={tag},npc={NPCR},src={'ref' if args.ref else ('eigh' if ref is not None else 'none')}")
    print(f"RESULT_LANCZOS,run={tag},S={S},K={K},samples={n},npc={NPCR},steps={m},launches={launches},"
          f"steps_per_launch={mstep},tol={tol:g},converged={int(conv)},est_max={est.max():.2e},lanczos_s={t_steps:.4f},"
          f"ritz_s={t_tot - t_steps:.4f},pca_s={t_tot:.4f},ms_per_step={t_steps / m * 1e3:.4f},max_lam_rel={wl:.2e},"
          f"max_resid={wr:.2e},{'PASS' if ok else 'FAIL'}")
    return vecs, rows_, ok, m, jb


lz_runs = [(int(r.split(":")[0]), float(r.split(":")[1]), int(r.split(":")[2]),
            len(r.split(":")) > 3 and r.split(":")[3] == "s") for r in args.lanczos.split(",")] if args.lanczos else []
if lz_runs:
    # the Ritz D2H buffer and its gather indices (device order -> sample order) depend only on the layout: built once,
    # with the other I/O tables (as DevIO builds x_dst), not inside a run's timer. A PE's lz_out holds Ritz vector t
    # of its sample j at word t * SMP + j (SMP = samples per PE: MAX_X under MIRROR, else 1); x_dst = PE * xL + j.
    SMP_ = int(pl.MAX_X) if MIRROR else 1
    LZ_W = LZ_KB * SMP_
    # two read buffers (batch b is gathered from one while batch b + 1 lands in the other), touched once here so the
    # first run does not pay their page faults; gather indices for each read width (kk * SMP words per PE)
    LZ_OBS = [np.zeros(io.xr[2] * io.xr[3] * LZ_W, dtype=f32) for _ in range(2)]
    for ob_ in LZ_OBS:
        ob_.fill(1.0)
        ob_.fill(0.0)
    _pe_, _j_ = np.divmod(np.asarray(io.x_dst, dtype=np.int64), int(io.xL))
    LZ_GIDX = {kk_ * SMP_: np.ascontiguousarray(_pe_ * (kk_ * SMP_) + _j_, dtype=np.int64)
               for kk_ in range(1, LZ_KB + 1)}                           # + t * SMP: a view of the buffer
    # the host side of the Ritz read: the thread count that gathers fastest here (dld_io.calibrate; the
    # driver kept 8 of the worker's 64 CPUs), then one pass for a batch's vectors or one gather per vector, whichever
    # is faster on this host (timed once on the real buffer and index; untimed setup)
    if _native:
        dld_io.calibrate(n * LZ_KB, io.xr[2] * io.xr[3] * LZ_W)
    _tv = [np.empty(n, dtype=f32) for _ in range(LZ_KB)]
    _g = LZ_GIDX[LZ_W]

    def _best(fn, reps=5):
        b_ = 1e9
        for _ in range(reps):
            t_ = time.perf_counter()
            fn()
            b_ = min(b_, time.perf_counter() - t_)
        return b_
    _tc = _best(lambda: dld_io.par_gather_cols(LZ_OBS[0], _g, _tv, SMP_))
    _tp = _best(lambda: [dld_io.par_gather(LZ_OBS[0][t * SMP_:], _g, _tv[t]) for t in range(LZ_KB)])
    LZ_COLS = _tc < _tp
    print(f"  Ritz unpack of {LZ_KB} vectors x {n:,} (read of {LZ_W} words per PE): one pass {_tc * 1e3:.2f} ms, one "
          f"gather per vector {_tp * 1e3:.2f} ms -> {'one pass' if LZ_COLS else 'per vector'}"
          f"{'' if dld_io._COLS else ' (io_native.so without io_gather_cols_f32: numpy)'}")
    del _tv
    # the Ritz vectors' host block, touched once here: 30 fresh 1.6 MB vectors per run cost their page faults inside
    # the unpack (chr1 CS-3: 4.0-5.0 ms for the 30 vectors against 0.2 ms per 8 measured on warm arrays).
    # The vectors a run returns are rows of it (valid until the next run)
    LZ_VECS = np.empty((NPCR, n), dtype=f32)
    LZ_VECS.fill(0.0)
    if any(r_[3] for r_ in lz_runs):
        # the serial read (run spec ':s'): the whole S x S rectangle, ROW_MAJOR [PE row][PE column][word]
        _xp_ = np.asarray(pl.x_pe, dtype=np.int64)[np.asarray(io.x_rows, dtype=np.int64)]
        LZ_OB_FULL = np.zeros(S * S * LZ_W, dtype=f32)
        LZ_OB_FULL.fill(1.0)
        LZ_OB_FULL.fill(0.0)
        LZ_GIDX_FULL = np.ascontiguousarray(((_xp_ % S) * S + _xp_ // S) * LZ_W
                                            + np.asarray(pl.x_idx, dtype=np.int64)[np.asarray(io.x_rows)],
                                            dtype=np.int64)
for ir, (mx_, tol_, ms_, ser_) in enumerate(lz_runs):
    result_tag = f"lz{ir}:{mx_}:{tol_:g}:{ms_}{':s' if ser_ else ''}"
    RESID_SKIP = args.resid_runs == "last" and ir < len(lz_runs) - 1
    result_vectors, result_rows, ok_l, m_l, jb_l = lanczos_run(mx_, tol_, ms_, result_tag, ser_)
    RESID_SKIP = False
    ok_all &= ok_l
    if args.time_iters > 0 and ir == len(lz_runs) - 1:
        # the cost of a step near the run's largest basis: 8 steps from basis j0 (after the Ritz vectors: nothing
        # depends on the slots they overwrite), then the four parts' cycles; then queued launches of 8 / 32 steps
        profile_limit = min(n - 1, NPC - 2)
        widths = [width for width in (8, 32) if width <= profile_limit]
        if not widths:
            print(f"Skipping Lanczos cycle profile: no 8-step batch fits this basis (limit {profile_limit})")
            continue
        j0 = min(jb_l, profile_limit + 1 - max(widths))
        runner.launch("dld_lanczos", np.uint16(8), np.uint16(j0), nonblock=False)
        get_hist(1)
        cyc = get_cyc()
        st = [int(cyc[s_].max()) for s_ in range(4)]
        for mm_ in widths:
            reps_ = max(1, 128 // mm_)
            ta_ = time.perf_counter()
            for _ in range(reps_):
                runner.launch("dld_lanczos", np.uint16(mm_), np.uint16(j0), nonblock=True)
            get_hist(1)
            dt_ = (time.perf_counter() - ta_) / (reps_ * mm_)
            print(f"LANCZOS_TIME,per_step_s={dt_:.6f},steps={reps_ * mm_},basis={j0}..{j0 + mm_},steps_per_launch={mm_}")
        print(f"LANCZOS_STEPS,basis={j0}..{j0 + 8},step,cycles_per_step (max over PEs; 8 steps; each part summed over "
              f"its two all-reduces / projections):")
        for lab, c in zip(("solve (K x, fused 2K system)", "all-reduce pass 1", "all-reduce pass 2",
                           "projection + normalize"), st):
            print(f"  {lab:30s} {c / 8:12.0f}  {c / 8 / 0.85e6:9.4f} ms at 0.85 GHz")
        print(f"  {'sum of the parts':30s} {sum(st) / 8:12.0f}  {sum(st) / 8 / 0.85e6:9.4f} ms at 0.85 GHz")

# ---------------- --orth: the Krylov basis read back from the wafer ----------------
def read_basis(nq):
    """q_1 .. q_nq as an (n, nq) float32 array: slot i of pcs is words i * SMP .. of a PE's samples, read from the x
    region in the x array's order (as the Ritz read of lz_out)."""
    smp_ = int(pl.MAX_X) if MIRROR else 1
    L_ = nq * smp_
    ob_ = np.zeros(io.xr[2] * io.xr[3] * L_, dtype=f32)
    runner.memcpy_d2h(ob_, runner.get_id("pcs"), *io.xr, L_, nonblock=False, **mkw)
    pe_, j_ = np.divmod(np.asarray(io.x_dst, dtype=np.int64), int(io.xL))
    base_ = pe_ * L_ + j_
    Q = np.empty((n, nq), dtype=f32)
    for t_ in range(nq):
        Q[:, t_] = ob_[base_ + t_ * smp_]
    return Q


def orth_probe(mode, m_req, seed):
    assert MIRROR or (pl.MAX_Y == 1 and io.xL == 1), "--orth (same homes): one sample per PE"
    m = dp.centered_basis_limit(n, NPCR, min(int(m_req), NPC - 1))
    tag = f"{mode}:{m}"
    start = np.random.default_rng(seed).standard_normal(n).astype(f32)
    t_ = time.perf_counter()
    put_x(start)
    runner.launch("pca_project", np.uint16(0), nonblock=False)
    runner.launch("pca_store", np.uint16(0), nonblock=False)
    al, be = [], []
    if mode == "2p":
        jb = 1
        while len(al) < m:
            mm = min(32, m - len(al))
            runner.launch("dld_lanczos", np.uint16(mm), np.uint16(jb), nonblock=False)
            h = get_hist(mm)
            al.extend(float(v) for v in h[:, 0])
            be.extend(float(v) for v in h[:, 1])
            jb += mm
    else:
        # one projection per step: x = q_j, slots 0 .. j - 1 = q_1 .. q_j; dld_pca(1, j) leaves
        # normalize(K q_j - mean - Sum_i (q_i . K q_j) q_i) = q_{j+1} in x (norm by Pythagoras), alpha_j = the
        # Rayleigh quotient, beta_j = the norm; pca_store(j) keeps q_{j+1} in slot j
        for j in range(1, m + 1):
            runner.launch("dld_pca", np.uint16(1), np.uint16(j), nonblock=False)
            h = get_hist(1)
            al.append(float(h[0, 0]))
            be.append(float(h[0, 1]))
            runner.launch("pca_store", np.uint16(j), nonblock=False)
    t_run = time.perf_counter() - t_
    t_ = time.perf_counter()
    Q = read_basis(m + 1)                                   # m steps leave q_1 .. q_{m+1} in slots 0 .. m
    t_read = time.perf_counter() - t_
    G = np.zeros((m + 1, m + 1))
    for a_ in range(0, n, 65536):                           # float64 Gram matrix, in blocks of rows
        qb = Q[a_:a_ + 65536].astype(np.float64)
        G += qb.T @ qb
    cen = np.abs(Q.sum(axis=0, dtype=np.float64)) / np.sqrt(n)
    E = G - np.eye(m + 1)
    new = np.array([float(np.abs(E[k_, :k_ + 1]).max()) for k_ in range(m + 1)])    # q_{k+1} against q_1 .. q_{k+1}
    cum = np.maximum.accumulate(new)
    spec = np.array([float(np.abs(np.linalg.eigvalsh(E[:k_ + 1, :k_ + 1])).max()) for k_ in range(m + 1)])

    def f_(a):
        return ";".join(f"{float(v_):.3e}" for v_ in a)
    # a step whose norm is zero or not a number ends the recurrence (one projection: the norm by Pythagoras cancels);
    # the Ritz estimates |beta s| / theta of later steps are then 0 without meaning: read ORTH_STEPS up to that step
    bad = next((i_ + 1 for i_, b_ in enumerate(be) if not (np.isfinite(b_) and b_ > 0)), 0)
    fin = [b_ for b_ in be if np.isfinite(b_) and b_ > 0]
    print(f"ORTH_RUN,mode={tag},seed={seed},start_sha256={hashlib.sha256(start).hexdigest()},steps={m},vectors={m + 1},"
          f"run_s={t_run:.3f},basis_read_s={t_read:.3f},basis_words_per_pe={(m + 1) * (int(pl.MAX_X) if MIRROR else 1)},"
          f"max_abs_final={cum[-1]:.3e},spectral_final={spec[-1]:.3e},centering_max={cen.max():.3e},"
          f"beta_min_positive={min(fin) if fin else float('nan'):.3e},alpha_max={max(abs(a_) for a_ in al):.3e},"
          f"first_step_without_norm={bad} (0 = none)")
    print(f"ORTH_NEW,mode={tag},max_abs_new_vector={f_(new)}")          # entry k: max |q_{k+1} . q_i - delta|, i <= k+1
    print(f"ORTH_CUM,mode={tag},max_abs={f_(cum)}")                     # entry k: max |Q_k^T Q_k - I|, k + 1 vectors
    print(f"ORTH_SPEC,mode={tag},spectral={f_(spec)}")                  # entry k: ||Q_k^T Q_k - I||_2
    print(f"ORTH_ALPHA,mode={tag},alpha={';'.join(f'{v_:.9e}' for v_ in al)}")
    print(f"ORTH_BETA,mode={tag},beta={';'.join(f'{v_:.9e}' for v_ in be)}")
    # the Ritz values of the first k steps against the float64 reference: how many of the wanted ones are there
    lam_ref = np.asarray(ref["lam"][:NPCR], dtype=np.float64) if ref is not None and len(ref["lam"]) >= NPCR else None
    for k_ in sorted(set(list(range(NPCR, m + 1, 8)) + [m])):
        th, Sv = tri_eig(al[:k_], be[:k_])
        est = np.abs(be[k_ - 1] * Sv[-1, :NPCR]) / np.abs(th[:NPCR])
        line = (f"ORTH_STEPS,mode={tag},steps={k_},est_le_1e-6={int((est <= 1e-6).sum())},"
                f"est_le_1e-5={int((est <= 1e-5).sum())},est_max={est.max():.2e}")
        if lam_ref is not None:
            rel = np.abs(th[:NPCR] - lam_ref) / np.abs(lam_ref)
            line += (f",lam_rel_le_1e-6={int((rel <= 1e-6).sum())},lam_rel_le_1e-5={int((rel <= 1e-5).sum())},"
                     f"lam_rel_max={rel.max():.2e}")
        print(line)
    # the Ritz vectors of the full basis, formed on the host in float64 from the float32 basis, against float64
    th, Sv = tri_eig(al, be)
    Y = Q[:, :m].astype(np.float64) @ Sv[:, :NPCR]
    rows_ = [(j, m, float(th[j]), 0.0, True) for j in range(NPCR)]
    ok_, wl_, wr_ = check_pcs(f"orth_{tag}", rows_, [Y[:, j] for j in range(NPCR)], gate=args.lz_gate)
    print(f"ORTH_RESULT,mode={tag},steps={m},max_lam_rel={wl_:.2e},max_resid={wr_:.2e},{'PASS' if ok_ else 'FAIL'} "
          f"(Ritz vectors = the wafer's basis x S on the host, float64; a mode's verdict is a measurement, not part "
          f"of the job's)")
    del Q, Y


if args.orth:
    for tok_ in args.orth.split(","):
        mode_, m_ = tok_.split(":")
        assert mode_ in ("2p", "1p"), f"--orth: mode {mode_}"
        orth_probe(mode_, int(m_), args.orth_seed)

# ---------------- timing (nf = the components found) ----------------
if args.time_iters > 0:
    nf = len(found)
    put_x(rng.standard_normal(n).astype(f32))
    runner.launch("pca_project", np.uint16(nf), nonblock=False)
    for mm, tag in ((M, f"m={M}"), (1, "m=1")):
        reps = max(1, args.time_iters // mm)
        runner.launch("dld_pca", np.uint16(mm), np.uint16(nf), nonblock=False)     # warm-up
        get_hist(1)
        ta = time.perf_counter()
        for _ in range(reps):
            runner.launch("dld_pca", np.uint16(mm), np.uint16(nf), nonblock=True)
        get_hist(1)                                           # drains the queue: every launch has run
        dt = (time.perf_counter() - ta) / (reps * mm)
        cyc = get_cyc()
        tot = get_total()
        st = [int(cyc[s].max()) for s in range(4)]
        print(f"PCARES_TIME,per_iter_s={dt:.6f},iters={reps * mm},nf={nf},steps_per_launch={mm}")
        print(f"PCARES_STEPS,{tag},step,cycles_per_step (max over PEs; last launch of {mm} steps):")
        for lab, c in zip(("solve (K x, fused 2K system)", "all-reduce pass 1", "all-reduce pass 2",
                           "projection + normalize"), st):
            print(f"  {lab:30s} {c / mm:12.0f}  {c / mm / 0.85e6:9.4f} ms at 0.85 GHz")
        print(f"  {'launch total':30s} {tot / mm:12.0f}  {tot / mm / 0.85e6:9.4f} ms at 0.85 GHz")

# ---------------- single steps, timed and logged (--prof-steps) ----------------
if args.prof_steps:
    import prof_cp
    PROF, PROFW = int(cparams.get("PROF", 0)), int(cparams.get("PROFW", 2))
    COLM = MemcpyOrder.COL_MAJOR
    for spec in [t_ for t_ in args.prof_steps.split(",") if t_]:
        kind, _, val = spec.partition(":")
        val = int(val or 0)
        assert kind in ("pca", "lz", "op") and 0 <= val < NPC, f"--prof-steps {spec}"
        put_x(rng.standard_normal(n).astype(f32))
        runner.launch("pca_project", np.uint16(val if kind == "pca" else 0), nonblock=False)
        get_hist(1)
        reps_ = []

        def one_step():
            if kind == "pca":
                runner.launch("dld_pca", np.uint16(1), np.uint16(val), nonblock=False)
            elif kind == "lz":
                runner.launch("dld_lanczos", np.uint16(1), np.uint16(val), nonblock=False)
            else:                                              # the operator alone (one solve; MIRROR: UP then DOWN)
                runner.launch("dld_solve", nonblock=False)
            get_hist(1)

        for rep in range(3):                                   # the same step three times: the last one is logged
            one_step()
            cyc = get_cyc()
            reps_.append((get_total(), [int(cyc[s_].max()) for s_ in range(4)] if kind != "op" else [0, 0, 0, 0]))
        tot, st = reps_[-1]
        print(f"PROFSTEP,kind={kind},nf={val},PROF={PROF},launch_total={tot},solve={st[0]},pass1={st[1]},pass2={st[2]},"
              f"projection={st[3]},sum_of_parts={sum(st)},totals_of_3={';'.join(str(r_[0]) for r_ in reps_)}")
        if PROF > 0:
            def read_window():
                r_ = prof_cp.read_device_log(runner, 0, 0, S, S, PROF, PROFW, COLM, MD32)
                tb = np.zeros(6 * n_pes, dtype=np.uint32)
                runner.memcpy_d2h(tb, runner.get_id("time_buf"), 0, 0, S, S, 6, streaming=False, order=COLM,
                                  data_type=MD32, nonblock=False)
                return r_ + (np.ascontiguousarray(tb.reshape(6, n_pes)[[0, 1, 3, 4]]),)

            # a step with more events per PE than the buffer holds: one more launch of it per window of PROF events
            # (kernel prof_window), the windows put one after the other. The cycles reported are launch 0's.
            wins = [read_window()]
            tbr = wins[0][3]
            win_tot = [tot]
            live_ = ~wins[0][2] & (wins[0][1] >= PROF)
            has_win = True
            try:
                runner.get_id("prof_window")
            except Exception:                                  # a build before the window
                has_win = False
            while live_.any() and has_win and len(wins) < 24:
                runner.launch("prof_window", np.uint16(len(wins) * PROF), nonblock=False)
                one_step()
                win_tot.append(get_total())
                wins.append(read_window())
                live_ = live_ & ~wins[-1][2] & (wins[-1][1] >= PROF)
            if len(wins) > 1:
                runner.launch("prof_window", np.uint16(0), nonblock=False)
                pbf, n_ev_, done_ = prof_cp.merge_windows(wins, PROF)
                print(f"PROFSTEP_WINDOWS,kind={kind},nf={val},windows={len(wins)},PROF={PROF},launch_totals="
                      f"{';'.join(str(t_) for t_ in win_tot)},entries_max={int(n_ev_.max())}")
            else:
                pbf, n_ev_, done_ = wins[0][:3]
            del wins
            fn_ = f"prof_{kind}_{val}.npz"
            prof_cp.save_log(fn_, pbf, tbr, S, pl.G, PROF, prof_len[0].reshape(-1, n_pes),
                             prof_len[1].reshape(-1, n_pes), PROFW=PROFW, kind=kind, nf=val, n_ev=n_ev_,
                             complete=done_, launch_total=tot, parts=np.array(st, dtype=np.int64),
                             pca_cyc=cyc.astype(np.int64), mirror=int(MIRROR),
                             window_totals=np.array(win_tot, dtype=np.int64))
            print(f"PROFSTEP_LOG,file={fn_},entries_max={int(n_ev_.max())},PROF={PROF},words={PROFW},"
                  f"windows={len(win_tot)},no_end_marker={int((~done_).sum())}")
            del pbf

runner.stop()
if args.output and ok_all:
    if not all(row[4] for row in result_rows):
        print(f"PCA_OUTPUT_FAILED,run={result_tag},reason=not_converged")
        ok_all = False
    else:
        from product_output import file_digest
        t_write = time.perf_counter()
        path = os.path.abspath(args.output)
        with tempfile.TemporaryDirectory(dir=os.path.dirname(path)) as tmp:
            partial = os.path.join(tmp, "components.npz")
            metadata = {"residual_backend": args.residual_backend} if args.residual_backend != "fp64" else {}
            np.savez(partial, lam=np.asarray([row[2] for row in result_rows]),
                     vec=np.asarray(result_vectors, dtype=f32).T, x_rows=xr, run=result_tag, **metadata)
            os.replace(partial, path)
        write_s = time.perf_counter() - t_write
        digest = file_digest(path)
        print(f"PCA_OUTPUT,run={result_tag},samples={n},components={NPCR},bytes={os.path.getsize(path)},"
              f"write_s={write_s:.6f},sha256={digest},hash_s={time.perf_counter()-t_write-write_s:.6f},"
              f"residual_backend={args.residual_backend}")
status = "PASS" if ok_all else "FAIL"
print(f"RESULT_PCA_ALL,S={S},K={K},samples={n},npc={NPCR},runs={len(runs)},lanczos_runs={len(lz_runs)},{status}")
if not ok_all:
    sys.exit(1)
