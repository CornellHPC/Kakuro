#!/usr/bin/env python3
"""
io_roofline.py: host-link model and roofline for every workload of the paper.

Question: is there a model and roofline that says whether the wafer is a good target for this workload at
all? If larger problems are I/O bound, the speedup is hard to motivate.

Link model (the one the paper's host-link appendix states), fitted here to CS-3 transfers:
    one product (x in, launch, y out; nothing overlaps)   t_link = A1 + (B_in + B_out) / R1
    each queued independent product                        t_link = AQ + max(B_in, B_out) / RQ
B = bytes the memcpy moves (every PE of the region padded to the busiest PE), MB = 1e6 B, R in GB/s = MB/ms.

How each workload's time is predicted:
    one product          t = t_chip + t_link1                      (the solve needs its input; the read needs its result)
    queued               max(t_linkQ, t_chip) <= t <= t_linkQ + t_chip   (the kernel overlaps the link only partly)
    m per launch         t = t_chip + t_link1 / m  per application   (one crossing per launch, `dld_iter`)
    PCA steps            t = t_chip + (A1 + hist bytes / R1) / m     (one dependent read of the coefficients per launch)
I/O / chip = t_io / t_chip. With the fixed cost counted as bytes (effective intensity I = W / (R1 t_io)), a point
sits left of its ridge (I* = P_chip / R1) by exactly I/O / chip, and k = ceil(I/O / chip) on-chip applications per
vector crossing put it on the ridge. GPU parity (I = r_gpu / R1): right of it the link alone beats the GPU's operation.

Clock: cycles -> time at 750 MHz (the paper's choice: the CS-3's standard power profile). The drivers' tsc_ms columns
use 850 MHz and are not used. Labels: HW = measured on the CS-3; GPU = A100 runs of Mikado, not repeated in this tree;
est. = this model or a pro-rated number, never run.

Usage:  python3 io_roofline.py [--outdir ../../docs/figures] [--write-doc ../../docs/io_roofline.md]
"""
import argparse
import math
import os
import re
import sys
from typing import NamedTuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "testing"))
from plot_scaling import C_AQUA, C_BLUE, C_ORNG, GRID, INK, INK2, MUTED, SURFACE, style_ax  # noqa: E402

CLOCK = 750e6          # Hz; paper decision (the TSC measured 737 MHz: on-chip times +1.8 %)
S = 755                # DLD grid side


def ms(cyc):
    return cyc / CLOCK * 1e3


# =====================================================================================================================
# 1. Measured transfers (HW). CS-3, the SDK's 16 memcpy channels, ROW_MAJOR host arrays, nonblocking calls, one wait.
#    Source: CS-3 runs (one job per build,
#    sequences interleaved, every result checked), unless the src field says otherwise. io = the driver's io_min_ms /
#    io_median_ms: issue of x .. landing of y, which contains the kernel (a single product cannot overlap it).
#    cyc = the same build's kernel cycles (median of its `bar` sequence, max over PEs).
# =====================================================================================================================
class X(NamedTuple):
    tag: str      # build
    what: str
    seq: str      # driver sequence
    x: float      # MB in (shipped)
    y: float      # MB out (shipped)
    t: float      # ms, io_min (per product for queued sequences)
    t_med: float  # ms, io_median
    cyc: int      # kernel cycles of the build (0: not used)
    fit: bool     # True: in the fit; False: held-out check
    src: str


MERGE = "CS-3 I/O runs"
ONE = [
    # single UP solves (b = S^T w in at the samples, z out at the mutation rows), balanced homes (now the default)
    X("c21_sq_bal", "chr21 UP, square", "nbr1", 1.601, 9.120, 1.429, 1.612, 49_669, True, MERGE),
    X("c21_aux_bal", "chr21 UP, aux rows", "nbr1", 1.655, 9.434, 1.544, 1.738, 47_330, True, MERGE),
    X("c1_sq_bal", "chr1 UP, square", "nbr1", 1.601, 38.762, 5.188, 5.446, 132_106, True, MERGE),
    X("c1_aux_bal", "chr1 UP, aux rows", "nbr1", 1.655, 40.097, 5.669, 6.334, 128_355, True, MERGE),
    # the same jobs' legacy-homes builds: same link, 3-4x the bytes (spans 35-95 MB)
    X("c21_sq_leg", "chr21 UP, square, legacy homes", "nbr1", 3.201, 31.921, 3.882, 4.286, 49_709, True, MERGE),
    X("c21_aux_leg", "chr21 UP, aux rows, legacy homes", "nbr1", 3.310, 33.021, 4.087, 4.618, 47_398, True, MERGE),
    X("c1_sq_leg", "chr1 UP, square, legacy homes", "nbr1", 3.201, 88.924, 11.208, 12.431, 131_662, True, MERGE),
    X("c1_aux_leg", "chr1 UP, aux rows, legacy homes", "nbr1", 3.310, 91.986, 12.540, 14.060, 126_747, True, MERGE),
    # stored-once PCA operator (--mirror), caller in device layout: one word per sample each way, no host work
    X("c21_mir_b16p", "chr21 operator (stored once)", "opr1", 1.601, 1.601, 0.768, 0.801, 98_597, True, MERGE),
    X("c1_mir_std", "chr1 operator (stored once)", "opr1", 1.601, 1.601, 1.016, 1.044, 280_997, True, MERGE),
    # held-out checks: other jobs and builds
    X("c21_sq_def", "chr21 UP, square (zero-flag build)", "nbr1", 1.601, 9.120, 1.551, 1.711, 49_693, False,
      MERGE + ", a second job"),
    X("c21_aux_def", "chr21 UP, aux rows (zero-flag build)", "nbr1", 1.655, 9.434, 1.657, 1.810, 47_333, False,
      MERGE + ", a second job"),
    X("c21_mir_std", "chr21 operator (std build)", "opr1", 1.601, 1.601, 0.754, 0.805, 98_555, False, MERGE),
    X("c21_mir_b16", "chr21 operator (--batch 16 build)", "opr1", 1.601, 1.601, 0.771, 0.805, 98_691, False, MERGE),
    X("c1_500k_mir", "chr1 1M samples operator", "opr1", 4.005, 4.005, 1.690, 1.728, 372_095, False, MERGE),
    X("kgp1_sq", "1000 Genomes chr1 UP", "nbr1", 0.027, 15.961, 2.220, 2.386, 51_806, False,
      "CS-3 1000 Genomes runs"),
]
QUEUED = [
    # plr8: 8 independent products per wait (plr4 for chr1 1M); t = per product. Fit on the UP solves, where the
    # kernel is under 4 % of the time; the operator points test how the kernel enters.
    X("c21_sq_bal", "chr21 UP, square", "plr8", 1.601, 9.120, 1.212, 1.274, 49_669, True, MERGE),
    X("c21_aux_bal", "chr21 UP, aux rows", "plr8", 1.655, 9.434, 1.220, 1.268, 47_330, True, MERGE),
    X("c1_sq_bal", "chr1 UP, square", "plr8", 1.601, 38.762, 4.695, 5.056, 132_106, True, MERGE),
    X("c1_aux_bal", "chr1 UP, aux rows", "plr8", 1.655, 40.097, 4.717, 5.346, 128_355, True, MERGE),
    X("c21_sq_leg", "chr21 UP, square, legacy homes", "plr8", 3.201, 31.921, 3.371, 3.600, 49_709, True, MERGE),
    X("c21_aux_leg", "chr21 UP, aux rows, legacy homes", "plr8", 3.310, 33.021, 3.548, 3.681, 47_398, True, MERGE),
    X("c1_sq_leg", "chr1 UP, square, legacy homes", "plr8", 3.201, 88.924, 11.326, 11.751, 131_662, True, MERGE),
    X("c1_aux_leg", "chr1 UP, aux rows, legacy homes", "plr8", 3.310, 91.986, 11.608, 12.551, 126_747, True, MERGE),
    X("c21_sq_def", "chr21 UP, square (zero-flag build)", "plr8", 1.601, 9.120, 1.265, 1.315, 49_693, False,
      MERGE + ", a second job"),
    X("c21_aux_def", "chr21 UP, aux rows (zero-flag build)", "plr8", 1.655, 9.434, 1.237, 1.307, 47_333, False,
      MERGE + ", a second job"),
    X("kgp1_sq", "1000 Genomes chr1 UP", "plr8", 0.027, 15.961, 2.059, 2.180, 51_806, False, "CS-3 1000 Genomes runs"),
    X("c21_mir_b16p", "chr21 operator (stored once)", "plr8", 1.601, 1.601, 0.408, 0.419, 98_597, False, MERGE),
    X("c21_mir_std", "chr21 operator (std build)", "plr8", 1.601, 1.601, 0.409, 0.421, 98_555, False, MERGE),
    X("c21_mir_b16", "chr21 operator (--batch 16 build)", "plr8", 1.601, 1.601, 0.406, 0.422, 98_691, False, MERGE),
    X("c1_mir_std", "chr1 operator (stored once)", "plr8", 1.601, 1.601, 0.503, 0.512, 280_997, False, MERGE),
    X("c1_500k_mir", "chr1 1M samples operator", "plr4", 4.005, 4.005, 0.962, 1.064, 372_095, False, MERGE),
]
# m applications per launch, each on the result of the one before (`dld_iter`), chr21 stored once, per application.
# (m, t_min, t_med); build c21_mir_b16 (itr1/itr8/itr16) and c21_mir_b16p (itr8/itr16), same job layout as above.
ITER_B16 = [(1, 0.817, 0.861), (8, 0.207, 0.210), (16, 0.167, 0.169)]
ITER_B16P = [(8, 0.210, 0.215), (16, 0.166, 0.169)]

# Link fits of earlier dates, for comparison only (16 channels):
PREV_FITS = [
    ("earlier roofline", "per call T0 = 0.41 ms, B = 6.96 GB/s (two calls per product: 0.82 ms fixed)",
     "chr1 r3 x 4.6 MB and y 100.3 MB, blocking, COL_MAJOR, 2 points"),
    ("`trsv/dld/io_model.py`", "A1 = 0.59 ms (kernel inside), R1 = 8.21 GB/s; "
     "AQ = 0.15 ms, RQ = 7.85 GB/s", "DLD runs, COL_MAJOR, one y read"),
]

# =====================================================================================================================
# 2. Workloads (HW unless marked). E = edges of the original GRG (the useful work of one triangular product);
#    the operator, a power step and a Lanczos step apply G and G^T: W = 2E.
# =====================================================================================================================
E = {"chr21": 91_467_812, "chr1": 309_717_578, "kgp1": 95_697_894, "chr1_1M": 468_900_000}
# GPU: Mikado on one A100, f64, graph and vectors resident (not repeated in this tree): chr1 UP 43.2 ms,
# DOWN 26.9 ms. Other graphs pro-rated by edges at chr1's rates (est.; Mikado's time is mostly per-level latency, so
# pro-rating by edges is crude).
GPU_UP_CHR1, GPU_DOWN_CHR1 = 43.2, 26.9
R_GPU_UP = E["chr1"] / GPU_UP_CHR1        # edges per ms
R_GPU_DOWN = E["chr1"] / GPU_DOWN_CHR1


def gpu_up(g):
    return E[g] / R_GPU_UP, ("GPU" if g == "chr1" else "est.")


def gpu_op(g):
    return E[g] / R_GPU_UP + E[g] / R_GPU_DOWN, "est."


# Single UP solve (G^T w): build of the I/O runs; best kernel of the same graph quoted apart (aligned-start build).
UP = {
    "chr21": dict(name="chr21 (400k haplotypes)", one="c21_sq_bal", cyc=49_669, best=46_914,
                  complete=(2.141, 2.322), pack=0.181, unpack=0.449, queued=(1.212, 1.274), first_s=0.3574),
    "chr1": dict(name="chr1 (400k haplotypes)", one="c1_sq_bal", cyc=132_106, best=130_732,
                 complete=(7.167, 7.627), pack=0.196, unpack=1.427, queued=(4.695, 5.056), first_s=0.8564),
    "kgp1": dict(name="1000 Genomes chr1 (6,404 haplotypes)", one="kgp1_sq", cyc=51_806, best=51_806,
                 complete=(3.176, 3.288), pack=0.063, unpack=0.747, queued=(2.059, 2.180), first_s=0.3208),
}
# Stored-once operator (compile_dld --mirror): four I/O modes. complete = nbr1 (pack + link + unpack into sample
# order); device = opr1; queued = plr8 (plr4 at 1M); per launch = itr16. best = bounds study measured cycles.
OP = {
    "chr21": dict(name="chr21", one="c21_mir_b16p", cyc=98_597, best=95_645, complete=(1.240, 1.269), pack=0.246,
                  unpack=0.154, device=(0.768, 0.801), queued=(0.408, 0.419), queue_depth=8, it16=(0.166, 0.169)),
    "chr1": dict(name="chr1", one="c1_mir_std", cyc=280_997, best=277_085, complete=(1.477, 1.562), pack=0.248,
                 unpack=0.158, device=(1.016, 1.044), queued=(0.503, 0.512), queue_depth=8, it16=None),
    "chr1_1M": dict(name="chr1, 1M haplotypes", one="c1_500k_mir", cyc=372_095, best=None, complete=(2.627, 2.770),
                    pack=0.525, unpack=0.362, device=(1.690, 1.728), queued=(0.962, 1.064), queue_depth=4,
                    it16=None),
}
# Power-iteration step (nf = 30 deflated) and Lanczos step on the wafer, queued timing loops (`run_pca.py
# --time-iters`): m steps per launch, nothing crosses the link per launch except one read at the end.
#   chr21: PCARES 0.150 ms (m = 8; c21_mir_std, its launch total 111,536 cycles); LANCZOS_TIME 0.185 / 0.187 ms at
#     basis 97..105 (m = 8) / 97..129 (m = 32) (c21_mir_b16p). Lanczos step cycles: bounds study `c21_mirt` PROFSTEP
#     launch totals at j = 8 / 64 / 120 = 119,433 / 129,954 / 140,610 (smallest of 3), linear in j.
#   chr1: PCARES 0.393 / 0.394 ms (m = 8 / 1), LANCZOS_TIME 0.427 / 0.431 ms (c1_mir_std); power-step cycles
#     293,204 (bounds study `c1_mirt`). The table's chr1 Lanczos cycles are est. = chr1 power step + the chr21
#     Lanczos(j) - power-step difference (reorthogonalization works on the n-vectors, not the graph; same n); the
#     measured ones (pca_meas.csv: c1_mirt 300,286 at j = 8, c1_mir_std 309,211-309,365 per step) agree within 0.4 %.
#   Real 30-PC runs (RESULT_LANCZOS ms_per_step: launches of 32 steps, each followed by a blocking read of the
#     coefficients and a host convergence check): chr21 0.239-0.272 ms, chr1 0.481-0.504 ms.
LZ_J = np.array([8, 64, 120])
LZ_CYC = np.array([119_433, 129_954, 140_610])
PWR_CYC = {"chr21": 111_536, "chr1": 293_204}


def lz_cyc(g, j):
    c21 = float(np.interp(j, LZ_J, LZ_CYC)) if j <= 120 else float(np.polyval(np.polyfit(LZ_J, LZ_CYC, 1), j))
    return c21 if g == "chr21" else c21 - PWR_CYC["chr21"] + PWR_CYC["chr1"]


STEPS = [
    # (graph, kind, m steps per launch, basis mid j (Lanczos), wall ms per step (HW), cycles source tag)
    ("chr21", "power step", 8, None, 0.150, "HW"),
    ("chr21", "Lanczos step", 8, 101, 0.185, "HW"),
    ("chr21", "Lanczos step", 32, 113, 0.187, "HW"),
    ("chr1", "power step", 8, None, 0.393, "HW"),
    ("chr1", "power step", 1, None, 0.394, "HW"),
    ("chr1", "Lanczos step", 8, 101, 0.427, "est."),
    ("chr1", "Lanczos step", 32, 113, 0.431, "est."),
]
RUN_LZ = {"chr21": (0.239, 0.272), "chr1": (0.481, 0.504)}
# wafer cycles per step inside those runs (basis 0..96): chr21 LANCZOS_WAFER lz1 per_step 126,499 (HW);
# chr1 not logged: est. = chr21's + chr1 power step - chr21 power step.
RUN_LZ_CYC = {"chr21": (126_499, "HW"), "chr1": (126_499 - 111_536 + 293_204, "est.")}
HIST_MB = lambda m: 4 * m * S * 4 / 1e6   # noqa: E731  coefficient read per launch: 4m words on 755 PEs of a column

# Genotype SpMV y = G x, weak series (paper), 755 x 1170 at rho = 1, CS-3 16 channels.
#   (rho, W, H, rows, cols, nnz, kernel cycles, as-built ms per product with A resident)
# Kernel cycles: SDK 2.10 (appliance cbcore 2.10.0 runs; testing/plot_scaling.py WEAK tt_max), the only SDK.
# The earlier SDK 1.4.0 builds of the same kernel ran 39,859 ... 45,859 (16 against 18 cycles per
# nonzero in the @map loop: compiler, experiments/sdk_map_codegen). The ms per product are still those runs
# (SDK 1.4.0 builds; the kernel is 0.06 of 66-1,021 ms, the rest is the host link, which swings ~2x between
# sessions: a rerun would measure the link, not the compiler; not rerun).
SPMV = [
    (0.25, 189, 292, 29_200, 366_660, 121_350_413, 44_597, 66.52),
    (0.50, 378, 585, 58_500, 733_320, 485_898_506, 46_648, 277.80),
    (0.75, 566, 878, 87_800, 1_098_040, 1_093_433_684, 48_692, 615.90),
    (0.90, 680, 1053, 105_300, 1_319_200, 1_575_011_067, 49_746, 821.00),
    (1.00, 755, 1170, 117_000, 1_464_700, 1_943_103_044, 50_648, 1021.28),
]
# Column propagation (spmv_stream2 --x-bands 16, CS-3, SDK 1.4.0): x 5.8588 MB into 16 row
# bands, multicast down the columns on the fabric; y 0.4680 MB streamed out of the last column. 1.160 / 1.190 ms per
# product. Its on-chip span overlaps the x ingress, so chip time here = the binary kernel's cycles with x resident.
COLPROP = dict(x=5.8588, y=0.4680, t=1.160, t_med=1.190)
GPU_SPMV_1, GPU_SPMV_4 = 20.6948, 5.5462       # ms, A100 cuSPARSE, 1 and 4 GPUs, rho = 1 matrix (not repeated in this tree)


# =====================================================================================================================
# 3. Fit
# =====================================================================================================================
def link_one(p):
    """measured link time of one product: io minus the kernel (cycles at CLOCK)"""
    return p.t - ms(p.cyc), p.t_med - ms(p.cyc)


def fit_rel(b, t):
    """A + b / R minimizing the relative residuals; returns (A ms, R GB/s)"""
    m = np.c_[1.0 / t, b / t]
    a, inv = np.linalg.lstsq(m, np.ones_like(t), rcond=None)[0]
    return float(a), float(1.0 / inv)


class Fit(NamedTuple):
    A: float
    R: float
    A_med: float
    R_med: float
    loo: tuple
    pts: list     # (X, bytes, measured link, model, rel err)


def do_fit(points, bytes_of, link_of):
    b = np.array([bytes_of(p) for p in points])
    t = np.array([link_of(p)[0] for p in points])
    tm = np.array([link_of(p)[1] for p in points])
    f = np.array([p.fit for p in points])
    A, R = fit_rel(b[f], t[f])
    Am, Rm = fit_rel(b[f], tm[f])
    idx = np.where(f)[0]
    loo = [fit_rel(np.delete(b[f], i), np.delete(t[f], i)) for i in range(len(idx))]
    loo = (min(a for a, _ in loo), max(a for a, _ in loo), min(r for _, r in loo), max(r for _, r in loo))
    pts = [(p, bb, tt, A + bb / R, (A + bb / R - tt) / tt) for p, bb, tt in zip(points, b, t)]
    return Fit(A, R, Am, Rm, loo, pts)


F1 = do_fit(ONE, lambda p: p.x + p.y, link_one)
FQ = do_fit(QUEUED, lambda p: max(p.x, p.y), lambda p: (p.t, p.t_med))
A1, R1, AQ, RQ = F1.A, F1.R, FQ.A, FQ.R


def t1(bi, bo):
    return A1 + (bi + bo) / R1


def tq(bi, bo):
    return AQ + max(bi, bo) / RQ


def iter_split(pts):
    """per launch L + m c from (m, per-application ms)"""
    m = np.array([p[0] for p in pts], float)
    T = np.array([p[0] * p[1] for p in pts])
    c, L = np.polyfit(m, T, 1)
    return float(L), float(c)


# =====================================================================================================================
# 4. Workload rows
# =====================================================================================================================
class Row(NamedTuple):
    wl: str         # workload family: up / op / pca / spmv
    graph: str
    mode: str
    bi: float
    bo: float
    chip: float     # ms
    chip_src: str
    t: float        # measured ms (per application); nan if none
    t_med: float
    t_src: str
    model: str      # model text (ms)
    model_t: float  # model point (ms) for error / plots
    io: float       # I/O per application, ms (measured if available, else model)
    io_src: str
    k: int          # ceil(per-crossing I/O / chip)
    gpu: float
    gpu_src: str
    W: float        # nonzeros per application
    note: str = ""


def fmt(v, d=3):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def sig(v, n=2):
    """n significant figures, plain notation"""
    if v is None or not np.isfinite(v):
        return "n/a"
    if v == 0:
        return "0"
    d = max(0, n - 1 - int(math.floor(math.log10(abs(v)))))
    return f"{v:,.{d}f}"


def rows_up():
    out = []
    for g, u in UP.items():
        p = next(q for q in ONE if q.tag == u["one"])
        chip = ms(u["cyc"])
        gt, gs = gpu_up(g)
        lk = t1(p.x, p.y)
        io = p.t - chip
        out.append(Row("up", g, "one product (link)", p.x, p.y, chip, "HW", p.t, p.t_med, "HW",
                       fmt(chip + lk), chip + lk, io, "HW", math.ceil(io / chip), gt, gs, E[g]))
        io_c = u["complete"][0] - chip
        out.append(Row("up", g, "one product, complete (pack + link + unpack)", p.x, p.y, chip, "HW",
                       u["complete"][0], u["complete"][1], "HW",
                       fmt(chip + lk + u["pack"] + u["unpack"]), chip + lk + u["pack"] + u["unpack"], io_c, "HW",
                       math.ceil(io_c / chip), gt, gs, E[g], f"pack {u['pack']:.3f} + unpack {u['unpack']:.3f} (HW)"))
        q = next(q for q in QUEUED if q.tag == u["one"])
        L = tq(q.x, q.y)
        out.append(Row("up", g, "8 queued (per product)", q.x, q.y, chip, "HW", q.t, q.t_med, "HW",
                       f"{max(L, chip):.3f}-{L + chip:.3f}", max(L, chip), L, "est.", math.ceil(L / chip), gt, gs,
                       E[g]))
    return out


def rows_op():
    out = []
    L16, c16 = iter_split(ITER_B16)
    for g, o in OP.items():
        p = next(q for q in ONE if q.tag == o["one"])
        chip = ms(o["cyc"])
        gt, gs = gpu_op(g)
        W = 2 * E[g]
        lk = t1(p.x, p.y)
        io_c = o["complete"][0] - chip
        out.append(Row("op", g, "complete (pack + link + unpack)", p.x, p.y, chip, "HW", o["complete"][0],
                       o["complete"][1], "HW", fmt(chip + lk + o["pack"] + o["unpack"]),
                       chip + lk + o["pack"] + o["unpack"], io_c, "HW", math.ceil(io_c / chip), gt, gs, W,
                       f"pack {o['pack']:.3f} + unpack {o['unpack']:.3f} (HW)"))
        io_d = o["device"][0] - chip
        out.append(Row("op", g, "vectors in device layout", p.x, p.y, chip, "HW", o["device"][0], o["device"][1], "HW",
                       fmt(chip + lk), chip + lk, io_d, "HW", math.ceil(io_d / chip), gt, gs, W))
        L = tq(p.x, p.y)
        out.append(Row("op", g, f"{o['queue_depth']} queued (per application)", p.x, p.y, chip, "HW", o["queued"][0],
                       o["queued"][1], "HW", f"{max(L, chip):.3f}-{L + chip:.3f}", max(L, chip), L, "est.",
                       math.ceil(L / chip), gt, gs, W))
        mt = chip + lk / 16
        if o["it16"]:
            io_i = o["it16"][0] - chip
            out.append(Row("op", g, "16 per launch (per application)", p.x, p.y, chip, "HW", o["it16"][0],
                           o["it16"][1], "HW", fmt(mt), mt, io_i, "HW", math.ceil(16 * io_i / chip), gt, gs, W,
                           f"launch split (itr1/8/16): {L16:.3f} ms per launch + {c16:.3f} ms per application"))
        else:
            out.append(Row("op", g, "16 per launch (per application)", p.x, p.y, chip, "HW", float("nan"),
                           float("nan"), "not run", fmt(mt), mt, lk / 16, "est.", math.ceil(lk / chip), gt, gs, W))
    return out


def rows_pca():
    """measured = queued timing loop (no read per launch); model = the real run's protocol: one dependent read of the
    coefficients per launch of m steps (est.). io = the model's per-step I/O."""
    out = []
    for g, kind, m, j, wall, csrc in STEPS:
        cyc = PWR_CYC[g] if kind == "power step" else lz_cyc(g, j)
        chip = ms(cyc)
        per_launch = A1 + HIST_MB(m) / R1
        mt = chip + per_launch / m
        gt, gs = gpu_op(g)
        lab = f"{kind}, {m} per launch" + (f" (basis {j - 4 if m == 8 else j - 16}..{j + 4 if m == 8 else j + 16})"
                                           if j else "")
        out.append(Row("pca", g, lab, 0.0, HIST_MB(m), chip, csrc, wall, float("nan"), "HW", fmt(mt), mt,
                       per_launch / m, "est.", math.ceil(per_launch / chip), gt, gs, 2 * E[g],
                       f"model per launch {per_launch:.3f} ms = A1 + read {HIST_MB(m) * 1e3:.0f} KB"))
    return out


def md_pca():
    o = ["| graph | step, launches | chip ms per step | measured ms per step | (measured − chip) ÷ chip | "
         "model per launch ms (est.) | model per step ms (est.) | model I/O ÷ chip per step (est.) | k | "
         "×GPU parity | vs GPU | GPU ms |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in ALL:
        if r.wl != "pca":
            continue
        per_launch = r.io * int(r.mode.split(",")[1].split()[0])
        o.append(f"| {r.graph} | {r.mode} | {r.chip:.3f} ({r.chip_src}) | {r.t:.3f} (HW, timing loop) | "
                 f"{sig((r.t - r.chip) / r.chip)} ({r.chip_src}) | {per_launch:.3f} | {r.model_t:.3f} | "
                 f"{sig(r.io / r.chip)} | {r.k} | {sig(r.gpu / r.io)} | {sig(r.gpu / r.t)}× | "
                 f"{r.gpu:.1f} ({r.gpu_src}) |")
    for g, (lo, hi) in RUN_LZ.items():
        cyc, src = RUN_LZ_CYC[g]
        chip = ms(cyc)
        per_launch = A1 + HIST_MB(32) / R1
        mt = chip + per_launch / 32
        gt, gs = gpu_op(g)
        o.append(f"| {g} | Lanczos, real 30-PC run, 32 per launch (basis 0..96; blocking read + host check per "
                 f"launch) | {chip:.3f} ({src}) | {lo:.3f}-{hi:.3f} (HW, real run) | "
                 f"{sig((lo - chip) / chip)}-{sig((hi - chip) / chip)} ({src}) | {per_launch:.3f} | {mt:.3f} | "
                 f"{sig(per_launch / 32 / chip)} | {math.ceil(per_launch / chip)} | {sig(gt / (per_launch / 32))} | "
                 f"{sig(gt / hi)}-{sig(gt / lo)}× | {gt:.1f} ({gs}) |")
    return "\n".join(o)


def rows_spmv():
    rho, W_, H, rows, cols, nnz, cyc, built = SPMV[-1]
    chip = ms(cyc)
    bi_b, bo_b = 4e-6 * (cols * H + W_ * rows), 4e-6 * W_ * rows     # x into every PE row + y zeroing; y grid read
    out = [Row("spmv", "rho=1", "as built (x copied to every PE row)", bi_b, bo_b, chip, "HW", built, float("nan"),
               "HW", fmt(chip + t1(bi_b, bo_b), 1), chip + t1(bi_b, bo_b), built - chip, "HW",
               math.ceil((built - chip) / chip), GPU_SPMV_4, "GPU", nnz, "SDK 2.10 kernel; I/O-bound, measured on SDK 1.4.0 "
               "builds; blocking whole-grid calls")]
    c = COLPROP
    io = c["t"] - chip
    out.append(Row("spmv", "rho=1", "column propagation, 16 row bands", c["x"], c["y"], chip, "HW", c["t"], c["t_med"],
                   "HW", fmt(chip + t1(c["x"], c["y"])), chip + t1(c["x"], c["y"]), io, "HW time, as-built chip",
                   math.ceil(io / chip), GPU_SPMV_4, "GPU", nnz,
                   "SDK 1.4.0 streaming kernel (I/O-bound; not rerun on 2.10), outside the fitted runs; its compute overlaps the "
                   "x stream and was not timed apart, so chip = the as-built kernel's cycles (SDK 2.10)"))
    for rho, W_, H, rows, cols, nnz, cyc, built in SPMV[:-1]:
        ch = ms(cyc)
        bi, bo = 4e-6 * cols, 4e-6 * rows
        lk = t1(bi, bo)
        out.append(Row("spmv", f"rho={rho}", "column propagation (model)", bi, bo, ch, "HW", float("nan"),
                       float("nan"), "not run", fmt(ch + lk), ch + lk, lk, "est.", math.ceil(lk / ch),
                       GPU_SPMV_4 * nnz / SPMV[-1][5], "est.", nnz))
    return out


ALL = rows_up() + rows_op() + rows_pca() + rows_spmv()


def crossover(chip, A, R):
    """bytes (MB) at which the link time equals the chip time; None if the fixed term alone exceeds it"""
    return (chip - A) * R if chip > A else None


# =====================================================================================================================
# 5. Text: stdout report and markdown blocks for docs/io_roofline.md
# =====================================================================================================================
def md_fit():
    o = []
    o.append("| mode | fitted constants | points (fit / held out) | distinct sizes | fit residual (RMS / max) | "
             "held-out max | leave-one-out range | on medians |")
    o.append("|---|---|---:|---:|---:|---:|---|---|")
    for lab, F, sizes in (("one product: t = A1 + (B_in + B_out) / R1", F1, "B_in + B_out"),
                          ("queued: t = AQ + max(B_in, B_out) / RQ", FQ, "max")):
        fit_e = [e for p, _, _, _, e in F.pts if p.fit]
        ho = [e for p, _, _, _, e in F.pts if not p.fit and ("UP" in p.what or lab.startswith("one"))]
        nb = len({round(b, 1) for p, b, _, _, _ in F.pts if p.fit})
        o.append(f"| {lab} | **{'A1' if F is F1 else 'AQ'} = {F.A:.3f} ms, {'R1' if F is F1 else 'RQ'} = "
                 f"{F.R:.2f} GB/s** | {sum(p.fit for p in [q[0] for q in F.pts])} / "
                 f"{sum(not p.fit for p in [q[0] for q in F.pts])} | {nb} | "
                 f"{100 * np.sqrt(np.mean(np.square(fit_e))):.1f} % / {100 * max(map(abs, fit_e)):.1f} % | "
                 f"{100 * max(map(abs, ho)):.1f} % | A {F.loo[0]:.3f}-{F.loo[1]:.3f} ms, R {F.loo[2]:.2f}-"
                 f"{F.loo[3]:.2f} GB/s | A {F.A_med:.3f} ms, R {F.R_med:.2f} GB/s |")
    return "\n".join(o)


def md_points():
    o = ["| mode | build | what | seq | in + out MB | measured io, min / median ms | kernel cycles (ms) | "
         "link ms | model ms | residual | role |", "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for lab, F in (("one", F1), ("queued", FQ)):
        for p, b, tt, mt, e in F.pts:
            kern = f"{p.cyc:,} ({ms(p.cyc):.3f})"
            role = "fit" if p.fit else "check"
            if lab == "queued" and "operator" in p.what:
                lo, hi = max(mt, ms(p.cyc)), mt + ms(p.cyc)
                role = f"check: link {mt:.3f}; with kernel {lo:.3f}-{hi:.3f} " + (
                    "(inside)" if lo <= p.t <= hi else "(OUTSIDE)")
            o.append(f"| {lab} | `{p.tag}` | {p.what} | {p.seq} | {p.x:.3f} + {p.y:.3f} | {p.t:.3f} / {p.t_med:.3f} | "
                     f"{kern} | {tt:.3f} | {mt:.3f} | {100 * e:+.1f} % | {role} ({p.src}) |")
    return "\n".join(o)


def md_crossover():
    o = ["| workload | chip ms (HW) | one product: B* = (t_chip - A1) R1, in + out | its bytes | "
         "queued: B* = (t_chip - AQ) RQ, larger direction | its bytes |", "|---|---:|---:|---:|---:|---:|"]
    items = [(f"UP solve, {UP[g]['name']}", ms(UP[g]["cyc"]), next(q for q in ONE if q.tag == UP[g]["one"]))
             for g in UP]
    items += [(f"operator, {OP[g]['name']}", ms(OP[g]["cyc"]), next(q for q in ONE if q.tag == OP[g]["one"]))
              for g in OP]
    for name, chip, p in items:
        b1, bq = crossover(chip, A1, R1), crossover(chip, AQ, RQ)
        c1 = "none: A1 > t_chip" if b1 is None else f"{b1:.2f} MB ({b1 / 8e-6:,.0f} f32 each way)"
        cq = "none: AQ > t_chip" if bq is None else f"{bq:.2f} MB ({bq / 4e-6:,.0f} f32)"
        r1 = "" if b1 is None else f" ({(p.x + p.y) / b1:.1f}x B*)"
        rq = "" if bq is None else f" ({max(p.x, p.y) / bq:.2f}x B*)"
        o.append(f"| {name} | {chip:.3f} | {c1} | {p.x + p.y:.2f} MB{r1} | {cq} | {max(p.x, p.y):.2f} MB{rq} |")
    return "\n".join(o)


def md_workload(wl):
    o = ["| graph | mode | in + out MB | chip ms | measured ms, min / median | model ms (est.) | I/O ÷ chip | "
         "k | ×GPU parity | vs GPU | GPU ms | note |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in ALL:
        if r.wl != wl:
            continue
        meas = "not run" if not np.isfinite(r.t) else (
            f"{r.t:.3f}" + ("" if not np.isfinite(r.t_med) else f" / {r.t_med:.3f}") + f" ({r.t_src})")
        err = "" if not np.isfinite(r.t) else f" ({100 * (r.model_t - r.t) / r.t:+.0f} %)"
        if "-" in r.model and not r.model.startswith("-"):
            err = ""
        ratio = r.io / r.chip
        par = r.gpu / r.io if r.io > 0 else float("inf")
        vs = r.gpu / (r.t if np.isfinite(r.t) else r.model_t)
        o.append(f"| {r.graph} | {r.mode} | {r.bi:.3f} + {r.bo:.3f} | {r.chip:.3f} ({r.chip_src}) | {meas} | "
                 f"{r.model}{err} | {sig(ratio, 3)} ({r.io_src}) | {r.k} | {sig(par)} | {sig(vs)}× | {r.gpu:.1f} "
                 f"({r.gpu_src}) | {r.note} |")
    return "\n".join(o)


def md_summary():
    o = ["| workload | as the paper runs it | I/O ÷ chip, one product | k needed (one crossing) | k used | "
         "verdict |", "|---|---|---:|---:|---:|---|"]

    def r_of(wl, g, mode):
        r = next(r for r in ALL if r.wl == wl and r.graph == g and r.mode.startswith(mode))
        return r.io / r.chip, r.k
    for g in UP:
        rr, k = r_of("up", g, "one product (link)")
        rc, kc = r_of("up", g, "one product, complete")
        gl = gpu_up(g)[0]
        o.append(f"| single UP solve, {g} | one product per crossing | {rr:.1f} link only / {rc:.1f} complete (HW) | "
                 f"{k} / {kc} | 1 | link-bound {rr:.0f}× ({rc:.0f}× complete): the fixed term A1 alone exceeds the "
                 f"solve; {gl / next(q for q in ONE if q.tag == UP[g]['one']).t:.1f}× / "
                 f"{gl / UP[g]['complete'][0]:.1f}× GPU ({gpu_up(g)[1]}) |")
    for g in OP:
        rr, k = r_of("op", g, "vectors in device layout")
        used = {"chr21": "16 per launch; Lanczos 32 (HW)", "chr1": "Lanczos 32 per launch (HW)",
                "chr1_1M": "Lanczos 32 per launch (HW)"}[g]
        o.append(f"| stored-once operator, {g} | device layout / per-launch | {rr:.1f} (HW) | {k} | {used} | "
                 f"chip-bound at k ≥ {k} |")
    for g in ("chr21", "chr1"):
        ps = [r for r in ALL if r.wl == "pca" and r.graph == g]
        pl = [r.io * int(r.mode.split(",")[1].split()[0]) / r.chip for r in ps]
        k = max(r.k for r in ps)
        cyc, src = RUN_LZ_CYC[g]
        lo, hi = RUN_LZ[g]
        pw = [r for r in ps if r.mode.startswith("power")]
        o.append(f"| power / Lanczos step, {g} | 8-32 steps per launch; only the coefficients cross | "
                 f"{min(pl):.1f}-{max(pl):.1f} per launch (one dependent read, est.) | {k} | 8-32 | chip-bound: "
                 f"real Lanczos runs take {lo / ms(cyc):.2f}-{hi / ms(cyc):.2f}× chip per step ({src}; modeled "
                 f"link +{(A1 + HIST_MB(32) / R1) / 32 / ms(cyc):.2f}, the rest host work, inferred); power-step "
                 f"timing loop within "
                 f"{100 * max((r.t - r.chip) / r.chip for r in pw):.1f} % of chip (HW) |")
    rr, k = r_of("spmv", "rho=1", "column propagation, 16")
    rb, kb = r_of("spmv", "rho=1", "as built")
    o.append(f"| genotype SpMV, rho = 1 | column propagation | {rr:.1f} (HW time; chip of the as-built kernel) | "
             f"{k} | 1 | link-bound {rr:.0f}×, "
             f"still {GPU_SPMV_4 / COLPROP['t']:.1f}× 4 A100 (as built: {rb:,.0f}×) |")
    return "\n".join(o)


def final44():
    """the link model, as published (rounded constants), against the final builds of the 44 held-out graphs:
    bytes from the nbr1 RESULT_SOLVE lines of the runs' blocks, times from the first-ten stats (shortest or median)"""
    import csv
    st = os.path.join(HERE, "..", "..", "trsv", "dld", "studies")
    sets = [("g500k/runs_2026-12-14/t10_g1sq_blocks.txt", "first10/g500k__runs_2026-12-14__t10_g1sq_stats.tsv"),
            ("kgp_chr1/runs_2026-12-14/t10_kgsq_blocks.txt", "first10/kgp_chr1__runs_2026-12-14__t10_kgsq_stats.tsv")]
    rows = []                     # (job, x, y, {stat: (one-product link, queued per product)})
    for blk, tsv in sets:
        job, xy = None, {}
        for line in open(os.path.join(st, blk)):
            m = re.match(r"^== (\S+) ", line)
            if m:
                job = m.group(1)
            if line.startswith("RESULT_SOLVE,") and ",seq=nbr1," in line:
                d = dict(kv.split("=", 1) for kv in line.strip().split(",")[1:])
                xy[job] = (float(d["x_MB"]), float(d["y_MB"]))
        recs = list(csv.DictReader(open(os.path.join(st, tsv)), delimiter="\t"))

        def get(j, grp, field, col):
            return next(float(r[col]) for r in recs
                        if r["job"] == j and r["kind"] == "solve" and r["group"] == grp and r["field"] == field)
        for j, (x, y) in xy.items():
            cyc = get(j, "bar", "cycles", "median")
            rows.append((j, x, y, {c: (get(j, "nbr1", "io_ms", c) - ms(cyc), get(j, "nbr8", "io_ms", c))
                                   for c in ("min", "median")}))
    return rows


def md_final44():
    rows = final44()
    start = 16384 / CLOCK * 1e3   # ms: the timed wafer start (--go-start 16384) these single solves wait for
    out = {}
    for c in ("min", "median"):
        for lab, a in (("start", start), ("nostart", 0.0)):
            e = [((0.262 + a + (x + y) / 8.88) - s[c][0]) / s[c][0] for _, x, y, s in rows]
            out[c, lab] = (100 * sum(e) / len(e), 100 * min(e), rows[e.index(min(e))][0])
        q = [abs((0.127 + max(x, y) / 8.76) - s[c][1]) / s[c][1] for _, x, y, s in rows]
        out[c, "q"] = (100 * sum(q) / len(q), 100 * max(q), rows[q.index(max(q))][0])
    s1, s0, sq = out["min", "start"], out["min", "nostart"], out["min", "q"]
    m1, mq = out["median", "start"], out["median", "q"]
    return "\n".join([
        f"- One product ({len(rows)} graphs): measured = `nbr1` io − `bar` cycles (median) / {CLOCK / 1e6:.0f} MHz; "
        f"predicted = A1 + {start:.3f} ms (the timed start,",
        f"  16,384 cycles) + (B_in + B_out) / R1. The model is low by {-s1[0]:.2f} % on average, {-s1[1]:.2f} % at worst "
        f"(`{s1[2]}`); without the start term {-s0[0]:.2f} / {-s0[1]:.2f} %.",
        f"- Queued (`nbr8`, per product): predicted = AQ + max(B_in, B_out) / RQ. Mean absolute error {sq[0]:.2f} %, "
        f"worst {sq[1]:.2f} % (`{sq[2]}`).",
        f"- Against the medians of the ten trials instead: {-m1[0]:.2f} / {-m1[1]:.2f} % low, and {mq[0]:.2f} / "
        f"{mq[1]:.2f} %."])


def report():
    print(f"clock {CLOCK / 1e6:.0f} MHz")
    print(f"one product: A1 = {A1:.4f} ms, R1 = {R1:.3f} GB/s  (medians: {F1.A_med:.4f} ms, {F1.R_med:.3f} GB/s; "
          f"leave-one-out A {F1.loo[0]:.3f}-{F1.loo[1]:.3f}, R {F1.loo[2]:.2f}-{F1.loo[3]:.2f})")
    print(f"queued:      AQ = {AQ:.4f} ms, RQ = {RQ:.3f} GB/s  (medians: {FQ.A_med:.4f} ms, {FQ.R_med:.3f} GB/s; "
          f"leave-one-out A {FQ.loo[0]:.3f}-{FQ.loo[1]:.3f}, R {FQ.loo[2]:.2f}-{FQ.loo[3]:.2f})")
    a = next(p for p in ONE if p.tag == "c21_mir_b16p")
    b = next(p for p in ONE if p.tag == "c1_mir_std")
    print(f"check of the kernel subtraction (identical bytes): io gap chr1 - chr21 operator {b.t - a.t:.3f} ms, "
          f"kernel gap {ms(b.cyc) - ms(a.cyc):.3f} ms at {CLOCK / 1e6:.0f} MHz, "
          f"{(b.cyc - a.cyc) / 737e3:.3f} ms at 737 MHz")
    L, c = iter_split(ITER_B16)
    Lp, cp = iter_split(ITER_B16P)
    print(f"dld_iter split (chr21 operator): b16 {L:.3f} ms per launch + {c:.4f} ms per application "
          f"(ridge k = {L / c:.1f}); b16p {Lp:.3f} + {cp:.4f} (k = {Lp / cp:.1f}); "
          f"kernel cycles {ms(98_691):.4f} / {ms(98_597):.4f} ms")
    print("\n## fit\n" + md_fit())
    print("\n## points\n" + md_points())
    print("\n## crossover\n" + md_crossover())
    for wl in ("up", "op", "spmv"):
        print(f"\n## {wl}\n" + md_workload(wl))
    print("\n## pca\n" + md_pca())
    print("\n## final builds of the 44 held-out graphs\n" + md_final44())
    print("\n## summary\n" + md_summary())
    print("\n## cold start (HW RESULT_TOTAL first_s: table load + barrier + first solve)")
    for g, u in UP.items():
        gt, _ = gpu_up(g)
        print(f"  {g}: {u['first_s']:.3f} s; complete solves to amortize against the GPU "
              f"{u['first_s'] * 1e3 / (gt - u['complete'][0]):.0f}")
    for p, _b, tt, mt, e in F1.pts:
        print(f"RESULT_IOFIT,mode=one,tag={p.tag},bytes={p.x + p.y:.3f},link={tt:.4f},model={mt:.4f},err={e:+.4f},"
              f"fit={int(p.fit)}")
    for p, _b, tt, mt, e in FQ.pts:
        print(f"RESULT_IOFIT,mode=queued,tag={p.tag},bytes={max(p.x, p.y):.3f},t={tt:.4f},link={mt:.4f},"
              f"err={e:+.4f},fit={int(p.fit)}")


def write_doc(path):
    blocks = {"fit": md_fit(), "points": md_points(), "crossover": md_crossover(), "up": md_workload("up"),
              "op": md_workload("op"), "pca": md_pca(), "spmv": md_workload("spmv"),
              "summary": md_summary(), "final44": md_final44()}
    s = open(path).read()
    for k, v in blocks.items():
        pat = re.compile(rf"(<!-- BEGIN io_roofline.py {k} -->\n)(?:.*?\n)?(<!-- END io_roofline.py {k} -->)", re.S)
        if not pat.search(s):
            print(f"write_doc: no block '{k}' in {path}")
            continue
        s = pat.sub(lambda m: m.group(1) + v.rstrip("\n") + "\n" + m.group(2), s)
    open(path, "w").write(s)
    print(f"wrote tables into {path}")


# =====================================================================================================================
# 6. Figures
# =====================================================================================================================
FAM = {"up": (C_AQUA, "o", "single UP solve"), "op": (C_ORNG, "s", "stored-once operator"),
       "pca": (C_ORNG, "^", "power / Lanczos step"), "spmv": (C_BLUE, "D", "genotype SpMV")}
BOX = dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.85)


def fam_of(p):
    return "op" if "operator" in p.what else "up"


def mark(ax, x, y, fam, filled=True, ms_=8, z=5, **kw):
    col, mk, _ = FAM[fam]
    ax.plot(x, y, linestyle="none", marker=mk, markersize=ms_, markeredgewidth=1.6, color=col,
            markerfacecolor=col if filled else SURFACE, markeredgecolor=col, zorder=z, **kw)


def fig_link(path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6.0))
    fig.patch.set_facecolor(SURFACE)
    chips = [("UP chr21", ms(UP["chr21"]["cyc"]), C_AQUA), ("UP chr1", ms(UP["chr1"]["cyc"]), C_AQUA),
             ("op. chr21", ms(OP["chr21"]["cyc"]), C_ORNG), ("op. chr1", ms(OP["chr1"]["cyc"]), C_ORNG),
             ("op. chr1 1M", ms(OP["chr1_1M"]["cyc"]), C_ORNG)]
    for ax, F, A, R, xl, key in ((a1, F1, A1, R1, "bytes moved per product, in + out (MB)", "one"),
                                 (a2, FQ, AQ, RQ, "bytes per queued product, larger direction (MB)", "q")):
        b = np.logspace(-2, 2.1, 300)
        ax.plot(b, A + b / R, color=INK, linewidth=1.8, zorder=3,
                label=f"model: {A:.3f} ms + B / {R:.2f} GB/s" + (" (fit)" if key == "one" else " (fit on UP solves)"))
        ax.axhline(A, color=MUTED, linewidth=1.0, linestyle=(0, (5, 3)), zorder=2)
        if key == "one":
            ax.text(0.012, A * 1.06, f"fixed term A1 = {A:.3f} ms", color=INK2, fontsize=8, va="bottom")
        else:
            ax.text(0.012, A * 0.93, f"fixed term AQ = {A:.3f} ms", color=INK2, fontsize=8, va="top")
        for lab, c, col in chips:
            ax.axhline(c, color=col, linewidth=1.0, linestyle=(0, (1, 2)), zorder=1)
            bx = crossover(c, A, R)
            txt = f"{lab}: {c * 1e3:.0f} µs, " + ("no crossover" if bx is None else f"crossover {bx:.2f} MB")
            ax.text(130, c * 0.97, txt, color=INK2, fontsize=7.5, ha="right", va="top", bbox=BOX, zorder=4)
            if bx is not None:
                ax.plot([bx], [c], marker="X", markersize=8, color=col, markeredgecolor=SURFACE, zorder=6)
        for p, bb, tt, mt, e in F.pts:
            fam = fam_of(p)
            if key == "q" and fam == "op":
                lo, hi = max(mt, ms(p.cyc)), mt + ms(p.cyc)
                ax.plot([bb, bb], [lo, hi], color=FAM[fam][0], linewidth=3, alpha=0.35, zorder=4,
                        solid_capstyle="round")
            mark(ax, [bb], [tt], fam, filled=p.fit)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.01, 150)
        ax.set_ylim(0.04, 20)
        ttl = ("(a) One product: link time = io − kernel" if key == "one" else
               "(b) Queued products: time per product (kernel inside)")
        style_ax(ax, title=ttl, xlabel=xl, ylabel="ms" if key == "one" else None)
        h = [plt.Line2D([], [], color=INK, linewidth=1.8, label=ax.get_legend_handles_labels()[1][0])]
        for fam in ("up", "op"):
            col, mk, lab = FAM[fam]
            h.append(plt.Line2D([], [], linestyle="none", marker=mk, color=col, markersize=8, label=f"{lab}, fit"))
            h.append(plt.Line2D([], [], linestyle="none", marker=mk, color=col, markerfacecolor=SURFACE,
                                markeredgewidth=1.6, markersize=8, label=f"{lab}, held-out check"))
        if key == "q":
            h.append(plt.Line2D([], [], color=C_ORNG, linewidth=3, alpha=0.35,
                                label="operator: max(link, kernel) … link + kernel"))
        h.append(plt.Line2D([], [], color=INK2, linestyle=(0, (1, 2)), label="kernel time (HW, 750 MHz)"))
        leg = ax.legend(handles=h, loc="upper left", fontsize=7.8, frameon=True)
        leg.get_frame().set_edgecolor(GRID)
    fig.suptitle("Host link of the CS-3, 16 channels: fitted model, measured transfers and where the link equals the "
                 "kernel", x=0.01, ha="left", fontsize=12, fontweight="semibold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_roofline(path):
    """x = effective intensity W / (R1 * t_io model); y = attained nonzeros/s (measured)"""
    fig, ax = plt.subplots(figsize=(10.2, 6.8))
    fig.patch.set_facecolor(SURFACE)
    I = np.logspace(-1, 5, 400)
    ax.plot(I, R1 * 1e9 * I, color=INK, linewidth=1.6, zorder=3,
            label=f"host link roof: R1 × I = W / t_link (fixed cost counted as bytes; R1 = {R1:.2f} GB/s)")
    ceil = [(E["chr1"] / ms(UP["chr1"]["cyc"]) * 1e3, C_AQUA, "kernel ceiling: UP solve, chr1"),
            (2 * E["chr1"] / ms(OP["chr1"]["cyc"]) * 1e3, C_ORNG, "kernel ceiling: operator, chr1"),
            (SPMV[-1][5] / ms(SPMV[-1][6]) * 1e3, C_BLUE, "kernel ceiling: genotype SpMV, rho = 1")]
    for P, col, lab in ceil:
        ax.plot([P / (R1 * 1e9), I[-1]], [P, P], color=col, linewidth=2.4, zorder=2, label=f"{lab} ({P / 1e12:.2f} T/s)")
        ax.axvline(P / (R1 * 1e9), color=col, linewidth=0.8, linestyle=(0, (4, 3)), alpha=0.6, zorder=1)
    gpus = [(E["chr1"] / GPU_UP_CHR1 * 1e3, C_AQUA, "A100 Mikado UP, chr1 (GPU, unverified)"),
            (2 * E["chr1"] / sum(gpu_op("chr1")[:1]) * 1e3, C_ORNG, "A100 Mikado UP + DOWN, chr1 (est.)"),
            (SPMV[-1][5] / GPU_SPMV_4 * 1e3, C_BLUE, "4 A100 cuSPARSE SpMV (GPU)")]
    for r, col, lab in gpus:
        ax.axhline(r, color=col, linewidth=1.2, linestyle=(0, (1, 2)), zorder=1, label=lab)
        ax.plot([r / (R1 * 1e9)], [r], marker="X", markersize=8, color=col, markeredgecolor=SURFACE, zorder=5)
    L, R_, T, B_ = "left", "right", "top", "bottom"
    show = [("up", "chr21", "one product (link)", "UP chr21", (-9, 7, R_, B_)),
            ("up", "chr1", "one product (link)", "UP chr1", (9, -3, L, T)),
            ("up", "kgp1", "one product (link)", "UP 1kGP chr1", (12, -16, L, T)),
            ("op", "chr21", "vectors in device layout", "operator chr21, 1 per launch", (9, -3, L, T)),
            ("op", "chr1", "vectors in device layout", "operator chr1, 1 per launch", (9, -5, L, T)),
            ("op", "chr1_1M", "vectors in device layout", "operator chr1 1M hap., 1 per launch", (-9, -5, R_, T)),
            ("op", "chr21", "16 per launch", "operator chr21, 16 per launch", (0, -12, "center", T)),
            ("pca", "chr21", "Lanczos step, 32", "Lanczos chr21, 32 per launch", (9, -3, L, T)),
            ("pca", "chr1", "power step, 8", "power step chr1, 8 per launch", (9, 12, L, B_)),
            ("spmv", "rho=1", "column propagation, 16", "SpMV, column propagation", (-9, 9, R_, B_)),
            ("spmv", "rho=1", "as built", "SpMV as built", (9, -3, L, T))]
    for wl, g, mode, lab, (dx, dy, ha, va) in show:
        r = next(r for r in ALL if r.wl == wl and r.graph == g and r.mode.startswith(mode))
        tio_model = r.model_t - r.chip
        x = r.W / (R1 * 1e9 * tio_model * 1e-3)
        y = r.W / (r.t * 1e-3)
        mark(ax, [x], [y], wl)
        ax.annotate(lab, (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, va=va, fontsize=8,
                    color=INK2, bbox=BOX, zorder=6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.1, 1e5)
    ax.set_ylim(1e9, 1e14)
    style_ax(ax, title="Host-link roofline, WSE-3: every workload of the paper (measured rates; x from the link model)",
             xlabel="effective intensity: nonzeros per application ÷ (R1 × link time per application)  [nonzeros/B]",
             ylabel="nonzeros per second, end to end (HW)")
    leg = ax.legend(loc="upper left", fontsize=7.6, frameon=True)
    leg.get_frame().set_edgecolor(GRID)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_ratio(path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.6))
    fig.patch.set_facecolor(SURFACE)
    # (a) I/O / chip of one product against the work per product
    for wl, mode, gs in (("up", "one product (link)", ("chr21", "kgp1", "chr1")),
                         ("op", "vectors in device layout", ("chr21", "chr1", "chr1_1M"))):
        rs = [next(r for r in ALL if r.wl == wl and r.graph == g and r.mode.startswith(mode)) for g in gs]
        for r in rs:
            mark(a1, [r.W], [r.io / r.chip], wl)
            nm = {"kgp1": "1kGP chr1", "chr1_1M": "chr1, 1M hap."}.get(r.graph, r.graph)
            a1.annotate(("UP " if wl == "up" else "operator ") + nm, (r.W, r.io / r.chip), textcoords="offset points",
                        xytext=(8, 4), fontsize=8, color=INK2, bbox=BOX)
    sp = [r for r in ALL if r.wl == "spmv" and "propagation" in r.mode]
    sp.sort(key=lambda r: r.W)
    a1.plot([r.W for r in sp], [(r.model_t - r.chip) / r.chip for r in sp], color=C_BLUE, linewidth=1.4,
            linestyle=(0, (4, 3)), zorder=3)
    for r in sp:
        mark(a1, [r.W], [r.io / r.chip], "spmv", filled=np.isfinite(r.t))
    a1.annotate("SpMV, column propagation\n(rho = 0.25 … 1; model, rho = 1 HW)", (sp[-1].W, sp[-1].io / sp[-1].chip),
                textcoords="offset points", xytext=(-10, 10), ha="right", fontsize=8, color=INK2, bbox=BOX)
    a1.axhline(1.0, color=INK, linewidth=1.2, zorder=2)
    a1.text(7e7, 1.08, "ridge: link time = chip time", fontsize=8, color=INK2, va="bottom")
    a1.set_xscale("log")
    a1.set_yscale("log")
    a1.set_xlim(6e7, 3e9)
    a1.set_ylim(0.3, 60)
    h1 = [plt.Line2D([], [], linestyle="none", marker=FAM[f][1], color=FAM[f][0], markersize=8,
                     label=FAM[f][2] + (" (device layout)" if f == "op" else "")) for f in ("up", "op", "spmv")]
    h1.append(plt.Line2D([], [], linestyle="none", marker="D", color=C_BLUE, markerfacecolor=SURFACE,
                         markeredgewidth=1.6, markersize=8, label="genotype SpMV, model (est.)"))
    leg1 = a1.legend(handles=h1, loc="lower right", fontsize=7.8, frameon=True)
    leg1.get_frame().set_edgecolor(GRID)
    style_ax(a1, title="(a) One application per vector crossing: I/O ÷ chip against problem size",
             xlabel="nonzeros per application (GRG edges; operator 2 × edges; SpMV nnz)",
             ylabel="I/O time ÷ chip time")
    # (b) per-application I/O / chip against k
    k = np.logspace(0, 2, 100)
    for wl, g, mode, lab, kx in (("up", "chr1", "one product (link)", "UP; chr1 solid, chr21 dashed (operator too)", 1.1),
                                 ("up", "chr21", "one product (link)", None, 0),
                                 ("op", "chr21", "vectors in device layout", "operator chr21", 1.25),
                                 ("op", "chr1", "vectors in device layout", "operator chr1", 1.1),
                                 ("spmv", "rho=1", "column propagation, 16", "SpMV rho = 1", 9)):
        r = next(r for r in ALL if r.wl == wl and r.graph == g and r.mode.startswith(mode))
        rr = (r.model_t - r.chip) / r.chip
        a2.plot(k, rr / k, color=FAM[wl][0], linewidth=1.6, zorder=3,
                linestyle=(0, (5, 2.5)) if g == "chr21" else "-")
        if lab and wl == "spmv":
            a2.text(kx, rr / kx * 0.9, lab, color=INK2, fontsize=8, ha="right", va="top", bbox=BOX, zorder=5)
        elif lab:
            a2.text(kx, rr / kx * 1.06, lab, color=INK2, fontsize=8, va="bottom", bbox=BOX, zorder=5)
        a2.plot([math.ceil(rr)], [rr / math.ceil(rr)], marker="|", markersize=10, color=FAM[wl][0], zorder=4)
    for r in ALL:
        if r.wl == "op" and r.graph == "chr21" and (r.mode.startswith("16 per") or r.mode.startswith("vectors")):
            m = 16 if r.mode.startswith("16") else 1
            mark(a2, [m], [(r.t - r.chip) / r.chip], "op")
    for m, t, _ in ITER_B16[1:2] + ITER_B16P[:1]:
        mark(a2, [m], [(t - ms(98_597)) / ms(98_597)], "op", filled=False)
    for r in ALL:
        if r.wl == "pca" and r.graph == "chr21" and "Lanczos" in r.mode:
            m = int(r.mode.split(",")[1].split()[0])
            mark(a2, [m], [(r.model_t - r.chip) / r.chip], "pca", filled=False)
    a2.annotate("Lanczos, chr21: model with one\ndependent read per launch", (32, 0.05), textcoords="offset points",
                xytext=(-8, -16), ha="right", fontsize=8, color=INK2, bbox=BOX)
    a2.axhline(1.0, color=INK, linewidth=1.2, zorder=2)
    a2.axhspan(1e-3, 1.0, color=GRID, alpha=0.35, zorder=0)
    a2.text(95, 0.0065, "chip-bound", fontsize=8.5, color=INK2, ha="right", va="bottom")
    a2.set_xscale("log")
    a2.set_yscale("log")
    a2.set_xlim(0.9, 100)
    a2.set_ylim(5e-3, 60)
    style_ax(a2, title="(b) k applications per crossing: I/O ÷ chip per application",
             xlabel="applications on the wafer per vector crossing, k", ylabel=None)
    h = [plt.Line2D([], [], color=INK2, linewidth=1.6, label="model: (I/O ÷ chip) / k; tick = k needed"),
         plt.Line2D([], [], linestyle="none", marker="s", color=C_ORNG, markersize=8,
                    label="operator chr21, HW (1 and 16 per launch)"),
         plt.Line2D([], [], linestyle="none", marker="s", color=C_ORNG, markerfacecolor=SURFACE, markersize=8,
                    markeredgewidth=1.6, label="operator chr21, HW (8 per launch)"),
         plt.Line2D([], [], linestyle="none", marker="^", color=C_ORNG, markerfacecolor=SURFACE, markersize=8,
                    markeredgewidth=1.6, label="Lanczos step chr21, model (8, 32 per launch)")]
    leg = a2.legend(handles=h, loc="lower left", fontsize=7.8, frameon=True)
    leg.get_frame().set_edgecolor(GRID)
    fig.suptitle("Which workloads are link-bound, how that moves with size, and how many on-chip applications fix it",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(HERE, "..", "..", "docs", "figures"))
    ap.add_argument("--write-doc", default=None, help="replace the marked table blocks of docs/io_roofline.md")
    a = ap.parse_args()
    report()
    os.makedirs(a.outdir, exist_ok=True)
    fig_link(os.path.join(a.outdir, "io_link_model.png"))
    fig_roofline(os.path.join(a.outdir, "io_roofline.png"))
    fig_ratio(os.path.join(a.outdir, "io_ratio_size_k.png"))
    print(f"wrote {a.outdir}/io_link_model.png, io_roofline.png, io_ratio_size_k.png")
    if a.write_doc:
        write_doc(a.write_doc)


if __name__ == "__main__":
    main()
