#!/usr/bin/env python3
"""
Plot the WSE-3 SpMV scaling study: strong scaling, weak scaling, and an
overview of every run (including the real-matrix "official" runs).

Data below is transcribed from the run logs (the `RESULT,` lines / TSC blocks).
Metric used everywhere = **max across PEs** of the on-chip TSC cycle counts,
i.e. the critical path of the kernel (README §4 "Metrics"). Wall-clock host
time (partition, H2D/D2H, appliance load) is NOT kernel time and is excluded.

Usage:  python3 plot_scaling.py [--outdir ../docs/figures]
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# WSE-3 clock assumed 850 MHz (same value used by testing/predict.py; the real
# CS-3 core clock is not published in our docs, so cycles are the primary unit
# and every wall-time number here is "at 850 MHz").
CLOCK_HZ = 850e6

# --- palette (dataviz reference instance, light mode; first 3 slots are the
#     all-pairs-validated set) ------------------------------------------------
C_BLUE = "#2a78d6"   # slot 1
C_ORNG = "#eb6834"   # slot 2
C_AQUA = "#1baf7a"   # slot 3
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8983"
GRID = "#e3e2de"
SURFACE = "#fcfcfb"

# =============================================================================
# Data
# =============================================================================
# Strong scaling: ONE fixed matrix (32000 x 400000, 145,111,858 nnz) on grids
# alpha*(755,1170).
STRONG = [
    # alpha, W,   H,    max_nnz, tl_max, tr_max, tt_max
    (0.25, 189,  292,  2890, 52066, 52106, 54114),
    (0.50, 378,  585,   773, 13960, 17342, 17370),
    (0.75, 566,  878,   366,  6634, 12298, 12326),
    (0.90, 680, 1053,   282,  5122, 11609, 11637),
    (1.00, 755, 1170,   220,  4006, 11533, 11561),
]
STRONG_NNZ = 145_111_858
STRONG_SHAPE = (32_000, 400_000)

# Weak scaling: constant 1940x100 tile per PE, matrix grows with the grid.
WEAK = [
    # alpha, W,   H,    rows,    cols,     nnz,           max_nnz, tl_max, tr_max, tt_max
    (0.25, 189,  292,   29_200,   366_660,   121_350_413, 2368, 42670,  6937, 44597),
    (0.50, 378,  585,   58_500,   733_320,   485_898_506, 2389, 43048,  9469, 46648),
    (0.75, 566,  878,   87_800, 1_098_040, 1_093_433_684, 2383, 42940, 11209, 48692),
    (0.90, 680, 1053,  105_300, 1_319_200, 1_575_011_067, 2387, 43012, 12714, 49746),
    (1.00, 755, 1170,  117_000, 1_464_700, 1_943_103_044, 2389, 43048, 12946, 50648),
]

# Official = the real chr21 matrix (200,000 x 2,502,559, 5,282,319,818 nnz),
# split into K balanced column blocks; each block is one full-wafer pass and
# the per-pass critical paths are SUMMED.
OFFICIAL_TOTAL_NNZ = 5_282_319_818

# K=4 passes. Block k2's nnz was not captured in the log; inferred as
# total - (k0 + k1 + k3). Marked below.
OFF_K4 = [
    # label,  nnz,           max_nnz, tl_max, tr_max, tt_max, nnz_exact, num_cols
    ("k0", 1_378_626_465, 1806, 32554, 37908, 37936, True, 625_640),
    ("k1", 1_339_513_552, 1755, 31636, 37374, 37402, True, 625_640),
    ("k2", 1_300_442_193, 1715, 30916, 36628, 36656, False, 625_640),
    ("k3", 1_263_737_608, 1677, 30232, 35707, 35735, True, 625_639),
]
# K=3 passes (row+col balancing pulled max_nnz under the 2^31 memcpy limit).
OFF_K3 = [
    ("k0", 1_811_404_958, 2294, 41338, 47041, 47407, True, 834_187),
    ("k1", 1_760_503_380, 2236, 40294, 45678, 46108, True, 834_187),
    ("k2", 1_710_411_480, 2181, 39304, 44782, 45258, True, 834_185),
]
OFF_W, OFF_H = 755, 1170
OFF_PES = OFF_W * OFF_H


def cyc_to_us(c):
    return c / CLOCK_HZ * 1e6


def gflops(nnz, cycles):
    """Effective SpMV rate: 2 flops per nonzero (one mul + one add)."""
    return 2.0 * nnz / (cycles / CLOCK_HZ) / 1e9


def style_ax(ax, title=None, xlabel=None, ylabel=None):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
        ax.spines[s].set_linewidth(1.0)
    ax.tick_params(colors=INK2, labelsize=9, length=3, width=1.0)
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=INK, fontsize=11, fontweight="semibold",
                     loc="left", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9.5)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9.5)


CLOCK_NOTE = (f"cycles are on-chip TSC counts; at an assumed {CLOCK_HZ/1e6:.0f} MHz "
              f"core clock 10,000 cycles ≈ {cyc_to_us(1e4):.1f} µs")


def pe_ticks(ax, pes):
    ax.set_xticks(pes)
    ax.set_xticklabels([f"{p/1000:.0f}k" for p in pes], rotation=30, ha="right")
    ax.minorticks_off()


LINE = dict(linewidth=2.0, markersize=8, markeredgewidth=1.6,
            markeredgecolor=SURFACE, zorder=3)


# =============================================================================
# Figure 1 — strong scaling
# =============================================================================
def fig_strong(outdir):
    a = np.array([r[0] for r in STRONG])
    pes = np.array([r[1] * r[2] for r in STRONG], dtype=float)
    W = np.array([r[1] for r in STRONG])
    tl = np.array([r[4] for r in STRONG], dtype=float)
    tr = np.array([r[5] for r in STRONG], dtype=float)
    tt = np.array([r[6] for r in STRONG], dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    fig.patch.set_facecolor(SURFACE)

    # (a) time vs PEs, with ideal 1/P
    ax = axes[0]
    style_ax(ax, "a. Critical path vs. PE count",
             "PEs (log)", "T_total, max over PEs [cycles]")
    ideal = tt[0] * pes[0] / pes
    ax.plot(pes, ideal, color=MUTED, linewidth=1.6, linestyle=(0, (5, 4)),
            zorder=2, label="ideal 1/P from α=0.25")
    ax.plot(pes, tt, "o-", color=C_BLUE, label="measured T_total (max)", **LINE)
    ax.set_xscale("log")
    ax.set_yscale("log")
    offs = [(12, 4, "left"), (0, 16, "center"), (0, 18, "center"),
            (0, -50, "center"), (12, -10, "left")]
    for x, y, al, (dx, dy, ha) in zip(pes, tt, a, offs):
        ax.annotate(f"α={al:g}\n{y:,.0f} cyc\n{cyc_to_us(y):.1f} µs", (x, y),
                    textcoords="offset points", xytext=(dx, dy), ha=ha,
                    fontsize=8.5, color=INK2)
    ax.set_ylim(top=tt.max() * 4.0)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower left")

    # (b) speedup
    ax = axes[1]
    style_ax(ax, "b. Speedup vs. α=0.25 baseline", "PEs", "speedup ×")
    rel = pes / pes[0]
    ax.plot(pes, rel, color=MUTED, linewidth=1.6, linestyle=(0, (5, 4)),
            zorder=2, label="ideal (linear in PEs)")
    ax.plot(pes, tt[0] / tt, "o-", color=C_BLUE, label="measured speedup", **LINE)
    for x, y in zip(pes, tt[0] / tt):
        ax.annotate(f"{y:.1f}×", (x, y), textcoords="offset points",
                    xytext=(0, -16), ha="center", fontsize=8.5, color=INK2)
    for x, y in zip(pes, rel):
        ax.annotate(f"{y:.0f}×", (x, y), textcoords="offset points",
                    xytext=(-4, 6), ha="right", fontsize=8.5, color=MUTED)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left")

    # (c) breakdown. The reduction series is T_total − T_local, the reduction's
    # cost on the CRITICAL PATH — not the per-PE T_reduce timer, which is
    # t_end − t_mid and is dominated by idle waiting for upstream neighbours
    # (at α=0.25 an empty PE shows T_reduce = 52,106 having done no work at all).
    ax = axes[2]
    trc = tt - tl
    style_ax(ax, "c. Where the cycles go", "PEs (log)", "cycles")
    ax.plot(pes, tl, "o-", color=C_ORNG, label="local SpMV math (max over PEs)", **LINE)
    ax.plot(pes, trc, "s-", color=C_AQUA,
            label="reduction, cost on critical path", **LINE)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(9e2, 2.2e5)
    ax.text(0.97, 0.97, "local math falls 13× (∝ 1/P);\n"
                        "the reduction RISES 3.7× as the chain lengthens.\n"
                        "They cross — that crossover is the floor in (a).",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK2)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower right")

    for ax in axes:
        pe_ticks(ax, pes)

    fig.suptitle("Strong scaling — fixed 32,000 × 400,000 matrix (145.1 M nnz), "
                 "grid = α·(755×1170) on WSE-3",
                 color=INK, fontsize=13, fontweight="semibold", x=0.008, ha="left")
    fig.text(0.008, 0.905, CLOCK_NOTE, fontsize=8.5, color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    p = os.path.join(outdir, "strong_scaling.png")
    fig.savefig(p, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return p


# =============================================================================
# Figure 2 — weak scaling
# =============================================================================
def fig_weak(outdir):
    a = np.array([r[0] for r in WEAK])
    pes = np.array([r[1] * r[2] for r in WEAK], dtype=float)
    W = np.array([r[1] for r in WEAK])
    nnz = np.array([r[5] for r in WEAK], dtype=float)
    tl = np.array([r[7] for r in WEAK], dtype=float)
    tr = np.array([r[8] for r in WEAK], dtype=float)
    tt = np.array([r[9] for r in WEAK], dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    fig.patch.set_facecolor(SURFACE)

    # (a) time vs PEs (ideal = flat)
    ax = axes[0]
    style_ax(ax, "a. Critical path vs. PE count (ideal = flat)",
             "PEs", "T_total, max over PEs [cycles]")
    ax.axhline(tt[0], color=MUTED, linewidth=1.6, linestyle=(0, (5, 4)),
               zorder=2, label="ideal (constant)")
    ax.plot(pes, tt, "o-", color=C_BLUE, label="measured T_total (max)", **LINE)
    woffs = [(0, -52, "center"), (0, 12, "center"), (0, 12, "center"),
             (0, 12, "center"), (0, 12, "center")]
    for x, y, al, n, (dx, dy, ha) in zip(pes, tt, a, nnz, woffs):
        ax.annotate(f"α={al:g}\n{y:,.0f} cyc\n{n/1e9:.2f} B nnz", (x, y),
                    textcoords="offset points", xytext=(dx, dy), ha=ha,
                    fontsize=8.5, color=INK2)
    ax.set_ylim(0, tt.max() * 1.36)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower right")

    # (c) components. Reduction series = T_total − T_local, its cost on the
    # critical path (see the note in fig_strong: the per-PE T_reduce timer
    # includes idle waiting for upstream neighbours and is not the chain cost).
    ax = axes[2]
    trc = tt - tl
    style_ax(ax, "c. Components", "PEs", "cycles")
    ax.plot(pes, tl, "o-", color=C_ORNG, label="local SpMV math (max over PEs)", **LINE)
    ax.plot(pes, trc, "s-", color=C_AQUA,
            label="reduction, cost on critical path", **LINE)
    for x, y in zip(pes, tl):
        ax.annotate(f"{y:,.0f}", (x, y), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=8.5, color=C_ORNG)
    for x, y in zip(pes, trc):
        ax.annotate(f"{y:,.0f}", (x, y), textcoords="offset points",
                    xytext=(0, 12), ha="center", fontsize=8.5, color=C_AQUA)
    ax.set_ylim(0, tl.max() * 1.28)
    ax.text(0.03, 0.62, "constant work/PE → flat local time;\n"
                        "the reduction grows 3.9× and accounts\n"
                        "for all 6,051 cycles of the increase",
            transform=ax.transAxes, fontsize=8.5, color=INK2, va="top")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper right")

    # (c) efficiency + throughput
    ax = axes[1]
    style_ax(ax, "b. Weak-scaling efficiency  &  achieved rate",
             "PEs", "efficiency  T(P₀)/T(P)   [%]")
    eff = tt[0] / tt * 100
    ax.axhline(100, color=MUTED, linewidth=1.6, linestyle=(0, (5, 4)), zorder=2,
               label="ideal 100 %")
    ax.plot(pes, eff, "o-", color=C_BLUE, label="efficiency", **LINE)
    for x, y, n, c in zip(pes, eff, nnz, tt):
        ax.annotate(f"{y:.0f} %\n{gflops(n, c):.0f} GF/s", (x, y),
                    textcoords="offset points", xytext=(0, -30), ha="center",
                    fontsize=8.5, color=INK2)
    ax.set_ylim(60, 112)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower left")

    for ax in axes:
        pe_ticks(ax, pes)

    fig.suptitle("Weak scaling — constant 1,940 × 100 tile per PE "
                 "(≈2,200 nnz/PE), matrix grows with the grid",
                 color=INK, fontsize=13, fontweight="semibold", x=0.008, ha="left")
    fig.text(0.008, 0.905, CLOCK_NOTE + "   ·   GF/s = 2·nnz / T_total",
             fontsize=8.5, color=MUTED, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    p = os.path.join(outdir, "weak_scaling.png")
    fig.savefig(p, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return p


# =============================================================================
# Every run
# =============================================================================
def all_runs():
    """Tidy list of every run: dict per row."""
    rows = []
    for al, w, h, mx, tl, tr, tt in STRONG:
        rows.append(dict(exp="strong", label=f"strong α={al:g}", alpha=al, W=w, H=h,
                         PEs=w * h, rows_=STRONG_SHAPE[0], cols=STRONG_SHAPE[1],
                         nnz=STRONG_NNZ, max_nnz=mx, tl=tl, tr=tr, tt=tt,
                         passes=1, exact=True))
    for al, w, h, m, n, nnz, mx, tl, tr, tt in WEAK:
        rows.append(dict(exp="weak", label=f"weak α={al:g}", alpha=al, W=w, H=h,
                         PEs=w * h, rows_=m, cols=n, nnz=nnz, max_nnz=mx,
                         tl=tl, tr=tr, tt=tt, passes=1, exact=True))
    for K, blocks in (("K=4", OFF_K4), ("K=3", OFF_K3)):
        for lab, nnz, mx, tl, tr, tt, exact, ncols in blocks:
            rows.append(dict(exp=f"official {K} pass", label=f"official {K} {lab}",
                             alpha=1.0, W=OFF_W, H=OFF_H, PEs=OFF_PES,
                             rows_=200_000, cols=ncols, nnz=nnz, max_nnz=mx,
                             tl=tl, tr=tr, tt=tt, passes=1, exact=exact))
        rows.append(dict(exp="official total", label=f"OFFICIAL total {K}",
                         alpha=1.0, W=OFF_W, H=OFF_H, PEs=OFF_PES,
                         rows_=200_000, cols=2_502_559, nnz=OFFICIAL_TOTAL_NNZ,
                         max_nnz=max(b[2] for b in blocks),
                         tl=sum(b[3] for b in blocks),
                         tr=sum(b[4] for b in blocks),
                         tt=sum(b[5] for b in blocks),
                         passes=len(blocks), exact=True))
    for r in rows:
        r["nnz_per_pe"] = r["nnz"] / r["PEs"] / r["passes"]
        r["gflops"] = gflops(r["nnz"], r["tt"])
        r["us"] = cyc_to_us(r["tt"])
    return rows


def fig_overview(outdir, rows):
    order = ["strong", "weak", "official K=4 pass", "official K=3 pass", "official total"]
    colors = {"strong": C_BLUE, "weak": C_ORNG,
              "official K=4 pass": C_AQUA, "official K=3 pass": C_AQUA,
              "official total": C_AQUA}

    fig = plt.figure(figsize=(16, 8.2))
    fig.patch.set_facecolor(SURFACE)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.32)

    # --- (a) horizontal bars: achieved SpMV rate per run --------------------
    ax = fig.add_subplot(gs[0, 0])
    style_ax(ax, "a. Achieved SpMV rate, every run",
             f"effective GFLOP/s  (2·nnz / T_total, at {CLOCK_HZ/1e6:.0f} MHz)", None)
    srt = sorted(rows, key=lambda r: (order.index(r["exp"]), r["PEs"], r["nnz"]))
    ypos = []
    y = 0.0
    prev = None
    for r in srt:
        if prev is not None and r["exp"] != prev:
            y += 0.7
        ypos.append(y)
        y += 1.0
        prev = r["exp"]
    ypos = np.array(ypos)
    vals = np.array([r["gflops"] for r in srt])
    is_total = np.array([r["exp"] == "official total" for r in srt])
    bars = ax.barh(ypos, vals, height=0.62,
                   color=[colors[r["exp"]] for r in srt],
                   edgecolor=SURFACE, linewidth=2.0, zorder=3)
    # the two aggregate "whole real matrix" rows get a texture so they are not
    # mistaken for another single pass
    for b, t in zip(bars, is_total):
        if t:
            b.set_hatch("///")
            b.set_edgecolor(SURFACE)
    for yy, r, v in zip(ypos, srt, vals):
        ax.text(v + vals.max() * 0.012, yy, f"{v:,.0f}", va="center",
                fontsize=8.5, color=INK, fontweight="bold" if r["exp"] == "official total" else "normal")
    labels = []
    for r in srt:
        pe = f"{r['PEs']/1000:.0f}k PE"
        nn = f"{r['nnz']/1e9:.2f} B nnz" if r["nnz"] >= 1e9 else f"{r['nnz']/1e6:.0f} M nnz"
        extra = f" ×{r['passes']} passes" if r["passes"] > 1 else ""
        labels.append(f"{r['label']}   ·   {pe}, {nn}{extra}")
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=8.5, color=INK2)
    ax.invert_yaxis()
    ax.set_xlim(0, vals.max() * 1.16)
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=C_BLUE),
               plt.Rectangle((0, 0), 1, 1, color=C_ORNG),
               plt.Rectangle((0, 0), 1, 1, color=C_AQUA),
               plt.Rectangle((0, 0), 1, 1, facecolor=C_AQUA, hatch="///",
                             edgecolor=SURFACE)]
    ax.legend(handles, ["strong scaling (fixed 145 M-nnz matrix)",
                        "weak scaling (constant work/PE)",
                        "official — one pass over a column block of the real matrix",
                        "official — whole 5.28 B-nnz matrix (passes summed)"],
              frameon=False, fontsize=8.5, labelcolor=INK2, loc="upper right",
              handlelength=1.6, handleheight=1.1)

    # --- (b) cycles vs work per PE ------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, "b. What sets the critical path",
             "max_nnz — nonzeros on the fullest PE, per pass (log)",
             "T_total, max over PEs [cycles] (log)")
    # the two structural terms
    xs = np.logspace(np.log10(150), np.log10(3200), 50)
    ax2.plot(xs, 18.0 * xs, color=MUTED, linewidth=1.6, linestyle=(0, (5, 4)),
             zorder=2, label="local math: 18.0 cycles × max_nnz")
    ax2.axhline(11561, color=MUTED, linewidth=1.6, linestyle=(0, (1, 3)), zorder=2,
                label="T_total floor at W=755 (≈11.5 k cycles)")
    seen = set()
    for r in rows:
        if r["exp"] == "official total":
            continue
        grp = "official" if r["exp"].startswith("official") else r["exp"]
        c = C_BLUE if grp == "strong" else (C_ORNG if grp == "weak" else C_AQUA)
        mk = {"strong": "o", "weak": "s", "official": "^"}[grp]
        lbl = {"strong": "strong (grid varies, W=189…755)",
               "weak": "weak (W=189…755)",
               "official": "official passes (W=755)"}[grp] if grp not in seen else None
        seen.add(grp)
        ax2.scatter(r["max_nnz"], r["tt"], s=110, marker=mk, color=c,
                    edgecolor=SURFACE, linewidth=1.8, zorder=4, label=lbl)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(150, 3600)
    ax2.set_ylim(7e3, 9e4)
    ax2.set_xticks([200, 400, 800, 1600, 3200])
    ax2.set_xticklabels(["200", "400", "800", "1,600", "3,200"])
    ax2.set_yticks([1e4, 2e4, 4e4, 8e4])
    ax2.set_yticklabels(["10 k", "20 k", "40 k", "80 k"])
    ax2.minorticks_off()
    ax2.annotate("small tiles hit the overhead floor —\nmore PEs stop helping",
                 (282, 11637), textcoords="offset points", xytext=(26, 34),
                 fontsize=8.5, color=INK2,
                 arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=1.0))
    ax2.annotate("every run sits on the same 18 cycles/nnz line\nonce the tile is big enough",
                 (2294, 47407), textcoords="offset points", xytext=(-56, -62),
                 ha="right", fontsize=8.5, color=INK2,
                 arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=1.0))
    ax2.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="upper left")

    fig.suptitle("Every WSE-3 SpMV run — speed at each matrix size and PE-grid size "
                 "(metric: max-over-PEs TSC cycles = critical path)",
                 color=INK, fontsize=13, fontweight="semibold", x=0.006, ha="left")
    fig.text(0.006, 0.945, CLOCK_NOTE, fontsize=8.5, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.215, right=0.985, top=0.90, bottom=0.095, wspace=0.30)
    p = os.path.join(outdir, "all_runs_overview.png")
    fig.savefig(p, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return p


def write_csv(outdir, rows):
    p = os.path.join(outdir, "all_runs.csv")
    cols = ["exp", "label", "alpha", "W", "H", "PEs", "rows_", "cols", "nnz",
            "passes", "max_nnz", "tl", "tr", "tt", "nnz_per_pe", "us", "gflops",
            "exact"]
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in cols})
    return p


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--outdir", default=os.path.join(here, "..", "docs", "figures"))
    args = ap.parse_args()
    outdir = os.path.abspath(args.outdir)
    os.makedirs(outdir, exist_ok=True)

    rows = all_runs()
    for p in (fig_strong(outdir), fig_weak(outdir), fig_overview(outdir, rows),
              write_csv(outdir, rows)):
        print("wrote", p)


if __name__ == "__main__":
    main()
