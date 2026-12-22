#!/usr/bin/env python3
"""gpu_map.py — where one WSE-3 beats one A100 on a sparse triangular solve, over (levels, rows per level, edges).

    python3 gpu_map.py [--out DIR] [--d 10] [--no-png]

Writes  gpu_map_grid.csv   every (d, levels, edges) grid point: both machines' times and the ratio
        gpu_map_grgs.csv   the twelve GRGs: the wafer as run (reduced system, chip cycles) against the GPU on the
                           original graph
        gpu_map.png        six panels at one d (edges per row): kernel only | one solve at a time end to end with
                           GRG-like vectors | the same with full vectors, for the two GPU models

The system on the map: L levels of n rows each (K = L n rows), E nonzeros spread evenly over the levels, d = E / K
edges per row. Both machines solve this same system; no reduction, a round per level.

WAFER (S = 755)
  kernel    stat_model.predict (constants in stat_fit.json): fitted on the GRG builds, leave-one-genome-out 1.9 %
            mean / 5.3 % max; the GRG systems have 10-17 levels, 28-6,400 rows per lane and level, <= 720 nonzeros
            per PE and level. Outside that box the map EXTRAPOLATES the model.
  clock     cycles / 737 MHz: the TSC counts 737 M per second of a busy loop (HW, streambench `--tests ov`); the drivers' tsc_ms uses the nominal 850 MHz and is 13 % low. Both are in the csv.
  I/O       one solve at a time, complete (pack + H2D + launch + D2H + unpack in row order), 16 channels (the SDK's
            own cslc), balanced homes: HW chr21 2.1 ms with 8.48 MB on the link, chr1 6.95 ms with 40.40 MB
            (CS-3). Minus the kernel: 0.78 ms + 0.148 ms per MB.
            Bytes = 4.2 B per input or output value (homes are padded 3-5 %). Two conventions on the map:
            "GRG-like" = 0.3 values on the link per row of the system (a GRG sends its 400 k samples and reads its
            mutation rows: 0.29-0.34 of the original rows), "full" = 2 values per row (b for every row in, x for
            every row out).
            Queued or fused callers pay less (chr21 0.41 ms per solve queued, 0.73-0.75 ms per fused G D G^T
            application one at a time): not on the map, in the GRG table as a note.
            Only chr21 and chr1 have a measured complete solve; they are the two points of that line, so every
            other end-to-end number (the ten other GRGs included) is the line, not a measurement.
  fits      E <= 1.1 B stored nonzeros (HW: chr1 fused, 1.1 B nonzeros, 34.5 KB per PE at CHUNK 512; the tables
            are 10-14 B per nonzero of the busiest PE, which holds 1.4-2.9 x the mean on the GRGs) and L <= 2,000
            (EST.: q_row / q_col hold 4-8 B per round on every PE). Rows are NOT capped (EST.): they cost memory
            only through the I/O homes (a value + an index per input / output on its PE); the largest system that
            ran has 32 M rows, and d = 5 or 10 at 1.1 B edges is 110-220 M. Past a cap the build does not fit one
            wafer as it is.

GPU (one A100, graph and vectors resident in GPU memory, f64; no transfer counted)
  measured  Mikado, chr1 (309,717,578 edges, 63 levels, 427 non-empty level-pair blocks): UP 43.2 ms, DOWN 26.9 ms
            (co-authors' table; experiments/io_roofline/io_roofline.py). Mikado's paper, 22 chromosomes of sim-500k
            resident on one A100, 6.57 B edges: 267 ms UP / 268 ms DOWN = 24.6 G edges/s (Mikado preprint). cuSPARSE SpSV is 2.8x (UP) / 1.3x (DOWN) slower than Mikado there.
            There is NO per-level, per-block or second single-chromosome GPU SpTRSV measurement in this repo.
  model A   T = E / 7.17 G edges/s                       the chr1 UP point as a rate (309.7 M edges / 43.2 ms)
  model B   T = n_blk * 71.7 us + E / 24.6 G edges/s     ASSUMED split: the per-edge rate is the paper's aggregate,
            the rest of chr1's 43.2 ms is charged to its 427 blocks (one cusparseSpMM each). The DOWN point does not
            fit this split (26.9 ms < 427 * 71.7 us): the two directions do not share one (rate, per-block) pair,
            so B is an upper bracket for UP only. n_blk of a graph that is not a GRG: min(L (L - 1) / 2, 6.5 L),
            ASSUMED (the GRGs have 6.1-6.8 non-empty blocks per level up to 65 levels, 2-5 beyond).
  "End to end" for the GPU is its kernel time: f64, graph and vectors already in GPU memory, no transfer.
  A and B differ by up to 2x on the GRGs; inside the box the wafer model was fitted on, that is the map's
  uncertainty. Outside it the wafer model is one too (the knee and the log form of stat_fit.py differ ~3x at
  1e5 rows per lane and level; the map uses the knee form, linear in the rows, as the lanes' measured slopes are).

WHAT SETS EACH PARITY LINE
  kernel, A        t0 per level (1,052 cycles = 1.4 us) against the GPU's rate: ~10 k edges per level, i.e. systems
                   of about one row per lane and level, far below the fitted box (t0 is 380-1,180 over the forms)
  kernel, B        no parity line on the grid: B charges 72 us per block, 50 x the wafer's whole level
  end to end       the measured 0.78 ms per solve and the bytes: with GRG-like vectors parity is at 6-9 M edges for
                   A up to 100 levels; with full vectors the link costs 1.25 ns / d per edge against A's 0.139 ns
                   per edge, so parity is a knife edge near d = 9 (d = 5: the GPU for every size; d = 10: the wafer
                   from 6e7 edges; d = 50: from 7e6-1e7). Against B the wafer needs >= 10 levels.
  B past ~300 levels  the ASSUMED block law (6.5 blocks per level)
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stat_model as SM  # noqa: E402

S = 755
CLOCK_MEAS, CLOCK_NOM = 737e6, 850e6
# wafer I/O, one solve at a time, complete (HW; see the docstring)
IO_PTS = ((8.48, 2.1e-3, 46936), (40.40, 6.95e-3, 130816))        # MB on the link, seconds complete, kernel cycles
IO_SLOPE = ((IO_PTS[1][1] - IO_PTS[1][2] / CLOCK_MEAS) - (IO_PTS[0][1] - IO_PTS[0][2] / CLOCK_MEAS)) / (IO_PTS[1][0] - IO_PTS[0][0])  # s per MB
IO_FIX = IO_PTS[0][1] - IO_PTS[0][2] / CLOCK_MEAS - IO_SLOPE * IO_PTS[0][0]
BYTES_PER_VALUE = 4.2
V_GRG, V_FULL = 0.3, 2.0                    # values on the link per row of the system
CAP_E, CAP_L = 1.1e9, 2000
# GPU
CHR1_E, CHR1_L, CHR1_BLK, CHR1_UP, CHR1_DOWN = 309_717_578, 63, 427, 43.2e-3, 26.9e-3
R_A = CHR1_E / CHR1_UP                      # 7.17 G edges/s (measured point as a rate)
R_E = 6.57e9 / 0.267                        # 24.6 G edges/s (paper aggregate; ASSUMED to be the per-edge rate)
T_BLK = (CHR1_UP - CHR1_E / R_E) / CHR1_BLK  # 71.7 us per block (ASSUMED split)
BLK_PER_LEVEL = 6.5                         # ASSUMED for graphs that are not GRGs


def _opt(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


def blocks(L):
    return np.minimum(L * (L - 1) / 2.0, BLK_PER_LEVEL * L)


def gpu_a(E):
    return E / R_A


def gpu_b(E, nblk):
    return nblk * T_BLK + E / R_E


def wafer_io(values):
    """Seconds outside the kernel for one solve at a time, `values` = inputs + outputs on the link."""
    return IO_FIX + IO_SLOPE * values * BYTES_PER_VALUE / 1e6


def wafer_kernel_uniform(L, E, d, c):
    """Cycles for L levels of K / L rows, E nonzeros evenly over the levels."""
    K = E / d
    L = int(round(L))
    return SM.predict([K / L] * L, [E / L] * L, S, c)


def grid(c, ds):
    Ls = np.unique(np.round(np.logspace(0, 4, 81)).astype(int))
    Ls = Ls[Ls >= 2]                                       # one level has no edges
    Es = np.logspace(5, 10, 101)
    out = []
    for d in ds:
        for L in Ls:
            for E in Es:
                K = E / d
                if K < L:                                  # fewer rows than levels: no such system
                    continue
                cyc = wafer_kernel_uniform(L, E, d, c)
                tk = cyc / CLOCK_MEAS
                tg = tk + wafer_io(V_GRG * K)
                tf = tk + wafer_io(V_FULL * K)
                ga, gb = gpu_a(E), gpu_b(E, float(blocks(L)))
                out.append(dict(d=d, levels=int(L), edges=E, rows=K, rows_per_level=K / L, wafer_cycles=cyc,
                                wafer_kernel_ms=tk * 1e3, wafer_kernel_ms_850=cyc / CLOCK_NOM * 1e3,
                                wafer_e2e_grg_ms=tg * 1e3, wafer_e2e_full_ms=tf * 1e3,
                                gpu_A_ms=ga * 1e3, gpu_B_ms=gb * 1e3, fits=int(E <= CAP_E and L <= CAP_L),
                                kernel_ratio_A=ga / tk, kernel_ratio_B=gb / tk, e2e_grg_ratio_A=ga / tg, e2e_grg_ratio_B=gb / tg,
                                e2e_full_ratio_A=ga / tf, e2e_full_ratio_B=gb / tf))
    return out, Ls, Es


def grg_table(c):
    F = {r["name"]: r for r in csv.DictReader(open(f"{HERE}/stat_features.csv"))}
    T = {r["name"]: r for r in csv.DictReader(open(f"{HERE}/stat_targets.csv"))}
    fit = json.load(open(f"{HERE}/stat_fit.json")) if os.path.exists(f"{HERE}/stat_fit.json") else {"rows": []}
    new = {r["name"]: r.get("new") for r in fit["rows"]}
    best = {}
    for n, t in T.items():                                  # the fastest build of record per genome
        f = F.get(n)
        if not f or not f.get("o_nnz"):
            continue
        cyc = float(new.get(n) or t["chip_record_aligned"])
        g = f["genome"]
        if g not in best or cyc < best[g]["wafer_cycles"]:
            E, L, nb = float(f["o_nnz"]), float(f["o_L"]), float(f["o_blocks"])
            vals = 400000 + (float(f["outputs"]) if f.get("outputs") else 0.28 * float(f["o_K"]))
            tk = cyc / CLOCK_MEAS
            te = tk + wafer_io(vals)
            lst = lambda s: [float(x) for x in s.split(";")]
            best[g] = dict(genome=g, build=n, matrix=f["prefix"], orig_rows=int(float(f["o_K"])), orig_edges=int(E), orig_levels=int(L),
                           orig_blocks=int(nb), solved_rows=int(float(f["K"])), solved_nnz=int(float(f["nnz"])), solved_levels=int(float(f["L"])),
                           wafer_cycles=cyc, wafer_cycles_src="this branch: median of 12 solves" if new.get(n) else "record 2026-11-27/28",
                           stat_model_cycles=SM.predict(lst(f["rows_lvl"]), lst(f["oute_lvl"]), S, c),
                           wafer_kernel_ms=tk * 1e3, wafer_e2e_ms=te * 1e3, io_values=int(vals),
                           gpu_A_ms=gpu_a(E) * 1e3, gpu_B_ms=gpu_b(E, nb) * 1e3,
                           gpu_measured_ms=(CHR1_UP * 1e3 if g == "chr1" else ""),
                           wafer_e2e_src=("anchor of the I/O line (HW complete solve)" if g in ("chr21", "chr1")
                                          else "kernel HW + the I/O line through chr21 and chr1"),
                           kernel_ratio_A=gpu_a(E) / tk, kernel_ratio_B=gpu_b(E, nb) / tk, e2e_grg_ratio_A=gpu_a(E) / te,
                           e2e_grg_ratio_B=gpu_b(E, nb) / te, values_per_row=vals / float(f["o_K"]))
    return [best[g] for g in sorted(best, key=lambda g: best[g]["orig_edges"])]


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w") as f:
        k = list(rows[0])
        f.write(",".join(k) + "\n")
        for r in rows:
            f.write(",".join(f"{r[x]:.6g}" if isinstance(r[x], float) else str(r[x]) for x in k) + "\n")


KEYS = ("kernel_ratio_A", "kernel_ratio_B", "e2e_grg_ratio_A", "e2e_grg_ratio_B", "e2e_full_ratio_A", "e2e_full_ratio_B")


def boundary_lines(rows, d):
    """For the summary: per level count, where the wafer is faster along the edge axis (points that fit only).
    'W all' / 'G all' = the wafer / the GPU everywhere on the grid; 'W>=x' = the wafer from x edges up;
    'W<=x' = the wafer up to x edges (the ratio is not monotone in the edges for model B); several crossings are
    joined by ' '."""
    out = {}
    for key in KEYS:
        by = {}
        for r in rows:
            if r["d"] == d and r["fits"]:
                by.setdefault(r["levels"], []).append((r["edges"], r[key] >= 1.0))
        b = {}
        for L, pts in by.items():
            pts.sort()
            if all(w for _, w in pts):
                b[L] = "W all"
            elif not any(w for _, w in pts):
                b[L] = "G all"
            else:
                seg = []
                for (e0, w0), (e1, w1) in zip(pts[:-1], pts[1:]):
                    if w0 != w1:
                        seg.append(f"W>={e1:.2g}" if w1 else f"W<={e0:.2g}")
                b[L] = " ".join(seg)
        out[key] = b
    return out


def plot(rows, grgs, d, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    INK, INK2, GRIDC, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    # diverging: red arm (GPU faster) | neutral gray (within 2x: inside the GPU model's own uncertainty) | blue arm
    COLS = ["#9e1f20", "#ec4647", "#f7b5b5", "#efefef", "#9dc8f7", "#338ced", "#0f4a96"]
    EDGES = [-9, -2, -1, -np.log10(2), np.log10(2), 1, 2, 9]
    LABELS = ["GPU > 100x", "GPU 10-100x", "GPU 2-10x", "within 2x", "wafer 2-10x", "wafer 10-100x", "wafer > 100x"]
    cmap, norm = ListedColormap(COLS), BoundaryNorm(EDGES, len(COLS))
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
                         "font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.edgecolor": AXIS, "axes.linewidth": 0.8})
    sel = [r for r in rows if r["d"] == d]
    Ls = sorted({r["levels"] for r in sel})
    Es = sorted({r["edges"] for r in sel})
    li, ei = {v: i for i, v in enumerate(Ls)}, {v: i for i, v in enumerate(Es)}
    panels = [("kernel_ratio_A", "Kernel only · GPU model A (rate)"),
              ("e2e_grg_ratio_A", "One solve end to end, GRG-like vectors · A"),
              ("e2e_full_ratio_A", "One solve end to end, full vectors · A"),
              ("kernel_ratio_B", "Kernel only · GPU model B (blocks + edges)"),
              ("e2e_grg_ratio_B", "One solve end to end, GRG-like vectors · B"),
              ("e2e_full_ratio_B", "One solve end to end, full vectors · B")]
    fig, axs = plt.subplots(2, 3, figsize=(14.5, 8.6), sharex=True, sharey=True)
    fig.patch.set_facecolor("#ffffff")
    for ax, (key, title) in zip(axs.ravel(), panels):
        Z = np.full((len(Ls), len(Es)), np.nan)
        Fz = np.zeros((len(Ls), len(Es)))
        for r in sel:
            Z[li[r["levels"]], ei[r["edges"]]] = np.log10(r[key])
            Fz[li[r["levels"]], ei[r["edges"]]] = r["fits"]
        ax.set_facecolor("#ffffff")
        Zfit = np.where(Fz > 0, Z, np.nan)                 # no ratio where the system does not fit the wafer
        ax.pcolormesh(Es, Ls, np.ma.masked_invalid(Zfit), cmap=cmap, norm=norm, shading="nearest", rasterized=True)
        ax.contourf(Es, Ls, np.where(np.isnan(Z), np.nan, 1 - Fz), levels=[0.5, 1.5], colors="none", hatches=["////"])
        ax.contour(Es, Ls, np.where(np.isnan(Z), 1.0, Fz), levels=[0.5], colors=AXIS, linewidths=0.8)
        ax.contour(Es, Ls, np.where(Fz > 0, Z, np.nan), levels=[0.0], colors=INK, linewidths=2.0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(2, 1e4)
        ax.set_xlim(1e5, 1e10)
        ax.set_title(title, loc="left", fontsize=10, color=INK, pad=6)
        ax.grid(True, which="major", color=GRIDC, linewidth=0.5)
        ax.set_axisbelow(False)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        if key in grgs[0]:                                  # the GRGs as run: the fill is the genome's own ratio class
            fc = [COLS[int(np.clip(np.digitize(np.log10(g[key]), EDGES) - 1, 0, len(COLS) - 1))] for g in grgs]
            ax.scatter([g["orig_edges"] for g in grgs], [g["orig_levels"] for g in grgs], s=64, facecolor="#ffffff", edgecolor="#ffffff",
                       linewidth=3.2, zorder=5)
            ax.scatter([g["orig_edges"] for g in grgs], [g["orig_levels"] for g in grgs], s=52, facecolor=fc, edgecolor=INK,
                       linewidth=1.1, zorder=6)
            for g in grgs:
                if g["genome"] in ("chr21", "chr1", "chr2"):
                    ax.annotate(f"{g['genome']}  {g[key]:.0f}x" if g[key] >= 10 else f"{g['genome']}  {g[key]:.1f}x",
                                (g["orig_edges"], g["orig_levels"]), textcoords="offset points",
                                xytext={"chr21": (-8, -15), "chr1": (9, -14)}.get(g["genome"], (8, 7)),
                                ha="right" if g["genome"] == "chr21" else "left",
                                fontsize=8.5, color=INK, zorder=7,
                                bbox=dict(boxstyle="round,pad=0.15", facecolor="#ffffff", edgecolor="none", alpha=0.9))
    for ax in axs[1]:
        ax.set_xlabel("edges (nonzeros of the system)")
    for ax in axs[:, 0]:
        ax.set_ylabel("levels")
    handles = [Patch(facecolor=c_, edgecolor=AXIS, linewidth=0.5, label=l_) for c_, l_ in zip(COLS, LABELS)]
    handles.append(Patch(facecolor="#ffffff", edgecolor=INK, hatch="////", linewidth=0.5, label="does not fit one wafer"))
    handles.append(plt.Line2D([], [], color=INK, linewidth=2.0, label="parity (equal time)"))
    handles.append(plt.Line2D([], [], marker="o", linestyle="none", markerfacecolor="#ffffff", markeredgecolor=INK, markersize=7,
                              label="the 12 GRGs as run (fill = own ratio)"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8.5, handlelength=1.6, columnspacing=1.6,
               bbox_to_anchor=(0.5, 0.068))
    fig.suptitle(f"Sparse triangular solve: one WSE-3 against one A100, time ratio (system of {d:g} edges per row, levels of equal size)",
                 x=0.012, ha="left", fontsize=11.5, color=INK, y=0.985)
    fig.text(0.012, 0.010,
             "Background: the system as given, a round per level. Wafer = statistics model fitted on the GRG builds (10-17 levels, 28-6,400 rows per lane and level), "
             "extrapolated elsewhere; end to end = one solve at a time, 16 channels,\n"
             "0.3 (GRG-like) or 2 (full) values on the link per row. GPU = Mikado on an A100, graph and vectors resident: one measured single-chromosome point "
             "(chr1 UP, 43.2 ms); A = that point as a rate, B = an assumed per-block + per-edge split.\n"
             "Markers: the GRGs as run (the wafer solves the reduced system, 10-17 levels; chip cycles of record), at the original graph's edges and levels. "
             "Gray = within 2x, the spread between A and B on the GRGs.",
             fontsize=7.6, color=INK2, ha="left", va="bottom", linespacing=1.35)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.925, bottom=0.185, wspace=0.06, hspace=0.17)
    fig.savefig(path, dpi=170, facecolor="#ffffff")
    plt.close(fig)


def main():
    out = _opt("--out", HERE)
    d0 = float(_opt("--d", "10"))
    nopng = "--no-png" in sys.argv
    c = SM.constants()
    ds = sorted({5.0, 10.0, 50.0, d0})
    rows, Ls, Es = grid(c, ds)
    write_csv(f"{out}/gpu_map_grid.csv", rows)
    grgs = grg_table(c)
    write_csv(f"{out}/gpu_map_grgs.csv", grgs)
    print(f"wafer model constants: {c}")
    print(f"wafer I/O outside the kernel, one solve at a time: {IO_FIX * 1e3:.3f} ms + {IO_SLOPE * 1e3:.4f} ms per MB ({BYTES_PER_VALUE} B per value)")
    print(f"GPU: model A {R_A / 1e9:.2f} G edges/s; model B {T_BLK * 1e6:.1f} us per block + {R_E / 1e9:.1f} G edges/s (split ASSUMED)")
    print(f"clock: {CLOCK_MEAS / 1e6:.0f} MHz (measured); capacity: {CAP_E:.3g} nonzeros (HW), {CAP_L} levels (est.)")
    print("\nthe GRGs (wafer: the fastest square build of record, reduced system; GPU: the original graph):")
    print(f"{'genome':7s} {'edges':>11s} {'lvls':>4s} {'blk':>4s} | {'cycles':>8s} {'model':>8s} {'kernel':>7s} {'e2e':>6s} {'val/row':>7s} | {'GPU A':>6s} {'GPU B':>6s} | kernel x A / B | e2e x A / B")
    for g in grgs:
        print(f"{g['genome']:7s} {g['orig_edges']:11d} {g['orig_levels']:4d} {g['orig_blocks']:4d} | {g['wafer_cycles']:8.0f} {g['stat_model_cycles']:8.0f} "
              f"{g['wafer_kernel_ms']:7.3f} {g['wafer_e2e_ms']:6.2f} {g['values_per_row']:7.2f} | {g['gpu_A_ms']:6.1f} {g['gpu_B_ms']:6.1f} | {g['kernel_ratio_A']:5.0f} / {g['kernel_ratio_B']:5.0f}  | "
              f"{g['e2e_grg_ratio_A']:4.1f} / {g['e2e_grg_ratio_B']:4.1f}")
    print("\nwhere the wafer is faster, by levels (edges of the system; W all / G all = everywhere on the grid, 1e5 ... 1.1e9 edges;"
          "\nW>=x from x edges up, W<=x up to x edges):")
    for d in ds:
        b = boundary_lines(rows, d)
        print(f"d = {d:g} edges per row")
        print("  levels |     kernel A |     kernel B |    e2e grg A |        e2e grg B |   e2e full A |       e2e full B")
        for L in (2, 5, 10, 20, 50, 100, 200, 501, 1000, 2000):
            Lq = int(min(Ls, key=lambda x: abs(x - L)))
            v = [b[k].get(Lq, "-") for k in KEYS]
            print(f"  {Lq:6d} | {v[0]:>12s} | {v[1]:>12s} | {v[2]:>12s} | {v[3]:>16s} | {v[4]:>12s} | {v[5]:>16s}")
    if not nopng:
        try:
            plot(rows, grgs, d0, f"{out}/gpu_map.png")
            print(f"wrote {out}/gpu_map.png")
        except ImportError as e:
            print("no matplotlib, csv only:", e)
    print(f"wrote {out}/gpu_map_grid.csv ({len(rows)} points), {out}/gpu_map_grgs.csv ({len(grgs)} genomes)")


if __name__ == "__main__":
    main()
