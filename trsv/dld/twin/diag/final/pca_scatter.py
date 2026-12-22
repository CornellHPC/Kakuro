#!/usr/bin/env python3
"""pca_scatter.py <scores.npz> <out.png> [--bins 240]: the PC1-PC2 plane of the samples, float64 reference beside the
wafer, from the scores pca_numerics.py --dump wrote (sr, sw: samples x 2, the wafer's signs set to the reference's;
score = eigenvector entry times the square root of its eigenvalue). Two density maps on the same axes and bins, the
largest coordinate difference in the title. A density map, not points: 400,000 to 1,000,000 samples overplot.
Also the figure code of pca_numerics.py --fig (it imports scatter from here)."""
import sys

import numpy as np

def scatter(sr, sw, name, cos2, bins, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
    # one hue, light to dark (magnitude = samples in a bin); empty bins stay the surface
    ramp = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    ramp.set_bad("#ffffff")
    span = sr.max(axis=0) - sr.min(axis=0)
    dmax = np.abs(sw - sr).max(axis=0) / span
    lo, hi = np.minimum(sr.min(axis=0), sw.min(axis=0)), np.maximum(sr.max(axis=0), sw.max(axis=0))
    pad = 0.03 * (hi - lo)
    ex = [np.linspace(lo[i] - pad[i], hi[i] + pad[i], bins + 1) for i in (0, 1)]
    hr = np.histogram2d(sr[:, 0], sr[:, 1], bins=ex)[0].T
    hw = np.histogram2d(sw[:, 0], sw[:, 1], bins=ex)[0].T
    norm = LogNorm(vmin=1, vmax=max(hr.max(), hw.max(), 2))
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6, "font.family": "sans-serif"})
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.25), sharex=True, sharey=True, constrained_layout=True)
    for ax, h, t in ((axs[0], hr, "Float64 reference"), (axs[1], hw, "Wafer (float32)")):
        im = ax.pcolormesh(ex[0], ex[1], np.ma.masked_equal(h, 0), cmap=ramp, norm=norm, rasterized=True, linewidth=0)
        ax.set_title(t, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("PC1 score")
        ax.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=2.5, width=0.6)
    axs[0].set_ylabel("PC2 score")
    cb = fig.colorbar(im, ax=axs, shrink=0.9, pad=0.02)
    cb.set_label("samples per bin", color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2.5, width=0.6)
    fig.suptitle(f"{name}: {sr.shape[0]:,} samples; largest score difference {dmax[0]:.1e} (PC1), {dmax[1]:.1e} (PC2) "
                 f"of the axis range", fontsize=8.5, color=INK, x=0.01, ha="left")
    fig.savefig(out, dpi=300, facecolor="#ffffff")
    print(f"\nNUM_SCATTER,name={name},file={out},bins={bins},max_diff_pc1_of_range={dmax[0]:.3e},"
          f"max_diff_pc2_of_range={dmax[1]:.3e},cos_pc1={cos2[0]:.9f},cos_pc2={cos2[1]:.9f}")


if __name__ == "__main__":
    bins = int(sys.argv[sys.argv.index("--bins") + 1]) if "--bins" in sys.argv else 240
    d = np.load(sys.argv[1], allow_pickle=True)
    scatter(d["sr"], d["sw"], str(d["name"]), d["cos2"], bins, sys.argv[2])
