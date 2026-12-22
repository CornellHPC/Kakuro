#!/usr/bin/env python3
"""pca_numerics.py <wafer components.npz> <reference.npz> [--name NAME] [--k 30] [--fig out.png] [--bins 240] [--dump d.npz]
  --dump: the PC1-PC2 scores of both, for pca_scatter.py <d.npz> <out.png> elsewhere (no matplotlib on the usernode)

The paper's numerics of a PCA run on the wafer (eval-numerics), from the two files a job leaves:
  wafer      run_pca.py --output (pca/out/<job>.npz): lam (k,), vec (samples, k) float32, x_rows
  reference  dld_pca.py ref: lam, vec float64 (ARPACK, tol 1e-10, on the float64 operator), x_rows, resid
Prints (everything in float64: sums over 400,000 float32 entries lose the digits being measured)
  NUM_EIG   relative error of each of the k eigenvalues against the reference (max, median, the worst component)
  NUM_VEC   |cosine| of each component against the reference's, and the cosines of the principal angles between
            the two k-dimensional subspaces (a pair of close eigenvalues may rotate inside its own plane: then
            the component cosines drop while the subspace is the same)
  NUM_REF   which reference it was (its file, its own float64 residuals)
  a table per component
and with --fig the PC1-PC2 plane of the samples, reference beside wafer (score = eigenvector entry times the square
root of its eigenvalue, the wafer's sign set to the reference's): two density maps on the same axes and bins, with the
largest coordinate difference in the title. A density map, not points: 400,000 to 1,000,000 samples overplot.
"""
import argparse
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("wafer")
ap.add_argument("ref")
ap.add_argument("--dump", default=None, help="write the PC1-PC2 scores of both (float64) for pca_scatter.py")
ap.add_argument("--name", default=None)
ap.add_argument("--k", type=int, default=30)
ap.add_argument("--fig", default=None)
ap.add_argument("--bins", type=int, default=240)
a = ap.parse_args()
name = a.name or os.path.basename(a.wafer).replace(".npz", "")

w, r = np.load(a.wafer, allow_pickle=True), np.load(a.ref, allow_pickle=True)
lw, vw = np.asarray(w["lam"], dtype=np.float64), np.asarray(w["vec"], dtype=np.float64)
lr, vr = np.asarray(r["lam"], dtype=np.float64), np.asarray(r["vec"], dtype=np.float64)
k = min(a.k, len(lw), len(lr))
assert vw.shape[0] == vr.shape[0], f"samples differ: wafer {vw.shape}, reference {vr.shape}"
if "x_rows" in w.files and "x_rows" in r.files and not np.array_equal(w["x_rows"], r["x_rows"]):
    # the same samples in another order: put the wafer's rows in the reference's order
    pos = {int(x): i for i, x in enumerate(np.asarray(w["x_rows"]))}
    vw = vw[[pos[int(x)] for x in np.asarray(r["x_rows"])]]
ow, orr = np.argsort(-lw)[:k], np.argsort(-lr)[:k]         # both by decreasing eigenvalue
lw, vw, lr, vr = lw[ow], vw[:, ow], lr[orr], vr[:, orr]
vw = vw / np.linalg.norm(vw, axis=0)
vr = vr / np.linalg.norm(vr, axis=0)

rel = np.abs(lw - lr) / np.abs(lr)
dots = np.einsum("ij,ij->j", vw, vr)
cos = np.abs(dots)
sub = np.linalg.svd(np.linalg.qr(vw)[0].T @ np.linalg.qr(vr)[0], compute_uv=False)     # cosines of principal angles
gap = np.empty(k)
gap[:] = np.inf
if k > 1:
    d = np.abs(np.diff(lr)) / np.abs(lr[:-1])
    gap[:-1] = d
    gap[1:] = np.minimum(gap[1:], d)
jw = int(np.argmax(rel))
print(f"NUM_EIG,name={name},k={k},max_rel={rel.max():.3e},median_rel={np.median(rel):.3e},worst_component={jw + 1},"
      f"lam1_ref={lr[0]:.9e},lam1_wafer={lw[0]:.9e},lamk_ref={lr[-1]:.9e},lamk_wafer={lw[-1]:.9e}")
print(f"NUM_VEC,name={name},k={k},min_cos={cos.min():.9f},cos_ge_0.999999={int((cos >= 0.999999).sum())},"
      f"cos_ge_0.999={int((cos >= 0.999).sum())},subspace_min_cos={sub.min():.9f},"
      f"worst_component={int(np.argmin(cos)) + 1},its_relative_gap={gap[int(np.argmin(cos))]:.3e}")
rs = np.asarray(r["resid"], dtype=np.float64)[orr] if "resid" in r.files else None
print(f"NUM_REF,name={name},file={os.path.basename(a.ref)},samples={vr.shape[0]},components_in_file={len(r['lam'])},"
      f"ref_max_resid={'%.3e' % rs.max() if rs is not None else 'not_in_file'}")
print(f"\n| component | reference eigenvalue | wafer eigenvalue | relative error | cosine | relative gap to neighbour |")
print("|---|---|---|---|---|---|")
for j in range(k):
    print(f"| {j + 1} | {lr[j]:.9e} | {lw[j]:.9e} | {rel[j]:.2e} | {cos[j]:.9f} | {gap[j]:.2e} |")


if (a.fig or a.dump) and k >= 2:
    sg = np.sign(dots[:2])
    sg[sg == 0] = 1.0
    sr = vr[:, :2] * np.sqrt(np.abs(lr[:2]))                    # reference scores
    sw = vw[:, :2] * sg * np.sqrt(np.abs(lw[:2]))               # wafer scores, the reference's signs
    if a.dump:
        np.savez(a.dump, sr=sr, sw=sw, name=name, cos2=cos[:2])
        span = sr.max(axis=0) - sr.min(axis=0)
        dmax = np.abs(sw - sr).max(axis=0) / span
        print(f"\nNUM_SCORES,name={name},dump={a.dump},max_diff_pc1_of_range={dmax[0]:.3e},max_diff_pc2_of_range={dmax[1]:.3e},"
              f"cos_pc1={cos[0]:.9f},cos_pc2={cos[1]:.9f}")
    if a.fig:
        from pca_scatter import scatter
        scatter(sr, sw, name, cos[:2], a.bins, a.fig)
