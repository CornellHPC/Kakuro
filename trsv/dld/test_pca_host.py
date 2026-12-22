#!/usr/bin/env python3
"""
test_pca_host.py — host checks of the PCA on the wafer (kernel NPC > 0, dld_pca.py), no SDK:

  1. same homes as the kernel needs them (dld_pca.check_paired) on a fused --same-homes plan
  2. one step: the solve by the device-order emulator (dld_plan.emulate) = K x of the float64 operator; the step's
     all-reduce and projection in the kernel's float32 order (emulate_step) against float64, elementwise, with
     stored components (nf = 0 and nf = 2), and pca_project (no operator)
  3. the PCA as the wafer runs it (float32 operator, float32 step): top components with deflation against the dense
     float64 eigenpairs of P K P (eigenvalue, cosine, residual), the standardized weights included
  4. compile_dld.py --pca refuses builds without same homes

  python3 test_pca_host.py
"""
import os
import sys
import tempfile

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE)); sys.path.insert(0, _HERE)
from dld_matrix import build_system                                                     # noqa: E402
from dld_plan import classes_for, rounds_for, plan_dld, build_buffers, emulate, paired_homes   # noqa: E402
from dld_io import DevIO                                                                 # noqa: E402
import dld_pca as dp                                                                     # noqa: E402

f32 = np.float32


def fused_same(K1, leaves, S, chunk=64, scale="counts", seed=3, levels=8):
    """A fused --same-homes plan (as test_io_host.same_case). scale: 'counts' (mutation counts per node), 'std'
    (standardized weights from the counts), or None (D = 1)."""
    base = dict(preset=None, K=K1, levels=levels, leaves=leaves, b1=28.0, file=None, cutoffs=None, seed=seed,
                val_seed=None, general=None, contract=False, val_lo=0.5, val_hi=1.5, diag_lo=1.0, diag_hi=2.0)
    Kh = build_system(dict(base))["K"]
    rng = np.random.default_rng(31 + seed)
    with tempfile.TemporaryDirectory() as td:
        op = os.path.join(td, "outputs.npy")
        mut = np.flatnonzero(rng.random(Kh) < 0.6)
        np.save(op, mut)
        cfg = dict(base, outputs=op)
        sU, sD = build_system(cfg), build_system(dict(cfg, down=True))
        fs = None
        if scale is not None:
            cnt = np.zeros(Kh)
            cnt[mut] = np.where(rng.random(len(mut)) < 0.75, 1.0, rng.integers(2, 5, len(mut)))
            if scale == "std":
                cnt, _info = dp.std_weights(sU, cnt)
            fs = os.path.join(td, "w.npy")
            np.save(fs, cnt)
        sysd = build_system(dict(cfg, fused=True, fused_scale=fs))
    N, K = sysd["N"], sysd["K"]
    pu, _ = classes_for(sU["N"], sU["height"], S, "tail")
    pd, _ = classes_for(sD["N"], sD["height"], S, "tail")
    ru, rd = rounds_for(sU["N"], pu, sU["height"], "round"), rounds_for(sD["N"], pd, sD["height"], "round")
    pi = np.concatenate([pu, pd])
    rnd = np.concatenate([ru, int(ru.max()) + 1 + rd])
    pair = K - 1 - np.arange(K, dtype=np.int64)
    pi2, rnd2, info = paired_homes(N, pi, rnd, S, sysd["y_rows"], pair, slack=1)
    a0, k = info["range"]
    pl = plan_dld(N, pi2, rnd2, S, chunk, x_homes="paired", y_homes="paired", y_pair=pair, valued=sysd["valued"],
                  y_rows=sysd["y_rows"], b_rows=sysd.get("b_rows"), b_sources=True, packnz=True)
    pl.y_range = pl.x_range = (a0, k)
    return sysd, pl


def words(pl, xr, vals, L=None):
    """Values on the samples (xr order) -> (MAX_X, n) words of x_local."""
    L = pl.MAX_X if L is None else L
    w = np.zeros((L, pl.n_pes), dtype=f32)
    w[np.asarray(pl.x_idx)[xr], np.asarray(pl.x_pe)[xr]] = vals
    return w


def unwords(pl, xr, w):
    return w[np.asarray(pl.x_idx)[xr], np.asarray(pl.x_pe)[xr]]


def project64(y, V, nf):
    u = y - y.mean()
    for i in range(nf):
        u = u - (u @ V[:, i]) * V[:, i]
    return u / np.linalg.norm(u)


def step_case(K1, leaves, S, scale, seed):
    sysd, pl = fused_same(K1, leaves, S, scale=scale, seed=seed)
    io = DevIO(pl)
    xr, _outr = dp.check_paired(pl, io)
    op = dp.FusedOp(sysd["N"], sysd["height"], xr)
    n, G = len(xr), pl.G
    own = dp.own_words(pl)
    rng = np.random.default_rng(7 + seed)
    ok = True
    # two stored components: orthonormal and orthogonal to the ones vector (as the found PCs are)
    Q, _ = np.linalg.qr(np.column_stack([np.ones(n), rng.standard_normal((n, 2))]))
    V = Q[:, 1:3]
    pcs = np.stack([words(pl, xr, V[:, i].astype(f32)) for i in range(2)])
    for nf in (0, 2):
        x0 = rng.standard_normal(n).astype(f32)
        # pca_project: x <- normalize(Q x), no operator
        xw = words(pl, xr, x0)
        xp, hist, _g = dp.emulate_step(S, G, own, xw, None, pcs, nf, f32(1.0 / n), src_x=True)
        ref = project64(x0.astype(np.float64), V, nf)
        e_proj = float(np.abs(unwords(pl, xr, xp) - ref).max() / np.abs(ref).max())
        # the solve on the projected vector: device order emulator vs float64 K
        xin = unwords(pl, xr, xp)
        bt = np.zeros(pl.K, dtype=f32)
        bt[xr] = xin
        yflat = emulate(pl, build_buffers(pl, bt)).reshape(pl.MAX_Y, pl.n_pes)
        y64 = op(xin.astype(np.float64))
        yv = yflat[np.asarray(pl.y_local_idx), np.asarray(pl.y_pe)]       # pl.y_sel order
        ypos = np.full(pl.K, -1)
        ypos[np.asarray(pl.y_sel)] = np.arange(len(pl.y_sel))
        y_dev = yv[ypos[pl.K - 1 - xr]]
        e_solve = float(np.abs(y_dev - y64).max() / np.abs(y64).max())
        # the step: all-reduce + projection (float32, kernel order) vs float64
        xs, hist, g = dp.emulate_step(S, G, own, xp, yflat, pcs, nf, f32(1.0 / n))
        ref = project64(y64, V, nf)
        got = unwords(pl, xr, xs)
        e_step = float(np.abs(got - ref).max() / np.abs(ref).max())
        rq64 = float(xin.astype(np.float64) @ y64 / (xin.astype(np.float64) @ xin.astype(np.float64)))
        e_rq = abs(float(hist[0, 0]) - rq64) / abs(rq64)
        spread = float(np.abs(g - g[:, :1]).max() / np.abs(g).max())       # PE columns' totals: last bits only
        good = e_proj < 1e-5 and e_solve < 1e-5 and e_step < 1e-4 and e_rq < 1e-5 and spread < 1e-5
        ok &= good
        print(f"  one step, K={pl.K:,} ({n} samples) S={S} weights {scale} nf={nf}: project {e_proj:.1e}, solve "
              f"(emulator vs float64) {e_solve:.1e}, step {e_step:.1e}, Rayleigh {e_rq:.1e}, totals across PE "
              f"columns differ by {spread:.1e} -> {'PASS' if good else 'FAIL'}")
    return ok


def pca_case(K1, leaves, S, scale, seed, npc=4, iters=400, tol=1e-6):
    """The wafer's algorithm with a float32 operator (float64 K rounded) and the float32 step: npc components."""
    sysd, pl = fused_same(K1, leaves, S, scale=scale, seed=seed)
    io = DevIO(pl)
    xr, _ = dp.check_paired(pl, io)
    op = dp.FusedOp(sysd["N"], sysd["height"], xr)
    n, G = len(xr), pl.G
    own = dp.own_words(pl)
    M = np.column_stack([op(e) for e in np.eye(n)])
    J = np.eye(n) - 1.0 / n
    lam, vec = np.linalg.eigh(J @ M @ J)
    o = np.argsort(lam)[::-1]
    lam, vec = lam[o], vec[:, o]
    rng = np.random.default_rng(100 + seed)
    pcs = np.zeros((npc, pl.MAX_Y, pl.n_pes), dtype=f32)
    ok = True
    out = []
    for j in range(npc):
        xw = words(pl, xr, rng.standard_normal(n).astype(f32))
        xw, _h, _g = dp.emulate_step(S, G, own, xw, None, pcs, j, f32(1.0 / n), src_x=True)
        last, it = None, 0
        for it in range(1, iters + 1):
            xin = unwords(pl, xr, xw).astype(np.float64)
            y = op(xin).astype(f32)                         # float32 operator output
            yw = words(pl, xr, y, L=pl.MAX_Y)                # same homes: output word = input word
            xw, h, _g = dp.emulate_step(S, G, own, xw, yw, pcs, j, f32(1.0 / n))
            rq = float(h[0, 0])
            if last is not None and abs(rq - last) <= tol * abs(rq):
                break
            last = rq
        pcs[j] = xw
        v = unwords(pl, xr, xw).astype(np.float64)
        cos = abs(v @ vec[:, j]) / np.linalg.norm(v)
        lrel = abs(rq - lam[j]) / lam[j]
        res = np.linalg.norm(J @ M @ J @ v - rq * v) / (rq * np.linalg.norm(v))
        gap = lam[j + 1] / lam[j] if j + 1 < n else 0
        good = lrel < 1e-4 and res < 2e-2          # the cosine is ill-conditioned where two eigenvalues are close (gap)
        ok &= good
        out.append(f"PC{j + 1} {it} steps lam rel {lrel:.1e} cos {cos:.6f} resid {res:.1e} (gap {gap:.3f})")
    print(f"  PCA, K={pl.K:,} ({n} samples) S={S} weights {scale}: " + "; ".join(out) + f" -> {'PASS' if ok else 'FAIL'}")
    return ok


def mirror_reference_rows():
    from scipy.sparse import csr_matrix

    parent = np.array([3, 3, 4, 5, 5, 6, 6, 7])
    child = np.array([0, 1, 2, 1, 2, 3, 4, 6])
    dense = np.zeros((8, 8))
    dense[parent, child] = [0.5, -2.0, 1.25, 2.0, 1.0, 1.0, -0.75, 3.0]
    height = np.array([0, 0, 0, 1, 1, 1, 2, 3])
    sample = np.array([2, 0, 1])
    mut = np.array([2, 4, 6, 7])
    weights = np.zeros(8)
    weights[mut] = [2.5, 1.0, -1.5, 0.0]
    graph = np.linalg.solve(np.eye(8) - dense, np.eye(8)[:, sample])
    expected = graph.T @ (weights[:, None] * graph)
    for order in (np.arange(8), np.array([5, 0, 3, 7, 2, 6, 1, 4])):
        inverse = np.argsort(order)
        op = dp.make_mirror_op(csr_matrix(dense[np.ix_(order, order)]), height[order],
                               inverse[sample], inverse[mut], weights[order])
        assert type(op) is dp.MirrorOp  # Non-unit paths use the full weighted operator.
        for v in (np.array([-1., 0.5, 3.]), np.zeros(3), np.ones(3)):
            np.testing.assert_array_equal(op(v), expected @ v)
            centered = expected @ (v - v.mean())
            np.testing.assert_allclose(op.centered(v), centered - centered.mean(), atol=1e-13)
    binary = csr_matrix(dense != 0)
    op = dp.make_mirror_op(binary, height, sample, mut, weights)
    ref = dp.MirrorOp(binary, height, sample, mut, weights)
    if isinstance(op, dp.UnitMirrorOp):
        # The reference takes a snapshot. Mutating the source adjacency later must
        # leave both stored directions intact, including empty rows of the transpose.
        reverse = binary.T.tocsr()
        np.testing.assert_array_equal(op.reverse[0], reverse.indptr)
        np.testing.assert_array_equal(op.reverse[1], reverse.indices)
        binary.indices.fill(0)
    vectors = np.random.default_rng(3).standard_normal((11, len(sample)))
    vectors[2] = 0
    vectors[5] = 1
    for count in (1, 4, 7, 11):
        expected = np.stack([ref.centered(v) for v in vectors[:count]])
        np.testing.assert_array_equal(np.stack(list(dp.centered_products(op, vectors[:count]))), expected)
    assert op.calls == ref.calls == 23
    print("  FP64 mirror matches dense solves, unit-weight groups and all trailing components")
    return True


def small_centered_basis():
    class Diagonal:
        n = 12
        weights = np.arange(1, n + 1, dtype=np.float64)

        def __call__(self, x):
            return self.weights * x

    op = Diagonal()
    projection = np.eye(op.n) - np.ones((op.n, op.n)) / op.n
    expected = np.linalg.eigvalsh(projection @ np.diag(op.weights) @ projection)[::-1][:3]
    out = dp.lanczos_host(op, 3, 15, check=15, reorth=6, tol=0, log=None)
    assert out["steps"] == op.n - 1
    np.testing.assert_allclose(out["theta"], expected, rtol=1e-5)
    start = np.random.default_rng(2024).standard_normal(op.n).astype(np.float32)
    cpu = dp.lanczos_host(op, 3, 15, check=8, reorth=6, tol=1e-6, f32ops=False,
                          start=start, check_basis=False)
    assert cpu["orth"] is None and cpu["steps"] == op.n - 1 and max(cpu["est"]) < 1e-6
    np.testing.assert_allclose(cpu["theta"], expected, rtol=1e-12)
    np.testing.assert_allclose(projection @ np.diag(op.weights) @ projection @ cpu["V"],
                               cpu["V"] * cpu["theta"], atol=1e-12)
    print("  centered 12-sample regression: top 3 components from 11 basis vectors")
    return True


def refuse_case():
    import argparse
    import compile_dld as cd
    ap = argparse.ArgumentParser()
    cd.add_plan_args(ap)
    a = ap.parse_args(["--S", "8", "--pca", "4"])
    ok = a.pca == 4
    print(f"  compile_dld.py --pca parses: {'OK' if ok else 'FAIL'}")
    return ok


def main():
    ok = True
    print("=== PCA on the wafer: same homes, one step, the deflated power iteration (host)")
    ok &= step_case(1500, 40, 8, "counts", 3)
    ok &= step_case(6000, 180, 16, "std", 5)
    ok &= pca_case(1500, 40, 8, "counts", 3)
    ok &= pca_case(6000, 180, 16, "std", 5)
    ok &= mirror_reference_rows()
    ok &= small_centered_basis()
    ok &= refuse_case()
    print("\nALL PASS" if ok else "\nSOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
