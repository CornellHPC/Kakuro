#!/usr/bin/env python3
"""
test_aux_host.py — host-only checks of the auxiliary-column DLD kernel (layout_aux.csl, pe_program_aux.csl).

 1. routes: aux_geom.check on a set of grid sizes (one config per PE and color, one sender per receive queue, every
    class PE's row stream reaches R, R reaches D, the multicast reaches every class PE of its column).
 2. the CSL's formulas: csl_role / csl_routes below are the integer arithmetic of pe_program_aux.csl select_role and
    of layout_aux.csl, written out again line by line; they must agree with aux_geom on every PE.
 3. buffers: aux_expand puts the plan's tables on the class columns, zeros on the auxiliary columns except the row
    tables, and aux_contract undoes it.
 4. emulate_aux (the kernel's float32 operation order on the plan's tables) against the float64 reference and
    against the square kernel's emulator, binary and valued, several class maps.

  python3 test_aux_host.py
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE)); sys.path.insert(0, _HERE)

import aux_geom as ag                                                                                   # noqa: E402
from dld_matrix import build_system, reference_solve_N, scale_solve_N                                    # noqa: E402
from dld_plan import (classes_for, rounds_for, plan_dld, build_buffers, emulate, emulate_aux, gather_y,  # noqa: E402
                      aux_cols, aux_expand, aux_contract, aux_width, default_G, AUX_LANE_TABLES)

EAST, WEST, RAMP, NORTH, SOUTH = ag.EAST, ag.WEST, ag.RAMP, ag.NORTH, ag.SOUTH


def csl_role(px, py, W, S, GA):
    """pe_program_aux.csl select_role(), same statements. Returns what the program sets."""
    GPU = GA + 1
    MU = (W - 2) // GPU + 2

    def is_aux(x):
        return (x == W - 1) or (x % GPU == 0)

    def aux_west(x):
        return MU - 1 if x == W - 1 else x // GPU

    def aux_col(k):
        return W - 1 if k == MU - 1 else k * GPU

    xd = py + py // GA + 1
    sd = aux_west(xd)
    dw = xd - aux_col(sd)
    de = aux_col(sd + 1) - xd
    r = sd if dw <= de else sd + 1
    xr = aux_col(r)
    if is_aux(px):
        k = aux_west(px)
        if k == r:
            in_w = r >= 1
            in_e = r + 2 <= MU
            lw = "L0" if (r + 1) % 2 == 0 else "L1"
            le = "L0" if r % 2 == 0 else "L1"
            if in_w and in_e:
                return dict(kind="aux", out="X", a=lw, b=le, two=True)
            return dict(kind="aux", out="X", a=lw if in_w else le, b=None, two=False)
        if k < r:
            a, b = aux_col(k), aux_col(k + 1)
            nmem = b - a - 1
            if a < xd < b:
                nmem -= 1
            assert nmem >= 1
            ja = "C0" if (nmem - 1) % 2 == 0 else "C1"
            out = "L0" if k % 2 == 0 else "L1"
            if k >= 1:
                return dict(kind="aux", out=out, a=ja, b="L0" if (k + 1) % 2 == 0 else "L1", two=True)
            return dict(kind="aux", out=out, a=ja, b=None, two=False)
        a, b = aux_col(k - 1), aux_col(k)
        nmem = b - a - 1
        if a < xd < b:
            nmem -= 1
        assert nmem >= 1
        ja = "C0" if (nmem - 1) % 2 == 0 else "C1"
        out = "L0" if (k + 1) % 2 == 0 else "L1"
        if k + 2 <= MU:
            return dict(kind="aux", out=out, a=ja, b="L0" if k % 2 == 0 else "L1", two=True)
        return dict(kind="aux", out=out, a=ja, b=None, two=False)
    lpx = px - px // GPU - 1
    if px == xd:
        return dict(kind="D", lpx=lpx)
    s = aux_west(px)
    a, b = aux_col(s), aux_col(s + 1)
    if px < xr:
        q = b - 1 - px
        if px < xd < b:
            q -= 1
    else:
        q = px - a - 1
        if a < xd < px:
            q -= 1
    return dict(kind="member", lpx=lpx, has_in=q > 0, send="C0" if q % 2 == 0 else "C1",
                recv="C1" if q % 2 == 0 else "C0")


def csl_routes(px, py, W, S, GA):
    """layout_aux.csl, same statements: {color: (rx set, tx set)}."""
    GP = GA + 1
    M = (W - 2) // GP + 2
    cpar = lambda q: "C0" if q % 2 == 0 else "C1"              # noqa: E731
    lpar = lambda k: "L0" if k % 2 == 0 else "L1"              # noqa: E731

    def is_aux(x):
        return (x == W - 1) or (x % GP == 0)

    def aux_west(x):
        return M - 1 if x == W - 1 else x // GP

    def aux_col(k):
        return W - 1 if k == M - 1 else k * GP

    out = {}

    def cfg(color, rx, tx):
        assert color not in out, (px, py, color)
        out[color] = (set(rx), set(tx))

    xd = py + py // GA + 1
    sd = aux_west(xd)
    dw = xd - aux_col(sd)
    de = aux_col(sd + 1) - xd
    r = sd if dw <= de else sd + 1
    xr = aux_col(r)
    # the per-PE geometry as the layout writes it out (no helper calls in the PE loop)
    paux = (px == W - 1) or (px % GP == 0)
    ps = M - 1 if px == W - 1 else px // GP
    pa = W - 1 if ps == M - 1 else ps * GP
    pb = W - 1 if ps + 1 >= M - 1 else (ps + 1) * GP
    pw = 0 if ps == 0 else (ps - 1) * GP
    assert paux == is_aux(px) and ps == aux_west(px) and pa == aux_col(ps)
    if paux:
        k = ps
        if k == r:
            if r >= 1:
                cfg(lpar(r + 1), [WEST], [RAMP])
            if r <= M - 2:
                cfg(lpar(r), [EAST], [RAMP])
            cfg("X", [RAMP], [WEST] if xd < xr else [EAST])
        elif k < r:
            a, b = pa, pb
            nmem = (b - a - 1) - (1 if a < xd < b else 0)
            if nmem > 0:
                cfg(cpar(nmem - 1), [EAST], [RAMP])
            if k >= 1:
                cfg(lpar(k - 1), [WEST], [RAMP])
            cfg(lpar(k), [RAMP], [EAST])
        else:
            a, b = pw, pa
            nmem = (b - a - 1) - (1 if a < xd < b else 0)
            if nmem > 0:
                cfg(cpar(nmem - 1), [WEST], [RAMP])
            if k <= M - 2:
                cfg(lpar(k), [EAST], [RAMP])
            cfg(lpar(k + 1), [RAMP], [WEST])
        return out
    west = px < xr
    s = ps
    a, b = pa, pb
    in_seg_d = a < xd < b
    if west:
        cfg(lpar(s), [WEST], [EAST])
    else:
        cfg(lpar(s + 2), [EAST], [WEST])
    if px == xd:
        cfg("X", [EAST] if xd < xr else [WEST], [RAMP])
        up = (b - 1 - px) if west else (px - a - 1)
        if up > 0:
            cfg(cpar(up - 1), [EAST] if west else [WEST], [WEST] if west else [EAST])
    else:
        if west:
            q = (b - 1 - px) - (1 if px < xd < b else 0)
            cfg(cpar(q), [RAMP], [WEST])
            if q > 0:
                cfg(cpar(q + 1), [EAST], [RAMP])
        else:
            q = (px - a - 1) - (1 if a < xd < px else 0)
            cfg(cpar(q), [RAMP], [EAST])
            if q > 0:
                cfg(cpar(q + 1), [WEST], [RAMP])
        if in_seg_d and xd < px < xr:
            cfg("X", [EAST], [WEST])
        if in_seg_d and xr < px < xd:
            cfg("X", [WEST], [EAST])
    cy = px - px // GP - 1
    if S > 1:
        if py == cy:
            cfg("BC", [RAMP], [SOUTH] if py == 0 else [NORTH] if py == S - 1 else [NORTH, SOUTH])
        elif py < cy:
            cfg("BC", [SOUTH], [RAMP] if py == 0 else [RAMP, NORTH])
        else:
            cfg("BC", [NORTH], [RAMP] if py == S - 1 else [RAMP, SOUTH])
    return out


def check_formulas(W, g):
    G = ag.Geom(W, g)
    S = G.S
    assert (W - 2) // (g + 1) + 2 == G.m
    for y in range(S):
        for x in range(W):
            ro, cr = G.role(x, y), csl_role(x, y, W, S, g)
            if ro["kind"] == "R":
                both = ro["in_w"] and ro["in_e"]
                exp = dict(kind="aux", out="X", a=ro["cw"] if ro["in_w"] else ro["ce"], b=ro["ce"] if both else None, two=both)
            elif ro["kind"] == "aux":
                assert ro["has_seg"]
                exp = dict(kind="aux", out=ro["cout"], a=ro["cseg"], b=ro["clead"], two=ro["has_lead"])
            elif ro["kind"] == "D":
                exp = dict(kind="D", lpx=G.cls[x])
            else:
                exp = dict(kind="member", lpx=G.cls[x], has_in=ro["has_in"], send=ro["csend"], recv=ro["crecv"])
            assert cr == exp, (W, g, x, y, cr, exp)
            want = {c: (set(rx), set(tx)) for c, rx, tx in G.routes(x, y)}
            got = csl_routes(x, y, W, S, g)
            assert got == want, (W, g, x, y, got, want)
    return S


def check_buffers_and_emulator(preset, W, g, cls_mode, val_seed=None, chunk=64, x_homes="legacy", packnz=True):
    cols = aux_cols(W, g)
    S = len(cols)
    cfg = dict(preset=preset, seed=0, val_seed=val_seed)
    sysd = build_system(cfg)
    N, d, height = sysd["N"], sysd["d"], sysd["height"]
    pi, _ = classes_for(N, height, S, cls_mode)
    rnd = rounds_for(N, pi, height, "round")
    pl = plan_dld(N, pi, rnd, S, chunk, default_G(S), valued=sysd["valued"], x_homes=x_homes, packnz=packnz)
    rng = np.random.default_rng(1)
    b = rng.random(sysd["K"])
    if sysd["valued"]:
        b = b * np.where(rng.random(sysd["K"]) < 0.5, -1.0, 1.0)
    bt = (b / d).astype(np.float32)
    bufs = build_buffers(pl, bt)
    auxc = np.setdiff1d(np.arange(W), cols)
    for name, (flat, L) in bufs.items():
        e = aux_expand(name, flat, L, S, cols, W)
        assert np.array_equal(aux_contract(e, L, S, cols, W), flat), name
        ea = e.reshape(L, W, S)[:, auxc, :]
        if name in AUX_LANE_TABLES:
            ref_rows = flat.reshape(L, S, S)
            assert (ref_rows == ref_rows[:, :1, :]).all(), f"{name} is not the same on every PE of a row"
            assert np.array_equal(ea, np.broadcast_to(ref_rows[:, :1, :], ea.shape)), name
        else:
            assert not ea.any(), name
    ya = gather_y(pl, emulate_aux(pl, bufs, W, g)).astype(np.float64)
    ys = gather_y(pl, emulate(pl, bufs)).astype(np.float64)
    ref = reference_solve_N(N, height, bt.astype(np.float64))[pl.y_sel]
    scale = scale_solve_N(N, height, bt.astype(np.float64))[pl.y_sel]
    err = float((np.abs(ya - ref) / np.maximum(1.0, scale)).max())
    dsq = float((np.abs(ya - ys) / np.maximum(1.0, scale)).max())
    assert err < 1e-4, (preset, W, g, cls_mode, err)
    return S, pl.NR, err, dsq


def check_reduce_latency(W, g, lanes=40, sources=60, seed=0):
    """sched_study.aux_reduce_latency (the model's closed form of the reduce path) against a hop-by-hop walk over the
    roles of aux_geom: class chain to the far auxiliary PE, auxiliary chain to the join, join to the diagonal."""
    import sched_study as ss
    lay = ss.make_layout(f"aux:{W}:{g}")
    G = ag.Geom(W, g)
    assert list(lay.aux_cols) == G.aux and list(lay.gamma) == G.cols
    rng = np.random.default_rng(seed)
    n = 0
    for y in sorted(set(list(rng.integers(0, G.S, lanes)) + [0, G.S - 1, min(g // 2, G.S - 1), min(g, G.S - 1)])):
        xd, r, xr = G.lane(int(y))
        for c in sorted(set(list(rng.integers(0, G.S, sources)) + [max(y - 1, 0), min(y + 1, G.S - 1)])):
            if c == y:
                continue
            x = G.cols[int(c)]
            ro = G.role(x, int(y))
            assert ro["kind"] == "member"
            step = -1 if ro["to"] == ag.WEST else 1
            ce = rt = 0
            xx = x
            while True:                                  # the class chain, away from the join
                xx += step
                if G.is_aux[xx]:
                    ce += 1
                    break
                if xx == xd:
                    rt += 1                              # the diagonal's router passes the chain
                else:
                    ce += 1
            while xx != xr:                              # the auxiliary chain back to the join
                xx -= step
                rt += 1
                if G.is_aux[xx]:
                    ce += 1
            rt += abs(xr - xd)                           # join to diagonal
            ce += 1                                      # the diagonal's receive
            want = max(ss.H_HOP * ce + ss.H_ROUTER * rt - ss.SEG_MEAN, 0.0)
            got = float(ss.aux_reduce_latency(lay, np.array([int(c)]), np.array([int(y)]))[0])
            assert abs(want - got) < 1e-6, (W, g, int(y), int(c), want, got)
            n += 1
    return n


def main():
    sizes = ((6, 2), (7, 2), (8, 3), (9, 3), (10, 4), (16, 3), (16, 4), (17, 5), (32, 5), (33, 7), (64, 7), (65, 8),
             (96, 9), (129, 12))
    for W, g in sizes:
        ag.check(W, g)
    print(f"1. routes consistent on {len(sizes)} grids (aux_geom.check)  PASS")
    n = 0
    for W, g in sizes + ((755, 28),):
        try:
            aux_cols(W, g)
        except AssertionError:
            continue                                   # a one-PE segment: not a legal kernel size
        check_formulas(W, g)
        n += 1
    print(f"2. the CSL's role and route formulas agree with aux_geom on every PE of {n} grids (755 x 728 included)  PASS")
    rows = []
    for preset, W, g, cm, vs, xh, pk in (("tiny", 8, 3, "cyclic", None, "legacy", True),      # byte offsets only
                                         ("tiny", 8, 3, "tail", None, "legacy", True),
                                         ("tiny", 10, 4, "tail", 1, "legacy", True),
                                         ("small", 16, 4, "cyclic", None, "legacy", True),
                                         ("small", 16, 4, "tail", None, "balanced", True),
                                         ("small", 16, 3, "tail", 3, "balanced", True),
                                         ("small", 33, 7, "tail", None, "legacy", True)):
        S, NR, err, dsq = check_buffers_and_emulator(preset, W, g, cm, vs, x_homes=xh, packnz=pk)
        rows.append((preset, W, g, S, cm, "valued" if vs is not None else "binary", xh, NR, err, dsq))
    for r in rows:
        print(f"   {r[0]:5s} W {r[1]:2d} g {r[2]} S {r[3]:2d} {r[4]:6s} {r[5]:6s} x homes {r[6]:8s} rounds {r[7]:2d}: "
              f"aux emulator vs reference {r[8]:.2e}, vs square emulator {r[9]:.2e}")
    print("3. aux_expand / aux_contract: class columns keep their tables, auxiliary columns hold only the row tables  PASS")
    print("4. emulate_aux (kernel order: chains away from R, joins on auxiliary PEs, D adds its own part last) "
          "matches the float64 reference on every case  PASS")
    assert aux_width(728, 28) == 755
    n = sum(check_reduce_latency(W, g) for W, g in ((33, 7), (129, 12), (755, 28), (755, 14), (755, 7)))
    print(f"5. the model's reduce latency (sched_study.aux_reduce_latency) equals a walk over the route roles on "
          f"{n} (lane, source) pairs of 5 grids  PASS")
    import gen_layout_auxt
    src = open(os.path.join(_HERE, "layout_aux.csl")).read()
    dst = open(os.path.join(_HERE, "layout_auxt.csl")).read()
    assert dst == gen_layout_auxt.transpose(src), "layout_auxt.csl is out of date: run gen_layout_auxt.py"
    m = gen_layout_auxt.SWAP
    assert all(m[m[d]] == d for d in m) and {m["WEST"], m["EAST"]} == {"NORTH", "SOUTH"}      # a mirror on the diagonal
    print("6. layout_auxt.csl (auxiliary rows) is layout_aux.csl mirrored on the diagonal (gen_layout_auxt.py)  PASS")
    print("ALL PASS")


if __name__ == "__main__":
    main()
