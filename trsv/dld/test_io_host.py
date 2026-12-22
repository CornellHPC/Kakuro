#!/usr/bin/env python3
"""
test_io_host.py — host-only checks of the per-solve I/O layer (no SDK):

  1. x_cols: balanced b~ homes restricted to the first k PE columns; the emulator's outputs equal the all-columns
     plan's to float32 rounding, and no home lies outside the k columns.
  2. balance_sched: after the swaps no class holds more mask rows than the cap, the rounds are still valid on every
     edge, the rows per (class, round) and the other mask's class counts are unchanged, and the plan on the new
     class map solves exactly (emulator vs the float64 reference).
  3. DOWN (G v = Aᵀ reversed): the adjoint identity <v, x_up> = <z_down, b> in float64, and the emulator on the DOWN
     plan with its b rows on the mutation rows.
  4. DevIO: the region arrays equal the driver's whole-rectangle arrays cut to the region, on the square, the
     auxiliary-column and the turned (auxiliary-row) layouts; the three output orders agree; a full solve through
     pack_x -> emulator -> unpack_y equals gather_y.

  python3 test_io_host.py
"""
import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE)); sys.path.insert(0, _HERE)

from dld_matrix import build_system, reference_solve_N, scale_solve_N, add_matrix_args, matrix_cfg, down_system  # noqa: E402
from dld_plan import (classes_for, rounds_for, plan_dld, build_buffers, emulate, emulate_aux, gather_y, pack_x,  # noqa: E402
                      balance_sched, aux_cols, aux_width, aux_expand)
from dld_io import DevIO                                                                                       # noqa: E402


def system(preset, **kw):
    ap = argparse.ArgumentParser()
    add_matrix_args(ap)
    cfg = matrix_cfg(ap.parse_args(["--preset", preset]))
    cfg.update(kw)
    return build_system(cfg)


def rhs_for(sysd, rows, seed=3):
    rng = np.random.default_rng(seed)
    b = np.zeros(sysd["K"])
    b[rows] = rng.random(len(rows))
    return (b / sysd["d"]).astype(np.float32)


def solve_err(sysd, pl, bt, y):
    ref = reference_solve_N(sysd["N"], sysd["height"], bt.astype(np.float64))
    scale = scale_solve_N(sysd["N"], sysd["height"], bt.astype(np.float64))
    return float((np.abs(y.astype(np.float64) - ref[pl.y_sel]) / np.maximum(1.0, scale[pl.y_sel])).max())


def xcols_case(preset, S, chunk, k):
    sysd = system(preset)
    N, h, K = sysd["N"], sysd["height"], sysd["K"]
    pi, _ = classes_for(N, h, S, "tail")
    rnd = rounds_for(N, pi, h, "round")
    y_rows = np.random.default_rng(1).random(K) < 0.3
    kw = dict(valued=sysd["valued"], y_rows=y_rows, b_sources=True, x_homes="balanced", y_homes="balanced")
    p0 = plan_dld(N, pi, rnd, S, chunk, **kw)
    pk = plan_dld(N, pi, rnd, S, chunk, x_cols=k, **kw)
    src = pk.src_rows
    ok = int((pk.x_pe[src] // S).max()) < k and pk.x_cols == k
    cnt = np.bincount(pi[src], minlength=S)
    ok &= pk.MAX_X == max(1, -(-int(cnt.max()) // k))
    bt = rhs_for(sysd, src)
    yk = gather_y(pk, emulate(pk, build_buffers(pk, bt)))
    y0 = gather_y(p0, emulate(p0, build_buffers(p0, bt)))
    assert np.array_equal(pk.y_sel, p0.y_sel)
    rel = float(np.max(np.abs(yk.astype(np.float64) - y0) / np.maximum(1.0, np.abs(y0))))
    err = solve_err(sysd, pk, bt, yk)
    ok &= rel < 1e-5 and err < 1e-4
    print(f"  x_cols {preset} S={S} k={k}: MAX_X {p0.MAX_X} -> {pk.MAX_X}, vs all-columns plan max rel {rel:.1e}, "
          f"vs float64 {err:.1e} -> {'OK' if ok else 'FAIL'}")
    return ok


def balance_case(preset, S, chunk, skew):
    sysd = system(preset)
    N, h, K = sysd["N"], sysd["height"], sysd["K"]
    pi0, _ = classes_for(N, h, S, "tail")
    rnd = rounds_for(N, pi0, h, "round")
    rng = np.random.default_rng(2)
    ym = rng.random(K) < 0.3
    ym[(pi0 == S // 3) & (rng.random(K) < skew)] = True                     # one class far over the cap
    bm = np.diff(N.indptr) == 0
    pi, info = balance_sched(N, pi0, rnd, S, [bm, ym])
    coo = N.tocoo()
    ok = bool((rnd[coo.row] >= rnd[coo.col] + (pi[coo.row] != pi[coo.col])).all())          # the rounds still hold
    nr = int(rnd.max()) + 1
    ok &= np.array_equal(np.bincount(rnd * S + pi0, minlength=nr * S), np.bincount(rnd * S + pi, minlength=nr * S))
    ok &= np.array_equal(np.bincount(pi0[bm], minlength=S), np.bincount(pi[bm], minlength=S))
    cap = info[1]["cap"]
    after = int(np.bincount(pi[ym], minlength=S).max())
    ok &= after <= cap and after == info[1]["after"] and info[1]["moves"] > 0
    kw = dict(valued=sysd["valued"], y_rows=ym, b_sources=True, x_homes="balanced", y_homes="balanced")
    p0 = plan_dld(N, pi0, rnd, S, chunk, **kw)
    p1 = plan_dld(N, pi, rnd, S, chunk, **kw)
    ok &= p1.MAX_Y == cap // S and p1.MAX_Y < p0.MAX_Y and p1.NR == p0.NR and p1.MAX_CH == p0.MAX_CH
    bt = rhs_for(sysd, np.flatnonzero(bm))
    err = solve_err(sysd, p1, bt, gather_y(p1, emulate(p1, build_buffers(p1, bt))))
    ok &= err < 1e-4
    print(f"  balance {preset} S={S}: {info[1]}; MAX_Y {p0.MAX_Y} -> {p1.MAX_Y}, rounds {p0.NR} = {p1.NR}, "
          f"vs float64 {err:.1e} -> {'OK' if ok else 'FAIL'}")
    return ok


def down_case(preset, S, chunk, k, balance):
    up = system(preset)
    K = up["K"]
    y_up = np.random.default_rng(1).random(K) < 0.3
    up["y_rows"] = y_up
    dn = down_system(up)
    Nu, Nd = up["N"], dn["N"]
    rng = np.random.default_rng(4)
    # adjoint: x_up = (I - A)^-1 b (b on the sample rows), z = (I - A^T)^-1 v (v on the mutation rows):  <v, x_up> = <z, b>
    b = np.zeros(K); src_up = np.flatnonzero(np.diff(Nu.indptr) == 0); b[src_up] = rng.random(len(src_up))
    v = np.zeros(K); v[y_up] = rng.random(int(y_up.sum()))
    x_up = reference_solve_N(Nu, up["height"], b)
    z_dn = reference_solve_N(Nd, dn["height"], v[::-1].copy())             # DOWN rows are reversed
    lhs, rhs = float(v @ x_up), float(z_dn[::-1] @ b)
    adj = abs(lhs - rhs) / max(1.0, abs(lhs))
    pi, _ = classes_for(Nd, dn["height"], S, "tail")
    rnd = rounds_for(Nd, pi, dn["height"], "round")
    info = None
    if balance:
        pi, info = balance_sched(Nd, pi, rnd, S, [dn["b_rows"], dn["y_rows"]], homes=[k or S, S])
    pl = plan_dld(Nd, pi, rnd, S, chunk, valued=dn["valued"], y_rows=dn["y_rows"], b_rows=dn["b_rows"],
                  x_homes="balanced", y_homes="balanced", x_cols=k)
    ok = adj < 1e-12 and np.array_equal(pl.src_rows, np.flatnonzero(dn["b_rows"]))
    bt = (v[::-1] / dn["d"]).astype(np.float32)
    io = DevIO(pl)
    xdev = io.pack_x_full(bt, io.new_x())
    bufs = build_buffers(pl, bt)
    full = np.zeros(pl.MAX_X * S * S, dtype=np.float32).reshape(pl.MAX_X, S, S)
    full[:, :io.xr[2], :] = xdev.reshape(pl.MAX_X, io.xr[2], S)
    ok &= np.array_equal(full.reshape(-1), bufs["x_local"][0])
    y = gather_y(pl, emulate(pl, bufs))
    err = solve_err(dn, pl, bt, y)
    ok &= err < 1e-4
    print(f"  DOWN {preset} S={S} x_cols {k} balance {int(balance)}: adjoint rel {adj:.1e}; MAX_X {pl.MAX_X} XC {pl.XC} "
          f"MAX_Y {pl.MAX_Y}; vs float64 {err:.1e}" + (f"; {info[0]}" if info else "") + f" -> {'OK' if ok else 'FAIL'}")
    return ok


def devio_case(preset, S, g, turned, k, chunk=64):
    sysd = system(preset)
    N, h, K = sysd["N"], sysd["height"], sysd["K"]
    W = aux_width(S, g) if g else S
    cols = aux_cols(W, g) if g else None
    pi, _ = classes_for(N, h, S, "tail")
    rnd = rounds_for(N, pi, h, "round")
    y_rows = np.random.default_rng(1).random(K) < 0.4
    pl = plan_dld(N, pi, rnd, S, chunk, valued=sysd["valued"], y_rows=y_rows, b_sources=True, x_homes="balanced",
                  y_homes="balanced", x_cols=k)
    io = DevIO(pl, W, cols, turned)
    bt = rhs_for(sysd, pl.src_rows)

    def dev_region(name, flat, L, region):
        d = (aux_expand(name, flat, L, S, cols, W) if g else flat).reshape(L, W, S)
        if turned:
            d = d.transpose(0, 2, 1)
        x0, y0, w, hh = region
        return np.ascontiguousarray(d[:, x0:x0 + w, y0:y0 + hh]).reshape(-1), int(np.count_nonzero(d))
    xflat = pack_x(pl, bt)
    ref, nz = dev_region("x_local", xflat, pl.MAX_X, io.xr)
    got = io.pack_x_full(bt, io.new_x())
    ok = np.array_equal(ref, got) and nz == int(np.count_nonzero(ref))       # and nothing lies outside the region
    bufs = build_buffers(pl, bt)
    yplan = emulate_aux(pl, bufs, W, g) if g else emulate(pl, bufs)
    yreg, _ = dev_region("y_local", yplan, pl.MAX_Y, io.yr)
    y = gather_y(pl, yplan)
    ok &= np.array_equal(io.unpack_y(yreg), y)
    out = np.zeros(len(y), dtype=np.float32)
    ok &= np.array_equal(io.unpack_y(yreg, out), y)
    # ROW_MAJOR host arrays ([PE row][PE column][word]): the same regions, the transposed arrays
    io_r = DevIO(pl, W, cols, turned, order="row")
    _x0, _y0, xw, xh = io.xr
    _x0, _y0, yw, yh = io.yr
    ok &= np.array_equal(io_r.pack_x_full(bt, io_r.new_x()),
                         ref.reshape(pl.MAX_X, xw, xh).transpose(2, 1, 0).reshape(-1))
    ok &= np.array_equal(io_r.unpack_y(np.ascontiguousarray(yreg.reshape(pl.MAX_Y, yw, yh).transpose(2, 1, 0)).reshape(-1)), y)
    ok &= io_r.memcpy_order == "ROW_MAJOR" and io.memcpy_order == "COL_MAJOR"
    # the y read as column ranges (y_parts), both orders: a stand-in runtime that serves every memcpy_d2h call from
    # the device's y cube, so the calls' regions, their slices of the array and the index map are checked together
    ycube = yreg.reshape(pl.MAX_Y, yw, yh)                                    # [word][region column][region row]
    yx0, yy0 = io.yr[0], io.yr[1]

    class _Dev:
        def __init__(self):
            self.calls = []

        def memcpy_d2h(self, arr, sym, x0, y0, w, hh, L, nonblock=False, order=None, **kw):
            sub = ycube[:L, x0 - yx0:x0 - yx0 + w, y0 - yy0:y0 - yy0 + hh]
            arr[:] = np.ascontiguousarray(sub if order == "COL_MAJOR" else sub.transpose(2, 1, 0)).reshape(-1)
            self.calls.append((x0, w, len(arr)))
            return len(self.calls)
    for m in (2, 3, 5):
        for onm in ("col", "row"):
            io_p = DevIO(pl, W, cols, turned, order=onm, y_parts=m)
            dev = _Dev()
            ybuf = io_p.new_y()
            hs = io_p.d2h_y(dev, ybuf, "y", dict(order=io_p.memcpy_order))
            ok &= len(hs) == len(io_p.y_parts) == min(m, yw) and sum(c[1] for c in dev.calls) == yw
            ok &= sum(c[2] for c in dev.calls) == len(ybuf) and np.array_equal(io_p.unpack_y(ybuf), y)
            ok &= bool((np.diff(io_p.y_src_dev) > 0).all())
    try:                                                 # the other order's keywords must be refused, not permuted
        io_r.d2h_y(_Dev(), io_r.new_y(), "y", dict(order="COL_MAJOR"))
        ok = False
    except AssertionError:
        pass
    ok &= DevIO.auto_y_parts(38_760_000, 48) == 4 and DevIO.auto_y_parts(11_400_000, 48) == 2
    ok &= DevIO.auto_y_parts(6_840_000, 48) == 1 and DevIO.auto_y_parts(38_760_000, 16) == 1
    by_row = dict(zip(pl.y_sel.tolist(), y.tolist()))
    ok &= io.unpack_y_nat(yreg).tolist() == [by_row[r] for r in io.y_rows_nat.tolist()]
    ok &= io.unpack_y_dev(yreg).tolist() == [by_row[r] for r in io.y_rows_dev.tolist()]
    ok &= bool((np.diff(io.y_rows_nat) > 0).all()) and bool((np.diff(io.y_src_dev) > 0).all())
    err = solve_err(sysd, pl, bt, y)
    ok &= err < 1e-4
    print(f"  DevIO {preset} S={S} W={W} g={g} turned={int(turned)} x_cols={k}: x {io.xr} x {io.xL} "
          f"({io.x_words / max(1, io.x_useful):.2f}x), y {io.yr} x {io.yL} ({io.y_words / max(1, io.y_useful):.2f}x), "
          f"solve vs float64 {err:.1e} -> {'OK' if ok else 'FAIL'}")
    return ok


def yorder_case(preset, S, frac):
    """plan_dld(y_order="natural"): the same words per PE and the same outputs as the round-robin homes, and inside
    every class the PE row rises with the row number (what makes a ROW_MAJOR array read front to back in row order)."""
    sysd = system(preset)
    N, h, K = sysd["N"], sysd["height"], sysd["K"]
    pi, _ = classes_for(N, h, S, "tail")
    rnd = rounds_for(N, pi, h, "round")
    y_rows = np.random.default_rng(7).random(K) < frac
    kw = dict(valued=sysd["valued"], y_rows=y_rows, b_sources=True, x_homes="balanced", y_homes="balanced", x_cols=2)
    pl0 = plan_dld(N, pi, rnd, S, 64, **kw)
    pl1 = plan_dld(N, pi, rnd, S, 64, y_order="natural", **kw)
    ok = pl0.MAX_Y == pl1.MAX_Y and sorted(pl0.y_sel.tolist()) == sorted(pl1.y_sel.tolist())
    ok &= np.array_equal(np.bincount(pl0.y_pe // S, minlength=S), np.bincount(pl1.y_pe // S, minlength=S))
    o = np.lexsort((pl1.y_sel, pl1.y_pe // S))                                  # by class, then row number
    same = np.diff(pl1.y_pe[o] // S) == 0
    ok &= bool((np.diff(pl1.y_pe[o] % S)[same] >= 0).all())
    ys = []
    for pl in (pl0, pl1):
        bt = rhs_for(sysd, pl.src_rows)
        yplan = emulate(pl, build_buffers(pl, bt))
        io = DevIO(pl, order="row")
        ydev = np.ascontiguousarray(yplan.reshape(pl.MAX_Y, S, S).transpose(2, 1, 0)).reshape(-1)
        ys.append(dict(zip(io.y_rows_nat.tolist(), io.unpack_y_nat(ydev).tolist())))
        ok &= solve_err(sysd, pl, bt, gather_y(pl, yplan)) < 1e-4
    ok &= ys[0] == ys[1]                                                        # the same value for every output row
    # DevIO's defaults: ROW_MAJOR for homes in row order, COL_MAJOR otherwise; one read unless channels are given
    ok &= DevIO(pl1).order == "row" and DevIO(pl0).order == "col" and len(DevIO(pl1).y_parts) == 1
    ok &= len(DevIO(pl1, channels=48).y_parts) == DevIO.auto_y_parts(4 * DevIO(pl1).y_head_words, 48)
    io0, io1 = DevIO(pl0, order="row"), DevIO(pl1, order="row")
    up0 = float((np.diff(io0.y_src_nat) > 0).mean())
    up1 = float((np.diff(io1.y_src_nat) > 0).mean())
    print(f"  y order {preset} S={S} outputs {int(y_rows.sum())}: MAX_Y {pl1.MAX_Y}, ROW_MAJOR positions rising along "
          f"the row order: {up1:.2f} of the steps (round-robin homes {up0:.2f}) -> {'OK' if ok else 'FAIL'}")
    return bool(ok)


def pack_ref(vals, yp):
    """What the kernel's pack_outputs() writes for one PE: vals float32 (MAX_Y of them) -> half-words (uint16)."""
    n = len(vals)
    g = -(-n // yp)
    v = np.zeros(g * yp, dtype=np.float32)
    v[:n] = vals
    hw = v.view(np.uint16).reshape(-1, 2).astype(np.uint32)          # (lo, hi) per value
    lo, hi = hw[:, 0].reshape(g, yp), hw[:, 1].reshape(g, yp)
    out = np.zeros((g, yp + 1), dtype=np.uint32)
    if yp == 2:
        out[:, 0] = hi[:, 0]
        out[:, 1] = (lo[:, 0] & 0xFF00) | (hi[:, 1] >> 8)
        out[:, 2] = ((hi[:, 1] << 8) & 0xFFFF) | (lo[:, 1] >> 8)
    else:
        out[:, 0], out[:, 1], out[:, 2] = hi[:, 0], hi[:, 1], hi[:, 2]
        out[:, 3] = ((lo[:, 0] >> 11) << 10) | ((lo[:, 1] >> 11) << 5) | (lo[:, 2] >> 11)
    o = out.astype(np.uint16).reshape(-1)
    return np.concatenate([o, np.zeros(len(o) % 2, dtype=np.uint16)])


def fpq(a, bits):
    """float32 values as the host gets them back from a packed transfer: the top `bits` bits, the rest at midpoint."""
    drop = 32 - bits
    u = np.asarray(a, dtype=np.float32).view(np.uint32) & np.uint32((0xFFFFFFFF >> drop) << drop)
    return np.where(u != 0, u | np.uint32(1 << (drop - 1)), 0).astype(np.uint32).view(np.float32)


def pack_case(preset, S, yp, frac, parts):
    """Packed outputs: the reference packer's array, DevIO's decode (native loops and numpy), the error bound."""
    import dld_io
    dld_io.load_native()
    sysd = system(preset)
    N, h, K = sysd["N"], sysd["height"], sysd["K"]
    pi, _ = classes_for(N, h, S, "tail")
    rnd = rounds_for(N, pi, h, "round")
    y_rows = np.random.default_rng(11).random(K) < frac
    pl = plan_dld(N, pi, rnd, S, 64, valued=sysd["valued"], y_rows=y_rows, b_sources=True, x_homes="balanced",
                  y_homes="balanced", x_cols=2, y_order="natural")
    pl.io16 = 4 if yp == 2 else 8
    io = DevIO(pl, y_parts=parts)
    bits = 24 if yp == 2 else 21
    ok = io.order == "row" and io.y_bits == bits and io.y_sym == "y_pack"
    ok &= io.yL == ((yp + 1) * (-(-pl.MAX_Y // yp)) + 1) // 2
    bt = rhs_for(sysd, pl.src_rows)
    yplan = emulate(pl, build_buffers(pl, bt))
    y = gather_y(pl, yplan)
    cube = yplan.reshape(pl.MAX_Y, S, S)                                   # [value][PE column][PE row]
    words = np.zeros((S, S, io.yL), dtype=np.uint32)                      # [PE row][PE column][word]
    for X in range(S):
        for Y in range(S):
            words[Y, X, :] = pack_ref(cube[:, X, Y], yp).view(np.uint32)[:io.yL]
    ydev = io.new_y()
    for e, wp, o in io.y_parts:                                            # ROW_MAJOR per column range
        ydev[o:o + wp * S * io.yL] = words[:, e:e + wp, :].reshape(-1)
    want = fpq(y, bits)
    got_native = io.unpack_y(ydev).copy()
    lib, dld_io._LIB = dld_io._LIB, None                                   # the numpy decode
    got_numpy = io.unpack_y(ydev).copy()
    dld_io._LIB = lib
    ok &= np.array_equal(got_native.view(np.uint32), want.view(np.uint32))
    ok &= np.array_equal(got_numpy.view(np.uint32), want.view(np.uint32))
    by_row = dict(zip(pl.y_sel.tolist(), want.tolist()))
    ok &= io.unpack_y_nat(ydev).tolist() == [by_row[r] for r in io.y_rows_nat.tolist()]
    ok &= io.unpack_y_dev(ydev, scale=0.5).tolist() == [by_row[r] * 0.5 for r in io.y_rows_dev.tolist()]
    nz = y != 0
    rel = float(np.max(np.abs(want[nz].astype(np.float64) - y[nz]) / np.abs(y[nz]))) if nz.any() else 0.0
    ok &= rel <= 2.0 ** -(bits - 8) and bool((want[~nz] == 0).all())
    print(f"  packed outputs {preset} S={S} y{bits} ({'native + numpy' if lib is not None else 'numpy'}), "
          f"{len(io.y_parts)} column range(s): {pl.MAX_Y} values in {io.yL} words per PE "
          f"({io.yL / pl.MAX_Y:.2f}x), max relative error {rel:.1e} (bound {2.0 ** -(bits - 8):.1e}) -> "
          f"{'OK' if ok else 'FAIL'}")
    return bool(ok)


def queued_case(preset, S, k, io16, order):
    """DevIO.solve_queued against a stand-in runtime whose launch is the host emulator: K right-hand sides in, the
    outputs in the asked order out, with half-precision arrays and output scales."""
    sysd = system(preset)
    N, h, K = sysd["N"], sysd["height"], sysd["K"]
    pi, _ = classes_for(N, h, S, "tail")
    rnd = rounds_for(N, pi, h, "round")
    y_rows = np.random.default_rng(2).random(K) < 0.5
    pl = plan_dld(N, pi, rnd, S, 64, valued=sysd["valued"], y_rows=y_rows, b_sources=True, x_homes="balanced",
                  y_homes="balanced", x_cols=k)
    pl.io16 = io16
    io = DevIO(pl)
    f16 = lambda v: np.asarray(v, dtype=np.float32).astype(np.float16).astype(np.float32)     # noqa: E731

    class Dev:                                          # executes the calls in the order they are issued
        def __init__(self):
            self.bt, self.y, self.calls = None, None, []

        def memcpy_h2d(self, sym, arr, x0, y0, w, hh, L, nonblock=False, **kw):
            assert sym == io.x_sym and (x0, y0, w, hh) == io.xr and L == io.xL and nonblock
            v = arr.view(np.float16).astype(np.float32) if io.x16 else arr
            self.bt = np.zeros(K, dtype=np.float32)
            self.bt[io.x_rows] = v[io.x_dst]
            assert np.count_nonzero(v) == np.count_nonzero(self.bt)                 # nothing outside the homes
            self.calls.append("h2d")
            return len(self.calls)

        def launch(self, name, nonblock=False):
            assert name == "dld_solve" and nonblock
            self.y = gather_y(pl, emulate(pl, build_buffers(pl, self.bt)))          # plan order, float32
            self.calls.append("launch")

        def memcpy_d2h(self, arr, sym, x0, y0, w, hh, L, nonblock=False, **kw):
            assert sym == io.y_sym and (x0, y0, w, hh) == io.yr and L == io.yL and nonblock
            if io.y16:
                arr.view(np.float16)[io.y_src] = self.y.astype(np.float16)
            else:
                arr[io.y_src] = self.y
            self.calls.append("d2h")
            return len(self.calls)

        def task_wait(self, hd):
            pass

    rng = np.random.default_rng(5)
    KB = 3
    bs = [(rng.integers(1, 9, len(io.x_rows)) * np.float32(0.25)).astype(np.float32) for _ in range(KB)]
    scales = [np.float32(c) for c in (1.0, 0.5, 4.0)]
    rows = {"nat": io.y_rows_nat, "dev": io.y_rows_dev, "plan": io.y_rows}[order]
    outs = [np.zeros(len(rows), dtype=np.float32) for _ in range(KB)]
    dev = Dev()
    io.solve_queued(dev, io.x_sym, io.y_sym, bs, outs, [io.new_x() for _ in range(KB)], [io.new_y() for _ in range(KB)],
                    dict(order=io.memcpy_order), scales=scales, order=order)
    ok = dev.calls == ["h2d", "launch", "d2h"] * KB
    # one solve on the wafer at a time (queue=False) gives the same outputs
    outs2 = [np.zeros(len(rows), dtype=np.float32) for _ in range(KB)]
    io.solve_queued(Dev(), io.x_sym, io.y_sym, bs, outs2, [io.new_x() for _ in range(KB)],
                    [io.new_y() for _ in range(KB)], dict(order=io.memcpy_order), scales=scales, order=order, queue=False)
    ok &= all(np.array_equal(a_, b_) for a_, b_ in zip(outs, outs2))
    ok &= io.can_queue(io.row_read_cycles()) and not io.can_queue(io.row_read_cycles() + 1)
    for kq in range(KB):
        bt = np.zeros(K, dtype=np.float32)
        bt[io.x_rows] = f16(bs[kq]) if io.x16 else bs[kq]
        y = gather_y(pl, emulate(pl, build_buffers(pl, bt)))
        if io.y16:
            y = f16(y)
        by_row = dict(zip(pl.y_sel.tolist(), (y * scales[kq]).tolist()))
        ok &= outs[kq].tolist() == [by_row[r] for r in rows.tolist()]
    print(f"  solve_queued {preset} S={S} x_cols={k} io16={io16} order={order}: {KB} right-hand sides -> "
          f"{'OK' if ok else 'FAIL'}")
    return bool(ok)


def tail_case(preset, S, io16):
    """Two-region y read (tail_range + DevIO head / tail): the rounds stay, the last word is used only in the
    range's PE columns, and the two transfers together give the emulator's outputs."""
    from dld_plan import tail_range, balance_sched
    sysd = system(preset)
    N, h, K = sysd["N"], sysd["height"], sysd["K"]
    pi, _ = classes_for(N, h, S, "tail")
    rnd = rounds_for(N, pi, h, "round")
    y_rows = np.random.default_rng(4).random(K) < 0.7
    per = 2 if io16 & 1 else 1
    pi, _ = balance_sched(N, pi, rnd, S, [y_rows], homes=[S * per])       # as --balance-io: an even split first
    pi2, tinfo = tail_range(N, pi, rnd, S, y_rows, per=per)
    if tinfo is None:
        print(f"  y tail {preset} S={S} io16={io16}: nothing to gain here -> OK (no tail)")
        return True
    pi3, tinfo3 = tail_range(N, pi, rnd, S, y_rows, per=per, fixed=tinfo["range"])       # what the driver repeats
    ok = bool(np.array_equal(pi2, pi3)) and bool(np.array_equal(rounds_for(N, pi2, h, "round"), rnd))
    pl = plan_dld(N, pi2, rnd, S, 64, valued=sysd["valued"], y_rows=y_rows, b_sources=True, x_homes="balanced",
                  y_homes="balanced")
    pl.io16, pl.y_tail = io16, tuple(tinfo["range"]) + (tinfo["L"],)
    io = DevIO(pl)
    if io.yt is None:
        print(f"  y tail {preset} S={S} io16={io16}: the swaps left {io.yL} word(s) on every PE (was {tinfo['L']}) -> "
              f"{'OK' if ok else 'FAIL'} (one region)")
        return ok
    a0, k = tinfo["range"]
    bt = rhs_for(sysd, pl.src_rows)
    yplan = emulate(pl, build_buffers(pl, bt)).reshape(pl.MAX_Y, S, S)                     # [value, PE column, PE row]
    y = gather_y(pl, yplan.reshape(-1))
    ydev = io.new_y()
    if io.y16:
        hv = np.zeros((io.yL, S, S, 2), dtype=np.float16)                                  # words of y_half per PE
        for v in range(pl.MAX_Y):
            hv[v // 2, :, :, v % 2] = yplan[v].astype(np.float16)
        words = hv.view(np.uint32).reshape(io.yL, S, S)
        y = y.astype(np.float16).astype(np.float32)
    else:
        words = yplan
    ydev[:io.y_head_words] = words[:io.yL_head].reshape(-1)
    ydev[io.y_head_words:] = words[io.yL - 1, a0:a0 + k, :].reshape(-1)
    used_outside = int(np.count_nonzero(np.delete(words[io.yL - 1], np.s_[a0:a0 + k], axis=0)))
    ok &= used_outside == 0                                                                # the last word: range only
    ok &= np.array_equal(io.unpack_y(ydev), y)
    ok &= io.y_words == tinfo["words"] and io.y_words < io.yL * S * S
    for onm in ("col", "row"):                               # head in 3 column ranges + the tail, both orders
        io_p = DevIO(pl, order=onm, y_parts=3)
        yb = io_p.new_y()
        for e, wp, o in io_p.y_parts:
            sub = words[:io_p.yL_head, e:e + wp, :]
            yb[o:o + sub.size] = np.ascontiguousarray(sub if onm == "col" else sub.transpose(2, 1, 0)).reshape(-1)
        tl = words[io_p.yL - 1, a0:a0 + k, :]
        yb[io_p.y_head_words:] = np.ascontiguousarray(tl if onm == "col" else tl.transpose(1, 0)).reshape(-1)
        ok &= np.array_equal(io_p.unpack_y(yb), y)
    io_r = DevIO(pl, order="row")                                                          # the same in ROW_MAJOR
    ydev_r = io_r.new_y()
    ydev_r[:io_r.y_head_words] = np.ascontiguousarray(words[:io.yL_head].transpose(2, 1, 0)).reshape(-1)
    ydev_r[io_r.y_head_words:] = np.ascontiguousarray(words[io.yL - 1, a0:a0 + k, :].transpose(1, 0)).reshape(-1)
    ok &= np.array_equal(io_r.unpack_y(ydev_r), y)
    err = solve_err(sysd, pl, bt, gather_y(pl, yplan.reshape(-1)))
    ok &= err < 1e-4
    print(f"  y tail {preset} S={S} io16={io16}: last word in {k} columns from {a0}, {tinfo['moves']} swaps, y "
          f"{tinfo['words_before']} -> {tinfo['words']} words, solve vs float64 {err:.1e} -> {'OK' if ok else 'FAIL'}")
    return bool(ok)


def yrange_case(preset, S, share, io16, order, sinks=False, row_slack=0):
    """Few outputs (--y-range, dld_plan.output_range): every output row in a contiguous range of classes, one word
    per PE of those columns, the y read = that range of full PE columns; the rounds stay valid (plan_dld checks every
    edge) and the read gives the emulator's outputs."""
    from dld_plan import output_range, _own_round_neighbours
    sysd = system(preset)
    N, h, K = sysd["N"], sysd["height"], sysd["K"]
    pi, _ = classes_for(N, h, S, "tail")
    rnd = rounds_for(N, pi, h, "round")
    per = 2 if io16 & 1 else 1
    rng = np.random.default_rng(6)
    free = np.flatnonzero(~_own_round_neighbours(N, rnd))
    y_rows = np.zeros(K, dtype=bool)
    y_rows[rng.choice(free, int(share * S * S * per), replace=False)] = True
    if sinks:
        # outputs = rows that nothing consumes, as the sample rows of a fused system: many have a source in their own
        # round (tail classes) and move one round later
        cons = np.zeros(K, dtype=bool)
        cons[N.indices] = True
        cand = np.flatnonzero(~cons)
        y_rows = np.zeros(K, dtype=bool)
        y_rows[rng.choice(cand, min(len(cand), int(share * S * S * per)), replace=False)] = True
    pi2, rnd2, info = output_range(N, pi, rnd, S, y_rows, per=per, row_slack=row_slack)
    if info is None:
        print(f"  y range {preset} S={S}: no range -> FAIL")
        return False
    a0, k = info["range"]
    ok0 = (info["later"] > 0) == bool((rnd2 != rnd).any()) and bool((rnd2 >= rnd).all())
    rnd = rnd2
    pl = plan_dld(N, pi2, rnd, S, 64, valued=sysd["valued"], y_rows=y_rows, b_sources=True, x_homes="balanced",
                  y_homes="balanced", y_order="natural")
    pl.io16, pl.y_range = io16, tuple(info["range"])
    io = DevIO(pl, order=order)
    ok = ok0 and io.yr == (a0, 0, k, S) and io.yL == 1 and io.y_words == k * S and k < S
    cols = pl.y_pe // S
    ok &= bool(((cols >= a0) & (cols < a0 + k)).all()) and pl.MAX_Y == per
    bt = rhs_for(sysd, pl.src_rows)
    yplan = emulate(pl, build_buffers(pl, bt)).reshape(pl.MAX_Y, S, S)                     # [value, PE column, PE row]
    y = gather_y(pl, yplan.reshape(-1))
    if io.y16:
        hv = np.zeros((io.yL, S, S, 2), dtype=np.float16)
        for v in range(pl.MAX_Y):
            hv[v // 2, :, :, v % 2] = yplan[v].astype(np.float16)
        words = hv.view(np.uint32).reshape(io.yL, S, S)
        y = y.astype(np.float16).astype(np.float32)
    else:
        words = yplan
    sub = words[:, a0:a0 + k, :]
    ydev = io.new_y()
    ydev[:] = np.ascontiguousarray(sub if order == "col" else sub.transpose(2, 1, 0)).reshape(-1)
    ok &= np.array_equal(io.unpack_y(ydev), y)
    ok &= int(np.count_nonzero(np.delete(words, np.s_[a0:a0 + k], axis=1))) == 0           # nothing outside the range
    err = solve_err(sysd, pl, bt, gather_y(pl, yplan.reshape(-1)))
    ok &= err < 1e-4
    print(f"  y range {preset} S={S} io16={io16} {order}: {int(y_rows.sum())} outputs in {k} of {S} PE columns from "
          f"{a0} ({info['moves']} rows moved, {info['later']} one round later: {pl.NR} rounds), y {S * S} -> "
          f"{io.y_words} words, solve vs float64 {err:.1e} -> "
          f"{'OK' if ok else 'FAIL'}")
    return bool(ok)


def batched_case(preset, S, k, nb, horder, order, yrange=False):
    """DevIO.solve_batched (kernel dld_batch, --batch NB) against a stand-in device that keeps x_local / y_local as
    the kernel does (per PE: NB blocks of MAX_X / MAX_Y words) and whose launch runs the host emulator once per
    right-hand side: the batch index maps, both host array orders, the output orders."""
    from dld_plan import output_range, _own_round_neighbours
    sysd = system(preset)
    N, h, K = sysd["N"], sysd["height"], sysd["K"]
    pi, _ = classes_for(N, h, S, "tail")
    rnd = rounds_for(N, pi, h, "round")
    rng = np.random.default_rng(8)
    yr_ = None
    if yrange:
        free = np.flatnonzero(~_own_round_neighbours(N, rnd))
        y_rows = np.zeros(K, dtype=bool)
        y_rows[rng.choice(free, int(0.6 * S * S), replace=False)] = True
        pi, rnd, info = output_range(N, pi, rnd, S, y_rows)
        yr_ = tuple(info["range"])
    else:
        y_rows = rng.random(K) < 0.4
    pl = plan_dld(N, pi, rnd, S, 64, valued=sysd["valued"], y_rows=y_rows, b_sources=True, x_homes="balanced",
                  y_homes="balanced", x_cols=k, y_order="natural")
    pl.NB, pl.y_range = nb, yr_
    io = DevIO(pl, order=horder)
    n_pes = pl.n_pes
    rows_b = np.asarray(pl.src_rows, dtype=np.int64)

    def to_pe(arr, w, hh, L):                            # host array of a region -> [word, PE column, PE row]
        return arr.reshape(hh, w, L).transpose(2, 1, 0) if horder == "row" else arr.reshape(L, w, hh)

    class Dev:
        def __init__(self):
            self.x = np.zeros((nb * pl.MAX_X, S, S), dtype=np.float32)      # x_local of every PE
            self.y = np.zeros((nb * pl.MAX_Y, S, S), dtype=np.float32)
            self.calls = []

        def memcpy_h2d(self, sym, arr, x0, y0, w, hh, L, nonblock=False, **kw):
            assert sym == "x_local" and (x0, y0, w, hh) == io.xr and L == nb * pl.MAX_X and nonblock
            self.x[:] = 0.0
            self.x[:, x0:x0 + w, y0:y0 + hh] = to_pe(arr, w, hh, L)
            self.calls.append("h2d")
            return len(self.calls)

        def launch(self, name, nonblock=False):
            assert name == "dld_batch" and nonblock
            for q in range(nb):                                               # the kernel: xoff = q * MAX_X, ...
                xl = self.x[q * pl.MAX_X:(q + 1) * pl.MAX_X].reshape(pl.MAX_X, n_pes)
                bt = np.zeros(K, dtype=np.float32)
                bt[rows_b] = xl[pl.x_idx[rows_b], pl.x_pe[rows_b]]
                self.y[q * pl.MAX_Y:(q + 1) * pl.MAX_Y] = emulate(pl, build_buffers(pl, bt)).reshape(pl.MAX_Y, S, S)
            self.calls.append("launch")

        def memcpy_d2h(self, arr, sym, x0, y0, w, hh, L, nonblock=False, **kw):
            assert sym == "y_local" and (x0, y0, w, hh) == io.yr and L == nb * pl.MAX_Y and nonblock
            sub = self.y[:, x0:x0 + w, y0:y0 + hh]
            arr[:] = np.ascontiguousarray(sub.transpose(2, 1, 0) if horder == "row" else sub).reshape(-1)
            self.calls.append("d2h")
            return len(self.calls)

        def task_wait(self, hd):
            pass

    NBT = 2
    bs = [(rng.integers(1, 9, len(io.x_rows)) * np.float32(0.25)).astype(np.float32) for _ in range(NBT * nb)]
    rows = {"nat": io.y_rows_nat, "dev": io.y_rows_dev, "plan": io.y_rows}[order]
    outs = [np.zeros(len(rows), dtype=np.float32) for _ in range(NBT * nb)]
    dev = Dev()
    io.solve_batched(dev, "x_local", "y_local", bs, outs, [io.new_xb() for _ in range(NBT)],
                     [io.new_yb() for _ in range(NBT)], dict(order=io.memcpy_order), order=order)
    ok = dev.calls == ["h2d", "launch", "d2h"] * NBT and io.xbL == nb * io.xL and io.ybL == nb * io.yL
    for q in range(NBT * nb):
        bt = np.zeros(K, dtype=np.float32)
        bt[io.x_rows] = bs[q]
        y = gather_y(pl, emulate(pl, build_buffers(pl, bt)))
        by_row = dict(zip(pl.y_sel.tolist(), y.tolist()))
        ok &= outs[q].tolist() == [by_row[r] for r in rows.tolist()]
    ok &= bytes_per_pe_nb(pl, nb)
    print(f"  solve_batched {preset} S={S} x_cols={k} NB={nb} {horder} order={order}"
          f"{' y range ' + str(yr_) if yr_ else ''}: {NBT} batches, {NBT * nb} right-hand sides -> "
          f"{'OK' if ok else 'FAIL'}")
    return bool(ok)


def opmap_case(preset, S, k, order):
    """DevIO.operator_map: one permute pass from the y array of an application to the x array of the next equals
    unpack (row order) + reorder + pack; padding slots stay zero."""
    from dld_io import par_permute
    sysd = system(preset)
    N, h, K = sysd["N"], sysd["height"], sysd["K"]
    pi, _ = classes_for(N, h, S, "tail")
    rnd = rounds_for(N, pi, h, "round")
    rng = np.random.default_rng(11)
    nsrc = int((np.diff(N.indptr) == 0).sum())
    cons = np.zeros(K, dtype=bool)
    cons[N.indices] = True
    y_rows = np.zeros(K, dtype=bool)
    y_rows[rng.choice(K, min(K, 2 * nsrc), replace=False)] = True
    pl = plan_dld(N, pi, rnd, S, 64, valued=sysd["valued"], y_rows=y_rows, b_sources=True, x_homes="balanced",
                  y_homes="balanced", x_cols=k, y_order="natural")
    io = DevIO(pl, order=order)
    nx = len(io.x_rows)
    yr = np.asarray(io.y_rows, dtype=np.int64)
    if len(yr) < nx:
        print(f"  operator map {preset} S={S}: fewer outputs than inputs -> FAIL")
        return False
    want = rng.choice(yr, nx, replace=False)                  # the output row that feeds input j
    ydev = io.new_y()
    ydev[io.y_src] = (yr + 0.5).astype(np.float32)             # every output carries its own row number
    didx, sidx = io.operator_map(want)
    xn = io.new_x()
    par_permute(xn, didx, ydev, sidx)
    yo = io.unpack_y(ydev)                                     # the slow way
    o = np.argsort(yr)
    z = yo[o][np.searchsorted(yr[o], want)]
    xe = io.new_x()
    io.pack_x(z, xe)
    ok = bool((xn == xe).all()) and bool((z == (want + 0.5).astype(np.float32)).all())
    ok &= int((xn != 0).sum()) == nx                           # nothing outside the homes
    print(f"  operator map {preset} S={S} x_cols={k} {order}: {nx} inputs fed from {len(yr)} outputs in one pass "
          f"-> {'PASS' if ok else 'FAIL'}")
    return ok


def xhome_case(preset, S, k, chunk=64):
    """y_order xhome on a fused system: the same words per PE and the same outputs as y_order natural (emulator),
    the one-pass map (DevIO.operator_map) equals unpack + pack, and the PE row of an output's home follows the PE
    row of its sample's input home (the pass reads the y array near the place it writes in the x array)."""
    import tempfile
    from dld_io import par_permute
    base = dict(preset=preset, K=None, levels=14, leaves=None, b1=28.0, file=None, cutoffs=None, seed=0,
                val_seed=None, general=None, contract=False, val_lo=0.5, val_hi=1.5, diag_lo=1.0, diag_hi=2.0)
    Kh = build_system(dict(base))["K"]
    rng = np.random.default_rng(21)
    with tempfile.TemporaryDirectory() as td:
        op = os.path.join(td, "outputs.npy")
        np.save(op, np.flatnonzero(rng.random(Kh) < 0.6))
        sysd = build_system(dict(base, outputs=op, fused=True, fused_scale=None))
    N, h, K = sysd["N"], sysd["height"], sysd["K"]
    pi, _ = classes_for(N, h, S, "tail")
    # tail classes tie the class of an output to the class of its sample's input (row K - 1 - i against row i), so
    # a column's outputs would all have their inputs in ONE PE row; a placement does not: give the output rows
    # (nothing consumes them) classes of their own
    pi = pi.copy()
    yr_ = np.flatnonzero(sysd["y_rows"])
    pi[yr_] = rng.integers(0, S, len(yr_))
    rnd = rounds_for(N, pi, h, "round")
    res = {}
    for yo in ("natural", "xhome"):
        pl = plan_dld(N, pi, rnd, S, chunk, valued=sysd["valued"], y_rows=sysd["y_rows"], b_rows=sysd.get("b_rows"),
                      b_sources=True, x_homes="balanced", y_homes="balanced", x_cols=k, y_order=yo,
                      y_pair=(K - 1 - np.arange(K, dtype=np.int64)) if yo == "xhome" else None)
        io = DevIO(pl, order="row")
        bt = rhs_for(sysd, pl.src_rows)
        y = gather_y(pl, emulate(pl, build_buffers(pl, bt)))
        o = np.argsort(np.asarray(pl.y_sel))
        want = K - 1 - np.asarray(io.x_rows, dtype=np.int64)
        didx, sidx = io.operator_map(want)
        ydev = io.new_y()
        ydev[io.y_src] = y.astype(np.float32)
        xn = io.new_x()
        par_permute(xn, didx, ydev, sidx)
        yr = np.asarray(io.y_rows, dtype=np.int64)
        oo = np.argsort(yr)
        xe = io.new_x()
        io.pack_x(io.unpack_y(ydev)[oo][np.searchsorted(yr[oo], want)], xe)
        # PE rows: of the x home of input j, and of the y home of its output
        xrow = pl.x_pe[np.asarray(io.x_rows)] % S
        ypos = {int(r): int(pe) for r, pe in zip(pl.y_sel, pl.y_pe)}
        yrow = np.array([ypos[int(r)] % S for r in want])
        res[yo] = dict(MAX_Y=pl.MAX_Y, y=y[o], same=bool((xn == xe).all()), dist=float(np.abs(xrow - yrow).mean()),
                       order=io.memcpy_order)
    a_, b_ = res["natural"], res["xhome"]
    ok = (a_["MAX_Y"] == b_["MAX_Y"] and bool((a_["y"] == b_["y"]).all()) and a_["same"] and b_["same"]
          and b_["order"] == "ROW_MAJOR" and b_["dist"] < 0.5 * a_["dist"])
    print(f"  y_order xhome, fused {preset} S={S} x_cols={k}: MAX_Y {b_['MAX_Y']} (natural {a_['MAX_Y']}), outputs equal "
          f"{bool((a_['y'] == b_['y']).all())}, one pass == unpack + pack {b_['same']}, mean |PE row of the input home "
          f"- PE row of the output home| {b_['dist']:.2f} (natural {a_['dist']:.2f}) -> {'PASS' if ok else 'FAIL'}")
    return ok


def same_case(K1, leaves, S, chunk=64, slack=0):
    """--same-homes on a fused system (dld_plan.paired_homes, homes "paired"): one sample per PE, the input's home
    and the output's home on the same PE, the x region = the y region, and the y array of an application is the x
    array of the next without a pass (DevIO.operator_map: identity; equal to unpack + pack). Outputs against the
    float64 solve, and against the plan with balanced homes on the same classes."""
    import tempfile
    from dld_plan import paired_homes
    base = dict(preset=None, K=K1, levels=8, leaves=leaves, b1=28.0, file=None, cutoffs=None, seed=3,
                val_seed=None, general=None, contract=False, val_lo=0.5, val_hi=1.5, diag_lo=1.0, diag_hi=2.0)
    Kh = build_system(dict(base))["K"]
    rng = np.random.default_rng(31)
    with tempfile.TemporaryDirectory() as td:
        op = os.path.join(td, "outputs.npy")
        np.save(op, np.flatnonzero(rng.random(Kh) < 0.6))
        cfg = dict(base, outputs=op)
        sU, sD = build_system(cfg), build_system(dict(cfg, down=True))
        sysd = build_system(dict(cfg, fused=True, fused_scale=None))
    N, h, K = sysd["N"], sysd["height"], sysd["K"]
    pu, _ = classes_for(sU["N"], sU["height"], S, "tail")
    pd, _ = classes_for(sD["N"], sD["height"], S, "tail")
    ru, rd = rounds_for(sU["N"], pu, sU["height"], "round"), rounds_for(sD["N"], pd, sD["height"], "round")
    pi = np.concatenate([pu, pd])
    rnd = np.concatenate([ru, int(ru.max()) + 1 + rd])                 # fused_gate.py --fused-rounds seq
    pair = K - 1 - np.arange(K, dtype=np.int64)
    pi2, rnd2, info = paired_homes(N, pi, rnd, S, sysd["y_rows"], pair, slack=slack)
    a0, k = info["range"]
    kw = dict(valued=sysd["valued"], y_rows=sysd["y_rows"], b_rows=sysd.get("b_rows"), b_sources=True)
    plA = plan_dld(N, pi2, rnd2, S, chunk, x_homes="balanced", y_homes="balanced", x_cols=min(2, S),
                   y_order="natural", **kw)
    pl = plan_dld(N, pi2, rnd2, S, chunk, x_homes="paired", y_homes="paired", y_pair=pair, **kw)
    pl.y_range = pl.x_range = (a0, k)
    io = DevIO(pl)
    bt = rhs_for(sysd, pl.src_rows)
    y = gather_y(pl, emulate(pl, build_buffers(pl, bt)))
    yA = gather_y(plA, emulate(plA, build_buffers(plA, bt)))
    oA, oB = np.argsort(np.asarray(plA.y_sel)), np.argsort(np.asarray(pl.y_sel))
    err = solve_err(sysd, pl, bt, y)
    close = float(np.abs(y[oB] - yA[oA]).max() / max(1.0, float(np.abs(yA).max())))
    want = K - 1 - np.asarray(io.x_rows, dtype=np.int64)
    didx, sidx = io.operator_map(want)
    ydev = io.new_y()
    ydev[io.y_src] = y.astype(np.float32)
    yr = np.asarray(io.y_rows, dtype=np.int64)
    oo = np.argsort(yr)
    xe = io.new_x()
    io.pack_x(io.unpack_y(ydev)[oo][np.searchsorted(yr[oo], want)], xe)
    # batched launch (kernel NB > 1): the x and y arrays of a batch coincide as well, right-hand side by right-hand side
    pl.NB = 2
    io2 = DevIO(pl)
    ypos = {int(r): i for i, r in enumerate(np.asarray(pl.y_sel))}
    yi = np.array([ypos[int(K - 1 - r)] for r in np.asarray(io2.x_rows)[io2.xb_from]])
    batch_same = io2.xb_words == io2.yb_words and all(
        bool((io2.xb_dst[kk] == io2.yb_src["plan"][kk][yi]).all()) for kk in range(2))
    pl.NB = 1
    ok = (pl.MAX_X == 1 and pl.MAX_Y == 1 and io.xr == io.yr == (a0, 0, k, S) and io.memcpy_order == "ROW_MAJOR"
          and batch_same
          and io.same_layout and bool((xe == ydev).all()) and err < 1e-4 and close < 1e-5
          and bool((np.sort(pl.x_pe[np.asarray(io.x_rows)]) == np.sort(np.asarray(pl.y_pe))).all()))
    print(f"  same homes, fused K={K:,} ({leaves} samples) S={S} slack={slack}: {k} classes from {a0}, "
          f"{info['later']} outputs a round later (rounds {int(rnd2.max()) + 1}); 1 word per PE, x region = y region "
          f"{io.xr}; y array == next x array {bool((xe == ydev).all())} (batch arrays too: {batch_same}); max err "
          f"vs float64 {err:.1e}, vs balanced "
          f"homes {close:.1e} -> {'PASS' if ok else 'FAIL'}")
    return ok


def same_words_case(K1, leaves, S, H, words, chunk=64):
    """--same-homes --same-lanes H --same-words W: the samples' inputs in H lanes, W samples per PE, the output slot
    of each sample chosen by the y_dst table (kernel YDST). The x region = the y region = (k columns, H rows, W
    words), the y array is the next x array, and the outputs equal those of balanced homes on the same classes."""
    import tempfile
    from dld_plan import paired_homes
    base = dict(preset=None, K=K1, levels=8, leaves=leaves, b1=28.0, file=None, cutoffs=None, seed=5,
                val_seed=None, general=None, contract=False, val_lo=0.5, val_hi=1.5, diag_lo=1.0, diag_hi=2.0)
    Kh = build_system(dict(base))["K"]
    rng = np.random.default_rng(41)
    with tempfile.TemporaryDirectory() as td:
        op = os.path.join(td, "outputs.npy")
        np.save(op, np.flatnonzero(rng.random(Kh) < 0.6))
        cfg = dict(base, outputs=op)
        sU, sD = build_system(cfg), build_system(dict(cfg, down=True))
        sysd = build_system(dict(cfg, fused=True, fused_scale=None))
    N, h, K = sysd["N"], sysd["height"], sysd["K"]
    pu, _ = classes_for(sU["N"], sU["height"], S, "tail")
    pd, _ = classes_for(sD["N"], sD["height"], S, "tail")
    rd = rounds_for(sD["N"], pd, sD["height"], "round")
    pi = np.concatenate([pu, pd])
    r0 = (S - H) // 2
    src = np.flatnonzero(sysd["b_rows"])
    pi[src] = r0 + (pi[src] * H) // S                                  # fused_gate.py --same-lanes H
    ra = rounds_for(N, pi, h, "round")
    ru = ra[:Kh]
    rnd = np.concatenate([ru, int(ru.max()) + 1 + rd])
    pair = K - 1 - np.arange(K, dtype=np.int64)
    pi2, rnd2, info = paired_homes(N, pi, rnd, S, sysd["y_rows"], pair, slack=1, words=words)
    kw = dict(valued=sysd["valued"], y_rows=sysd["y_rows"], b_rows=sysd.get("b_rows"), b_sources=True)
    plA = plan_dld(N, pi2, rnd2, S, chunk, x_homes="balanced", y_homes="balanced", y_order="natural", **kw)
    pl = plan_dld(N, pi2, rnd2, S, chunk, x_homes="paired", y_homes="paired", y_pair=pair, **kw)
    pl.y_range = pl.x_range = info["range"]
    pl.xy_rows = info["rows"]
    io = DevIO(pl)
    bt = rhs_for(sysd, pl.src_rows)
    bufs = build_buffers(pl, bt)
    y = gather_y(pl, emulate(pl, bufs))
    yA = gather_y(plA, emulate(plA, build_buffers(plA, bt)))
    oA, oB = np.argsort(np.asarray(plA.y_sel)), np.argsort(np.asarray(pl.y_sel))
    err = solve_err(sysd, pl, bt, y)
    close = float(np.abs(y[oB] - yA[oA]).max() / max(1.0, float(np.abs(yA).max())))
    want = K - 1 - np.asarray(io.x_rows, dtype=np.int64)
    io.operator_map(want)
    ydev = io.new_y()
    ydev[io.y_src] = y.astype(np.float32)
    yr = np.asarray(io.y_rows, dtype=np.int64)
    oo = np.argsort(yr)
    xe = io.new_x()
    io.pack_x(io.unpack_y(ydev)[oo][np.searchsorted(yr[oo], want)], xe)
    a0, k = info["range"]
    conds = dict(mx=pl.MAX_X == words, my=pl.MAX_Y == words, yd=bool(pl.ydst), tab="y_dst" in bufs,
                 rows=info["rows"] == (r0, H), reg=io.xr == io.yr == (a0, r0, k, H), lay=bool(io.same_layout),
                 eq=bool((xe == ydev).all()), err=err < 1e-4, close=close < 1e-5)
    bad = [c for c, v in conds.items() if not v]
    if bad:
        print(f"    failed: {bad} (rows {info['rows']}, range {info['range']}, xr {io.xr}, yr {io.yr})")
    ok = (pl.MAX_X == words and pl.MAX_Y == words and pl.ydst and "y_dst" in bufs and info["rows"] == (r0, H)
          and io.xr == io.yr == (a0, r0, k, H) and io.same_layout and bool((xe == ydev).all())
          and err < 1e-4 and close < 1e-5)
    print(f"  same homes, {words} words per PE, inputs in {H} of {S} lanes (fused K={K:,}): region {io.xr}, MAX_X "
          f"{pl.MAX_X} MAX_Y {pl.MAX_Y} YDST {pl.ydst}; y array == next x array {bool((xe == ydev).all())}; max err vs "
          f"float64 {err:.1e}, vs balanced homes {close:.1e} -> {'PASS' if ok else 'FAIL'}")
    return ok


def mirror_case(preset, seed, S, chunk, scale, share=0.6, K1=None, leaves=None):
    """--mirror (kernel MIRROR): the operator's outputs w_out sit at the x homes, so DevIO's y side is its
    x side (region, words, map; ROW_MAJOR), the x region holds only the PE columns with homes (x_cols "auto"), the y
    array of an application is the x array of the next one (operator_map: no pass), and solve_queued through a
    stand-in runtime whose launch is dld_mirror.emulate_mirror returns G D G^T w per sample, bit for bit."""
    import tempfile
    import dld_mirror as dmr
    from dld_matrix import fused_scale_values
    base = dict(preset=preset, K=K1, levels=14 if preset else 10, leaves=leaves, b1=28.0, file=None, cutoffs=None,
                seed=seed, val_seed=None, general=None, contract=False, val_lo=0.5, val_hi=1.5, diag_lo=1.0,
                diag_hi=1.0)
    K = build_system(dict(base))["K"]
    rng = np.random.default_rng(seed + 100)
    mut = np.flatnonzero(rng.random(K) < share)
    with tempfile.TemporaryDirectory() as td:
        op = os.path.join(td, "outputs.npy")
        np.save(op, mut)
        cfg = dict(base, outputs=op)
        if scale == "counts":
            cnt = np.where(rng.random(K) < 0.75, 1.0, rng.integers(2, 7, K).astype(np.float64))
            scale = os.path.join(td, "counts.npy")
            np.save(scale, cnt)
        sU = build_system(cfg)
        D = fused_scale_values(K, scale)
    N, height = sU["N"], sU["height"]
    src = np.diff(N.indptr) == 0
    ymask = np.zeros(K, dtype=bool)
    ymask[mut] = True
    pi, _ = classes_for(N, height, S, "tail")
    rnd = rounds_for(N, pi, height, "round")
    kw = dict(valued=bool(sU["valued"]), y_rows=ymask, b_rows=src, x_homes="balanced", y_homes="balanced",
              packnz=True, y_order="natural", mirror=True)
    pl = plan_dld(N, pi, rnd, S, chunk, x_cols="auto", **kw)
    plS = plan_dld(N, pi, rnd, S, chunk, **kw)                          # all S columns: the earlier homes
    dv = dmr.coupling_home_values(pl, D) if (D[mut] != 1.0).any() else None
    io, ioS = DevIO(pl), DevIO(plS)
    samples = np.asarray(io.x_rows, dtype=np.int64)
    ccount = np.bincount(pi[samples], minlength=S)
    want_cols = int(-(-ccount.max() // pl.MAX_X))
    used = np.unique(np.asarray(pl.x_pe)[samples] // S)
    ok = (io.mirror and io.y_sym == "w_out" and io.memcpy_order == "ROW_MAJOR" and io.yr == io.xr
          and io.yL == io.xL == pl.MAX_X and io.y_words == io.x_words and pl.MAX_X == plS.MAX_X
          and io.xr == (0, 0, want_cols, S) and len(used) == want_cols and int(used.max()) == want_cols - 1
          and ioS.xr[2] == int(np.asarray(plS.x_pe)[samples].max() // S) + 1 <= S)

    def to_array(out, io_):
        """the (MAX_X, n_pes) w_out of every PE -> the memcpy array of io_'s region (ROW_MAJOR)"""
        x0, y0, w, hh = io_.xr
        cube = out.reshape(pl.MAX_X, S, S)[:, x0:x0 + w, y0:y0 + hh]            # [word][PE column][PE row]
        return np.ascontiguousarray(cube.transpose(2, 1, 0)).reshape(-1).astype(np.float32)

    b = np.zeros(K, dtype=np.float32)
    b[samples] = (rng.integers(1, 9, len(samples)) * 0.25).astype(np.float32)
    out, _ = dmr.emulate_mirror(pl, build_buffers(pl, b), dv)
    zref = dmr.gather_out(pl, out, samples)                                    # samples in x_rows order
    ydev = to_array(out, io)
    by_row = dict(zip(samples.tolist(), zref.tolist()))
    ok &= io.unpack_y(ydev).tolist() == zref.tolist()
    ok &= io.unpack_y_nat(ydev).tolist() == [by_row[r] for r in io.y_rows_nat.tolist()]
    ok &= io.unpack_y_dev(ydev).tolist() == [by_row[r] for r in io.y_rows_dev.tolist()]
    ok &= int(np.count_nonzero(ydev)) == int(np.count_nonzero(out))       # nothing of w_out outside the region
    # the caller in device layout: the y array IS the next x array (pack_x of the outputs), no pass
    io.operator_map(samples)
    xe = io.new_x()
    io.pack_x(zref, xe)
    ok &= io.same_layout and bool((xe == ydev).all())
    # the same system planned on all S columns (the homes before) gives the same outputs
    outS, _ = dmr.emulate_mirror(plS, build_buffers(plS, b),
                                 dmr.coupling_home_values(plS, D) if dv is not None else None)
    ok &= np.array_equal(dmr.gather_out(plS, outS, samples), zref)
    # batched / iterated launches (kernel NB > 1 on a mirror build): w_out's NB blocks follow x_local's, so result k
    # of a sample sits where its input k was
    pl.NB = 3
    io3 = DevIO(pl)
    batch_same = io3.xb_words == io3.yb_words and all(
        bool((io3.yb_src["plan"][kk][io3.xb_from] == io3.xb_dst[kk]).all()) for kk in range(3))
    pl.NB = 1
    ok &= batch_same

    class Dev:                                            # executes the calls in issue order; launch = the emulator
        def __init__(self):
            self.bt, self.o, self.calls = None, None, []

        def memcpy_h2d(self, sym, arr, x0, y0, w, hh, L, nonblock=False, **kw_):
            assert sym == "x_local" and (x0, y0, w, hh) == io.xr and L == io.xL and nonblock
            self.bt = np.zeros(K, dtype=np.float32)
            self.bt[io.x_rows] = arr[io.x_dst]
            assert np.count_nonzero(arr) == np.count_nonzero(self.bt)
            self.calls.append("h2d")
            return len(self.calls)

        def launch(self, name, nonblock=False):
            assert name == "dld_solve" and nonblock
            self.o, _ = dmr.emulate_mirror(pl, build_buffers(pl, self.bt), dv)
            self.calls.append("launch")

        def memcpy_d2h(self, arr, sym, x0, y0, w, hh, L, nonblock=False, **kw_):
            assert sym == "w_out" and (x0, y0, w, hh) == io.yr and L == io.yL and nonblock
            arr[:] = to_array(self.o, io)
            self.calls.append("d2h")
            return len(self.calls)

        def get_id(self, sym):
            return sym

        def task_wait(self, hd):
            pass
    KB = 3
    bs = [(rng.integers(1, 9, len(samples)) * np.float32(0.25)).astype(np.float32) for _ in range(KB)]
    outs = [np.zeros(len(samples), dtype=np.float32) for _ in range(KB)]
    dev = Dev()
    io.solve_queued(dev, "x_local", "w_out", bs, outs, [io.new_x() for _ in range(KB)],
                    [io.new_y() for _ in range(KB)], dict(order=io.memcpy_order), order="nat")
    ok &= dev.calls == ["h2d", "launch", "d2h"] * KB
    for kq in range(KB):
        bt = np.zeros(K, dtype=np.float32)
        bt[samples] = bs[kq]
        o_, _ = dmr.emulate_mirror(pl, build_buffers(pl, bt), dv)
        ok &= outs[kq].tolist() == dmr.gather_out(pl, o_, io.y_rows_nat).tolist()
    print(f"  mirror {preset or ('K=%d leaves=%d' % (K1, leaves))} S={S} CHUNK={chunk} D={'1' if dv is None else 'counts'}: {len(samples):,} samples, "
          f"{int(ccount.max())} in the busiest class, MAX_X {pl.MAX_X}: x region = w_out region {io.xr} x {io.xL} "
          f"({io.x_words / max(1, io.x_useful):.2f}x; all S columns: {ioS.xr}, "
          f"{ioS.x_words / max(1, ioS.x_useful):.2f}x); y array == next x array {io.same_layout} (batch arrays too: "
          f"{batch_same}); "
          f"solve_queued {KB} -> {'PASS' if ok else 'FAIL'}")
    return bool(ok)


def crop_case(preset, S, g, turned, K1=None, leaves=None):
    """The regions end at the last PE column (row, turned) with a home: every home inside, the first and the last
    column of each region used."""
    sysd = system(preset) if preset else build_system(dict(
        preset=None, K=K1, levels=10, leaves=leaves, b1=28.0, file=None, cutoffs=None, seed=3, val_seed=None,
        general=None, contract=False, val_lo=0.5, val_hi=1.5, diag_lo=1.0, diag_hi=2.0))
    N, h, K = sysd["N"], sysd["height"], sysd["K"]
    W = aux_width(S, g) if g else S
    cols = aux_cols(W, g) if g else None
    pi, _ = classes_for(N, h, S, "cyclic")
    rnd = rounds_for(N, pi, h, "round")
    y_rows = np.random.default_rng(1).random(K) < 0.4
    pl = plan_dld(N, pi, rnd, S, 64, valued=sysd["valued"], y_rows=y_rows, b_sources=True, x_homes="balanced",
                  y_homes="balanced")
    io = DevIO(pl, W, cols, turned)
    # the arrays still match the full-width plan arrays cut to the region, and the solve is right
    bt = rhs_for(sysd, pl.src_rows)
    full = pack_x(pl, bt).reshape(pl.MAX_X, S, S)
    if g:
        full = aux_expand("x_local", pack_x(pl, bt), pl.MAX_X, S, cols, W).reshape(pl.MAX_X, W, S)
    if turned:
        full = full.transpose(0, 2, 1)
    x0, y0, w_, hh = io.xr
    io_c = DevIO(pl, W, cols, turned, order="col")
    got = io_c.pack_x_full(bt, io_c.new_x())
    cut = np.ascontiguousarray(full[:, x0:x0 + w_, y0:y0 + hh]).reshape(-1)
    arr_ok = np.array_equal(got, cut) and int(np.count_nonzero(cut)) == int(np.count_nonzero(full))
    cc = np.arange(S) if cols is None else np.asarray(cols)
    xc = cc[np.asarray(pl.x_pe)[io.x_rows] // S]
    yc = cc[np.asarray(pl.y_pe) // S]
    a = 1 if turned else 0
    ok = (arr_ok and io.xr[a] == xc.min() and io.xr[a] + io.xr[2 + a] == xc.max() + 1
          and io.yr[a] == yc.min() and io.yr[a] + io.yr[2 + a] == yc.max() + 1)
    print(f"  crop {preset or ('K=%d leaves=%d' % (K1, leaves))} S={S} W={W} g={g} turned={int(turned)}: x {io.xr}, y {io.yr} -> {'OK' if ok else 'FAIL'}")
    return bool(ok)


def bytes_per_pe_nb(pl, nb):
    from dld_plan import bytes_per_pe
    pl.NB = 1
    b1 = bytes_per_pe(pl)
    pl.NB = nb
    return bytes_per_pe(pl) == b1 + (nb - 1) * (pl.MAX_X + pl.MAX_Y) * 4


def native_case():
    """io_native.so (if built): gather / scatter equal numpy's, and the half conversions equal numpy's float16
    rounding bit for bit, on random magnitudes and the edge values."""
    import dld_io
    if not dld_io.load_native():
        print("  io_native.so not built (bash build_io_native.sh): numpy paths only")
        return True
    rng = np.random.default_rng(0)
    v = np.concatenate([(rng.standard_normal(400_000) * np.exp(rng.uniform(-45, 12, 400_000))).astype(np.float32),
                        np.array([0.0, -0.0, 1.0, 65504.0, 65519.99, 65520.0, 1e10, -1e10, np.inf, -np.inf, 2.98e-8,
                                  2.9802322e-8, 5.96e-8, 6.1035156e-05, 1.0004883, 1.0014648, 3.0e-45], dtype=np.float32)])
    idx = rng.permutation(len(v)).astype(np.int64)
    dst = np.zeros(len(v), dtype=np.float16)
    dld_io.par_scatter(dst, idx, v)
    ref = np.zeros(len(v), dtype=np.float16)
    with np.errstate(over="ignore"):
        ref[idx] = v.astype(np.float16)
    ok = np.array_equal(dst.view(np.uint16), ref.view(np.uint16))
    h = rng.integers(0, 65536, 500_000).astype(np.uint16).view(np.float16)
    h = np.ascontiguousarray(h[np.isfinite(h)])
    ix = rng.permutation(len(h)).astype(np.int64)
    out = np.zeros(len(h), dtype=np.float32)
    ok &= np.array_equal(dld_io.par_gather(h, ix, out), h[ix].astype(np.float32))
    ok &= np.array_equal(dld_io.par_gather(h, ix, out, 0.25), h[ix].astype(np.float32) * np.float32(0.25))
    # several interleaved vectors in one pass (the Ritz read): word q * step + j of each PE's block
    if dld_io._COLS:
        for step, kk in ((1, 8), (2, 6), (3, 1)):
            blk = rng.random(300_007 * kk * step, dtype=np.float32)
            base = np.ascontiguousarray(rng.permutation(300_007).astype(np.int64) * (kk * step)
                                        + rng.integers(0, step, 300_007))
            oc = [np.empty(len(base), dtype=np.float32) for _ in range(kk)]
            dld_io.par_gather_cols(blk, base, oc, step)
            ok &= all(np.array_equal(oc[q], blk[base + q * step]) for q in range(kk))
    # every finite half, in an order that is not a multiple of 8 long, through both conversions (F16C where the CPU
    # has it, and the table), on 1 thread and on the pool
    allh = np.arange(65536, dtype=np.uint16).view(np.float16)
    allh = np.ascontiguousarray(np.tile(allh[np.isfinite(allh)], 4)[:-3])
    ia = rng.permutation(len(allh)).astype(np.int64)
    oa = np.zeros(len(allh), dtype=np.float32)
    has = dld_io.f16c(1)
    for on in ((1, 0) if has else (0,)):
        dld_io.f16c(on)
        for nt in (1, 4):
            dld_io.set_threads(nt)
            ok &= np.array_equal(dld_io.par_gather(allh, ia, oa).view(np.uint32), allh[ia].astype(np.float32).view(np.uint32))
            ok &= np.array_equal(dld_io.par_gather(allh, ia, oa, 0.5), allh[ia].astype(np.float32) * np.float32(0.5))
    dld_io.f16c(1)
    dld_io.set_threads(dld_io._NT)
    print(f"  half -> float: {'F16C and table' if has else 'table (no F16C on this CPU)'} checked on every finite half")
    # packed outputs: the vector decode (AVX2, where the CPU has it) and the scalar loop against numpy and against
    # the definition (top 24 / 21 bits, rest at midpoint, zero stays zero), on values of every kind (zeros, both
    # signs, every finite exponent, subnormals), a count that is not a multiple of 4, on 1 thread and on the pool
    hasv = dld_io.simd(1)
    for yp in (2, 3):
        ng = 70_001
        vals = rng.integers(0, 2 ** 32, ng * yp, dtype=np.uint64).astype(np.uint32)
        vals[(vals & np.uint32(0x7F800000)) == np.uint32(0x7F800000)] ^= np.uint32(0x00800000)   # finite values only
        vals[rng.integers(0, len(vals), 5000)] = 0
        vals[rng.integers(0, len(vals), 5000)] &= np.uint32(0x80000000)          # +0 and -0
        vf = vals.view(np.float32)
        src16 = np.ascontiguousarray(np.concatenate([pack_ref(vf, yp), np.zeros(4, dtype=np.uint16)]))
        v = rng.permutation(ng * yp)[:ng * yp - 3].astype(np.int64)
        code = 4 * ((yp + 1) * (v // yp)) + v % yp
        want = fpq(vf[v], 24 if yp == 2 else 21)
        ok &= np.array_equal(dld_io.unpack_bits(src16, code, yp).view(np.uint32), want.view(np.uint32))
        op = np.zeros(len(code), dtype=np.float32)
        for on in ((1, 0) if hasv else (0,)):
            dld_io.simd(on)
            for nt in (1, 4):
                dld_io.set_threads(nt)
                got = dld_io.par_gather_pack(src16, code, op, 1.0, yp)
                ok &= np.array_equal(np.asarray(got).view(np.uint32), want.view(np.uint32))
                fin = np.isfinite(want)
                got = np.asarray(dld_io.par_gather_pack(src16, code, op, 0.5, yp))
                ok &= np.array_equal(got[fin], want[fin] * np.float32(0.5))
    dld_io.simd(1)
    dld_io.set_threads(dld_io._NT)
    print(f"  packed outputs (y24, y21): {'AVX2 and scalar' if hasv else 'scalar (no AVX2 path on this CPU)'} decode "
          f"checked against the definition on random bit patterns -> {'OK' if ok else 'FAIL'}")
    src = rng.random(900_000).astype(np.float32)
    gi = rng.permutation(len(src))[:500_000].astype(np.int64)
    o = np.zeros(len(gi), dtype=np.float32)
    ok &= np.array_equal(dld_io.par_gather(src, gi, o), src[gi])
    d = np.zeros(len(src), dtype=np.float32)
    dld_io.par_scatter(d, gi, o)
    ok &= np.array_equal(d[gi], o)
    print(f"  io_native.so: gather, scatter and float16 rounding equal numpy -> {'OK' if ok else 'FAIL'}")
    return bool(ok)


def main():
    ok = True
    print("=== x_cols (b~ homes in the first k PE columns)")
    for a in (("tiny", 8, 64, 2), ("tiny", 8, 64, 8), ("small", 16, 128, 3)):
        ok &= xcols_case(*a)
    print("=== balance_sched (class swaps that keep the rounds)")
    for a in (("tiny", 8, 64, 0.6), ("small", 16, 128, 0.5), ("small", 32, 128, 0.8)):
        ok &= balance_case(*a)
    print("=== DOWN (G v)")
    for a in (("tiny", 8, 64, None, False), ("small", 16, 128, 2, False), ("small", 16, 128, 4, True)):
        ok &= down_case(*a)
    print("=== DevIO (regions and index maps)")
    for a in (("tiny", 8, 0, False, None), ("tiny", 8, 0, False, 2), ("tiny", 8, 4, False, None), ("tiny", 8, 4, False, 3),
              ("tiny", 8, 4, True, None), ("small", 12, 4, True, None), ("small", 16, 0, False, 4)):
        ok &= devio_case(*a)
    print("=== regions cut to the PE columns with homes")
    for a in (("tiny", 8, 0, False), ("tiny", 8, 4, False), ("small", 12, 4, True), (None, 16, 0, False, 3000, 150),
              (None, 16, 4, False, 3000, 150), (None, 16, 4, True, 3000, 150)):
        ok &= crop_case(*a)
    print("=== --mirror: w_out at the x homes (y side = x side, x_cols auto, no pass between applications)")
    for a in (("tiny", 1, 8, 64, None), ("tiny", 2, 8, 32, "counts"), ("small", 5, 16, 128, "counts"),
              ("tiny", 4, 12, 64, "counts", 0.3),
              (None, 3, 16, 64, "counts", 0.6, 3000, 150),       # ~9 samples per class: 10 of 16 columns
              (None, 7, 8, 64, "counts", 0.6, 1500, 100),        # 12-13 per class, 2 per PE: 7 of 8 columns
              (None, 9, 16, 64, None, 0.6, 6000, 400)):          # 25 per class, 2 per PE: 13 of 16 columns
        ok &= mirror_case(*a)
    print("=== DevIO.operator_map (a caller in the x array's layout: y array -> next x array in one pass)")
    for a in (("tiny", 8, 2, "col"), ("tiny", 8, 8, "row"), ("small", 16, 4, "row")):
        ok &= opmap_case(*a)
    print("=== y_order xhome (fused: output homes follow the x array's order)")
    for a in (("tiny", 8, 2), ("tiny", 8, 8), ("small", 16, 4)):
        ok &= xhome_case(*a)
    print("=== --same-homes (fused: a sample's input and output on one PE; the y array is the next x array)")
    for a in ((1500, 40, 8, 64, 0), (1500, 40, 8, 64, 1), (6000, 180, 16, 128, 0)):
        ok &= same_case(*a)
    print("=== --same-homes --same-lanes --same-words (several samples per PE; kernel YDST)")
    for a in ((1500, 40, 8, 4, 2), (6000, 180, 16, 8, 2), (6000, 180, 16, 6, 3)):
        ok &= same_words_case(*a)
    print("=== DevIO.solve_queued (stand-in runtime: the host emulator)")
    for a in (("tiny", 8, None, 0, "nat"), ("tiny", 8, 2, 1, "dev"), ("small", 12, 3, 3, "plan"), ("tiny", 8, 2, 2, "nat")):
        ok &= queued_case(*a)
    print("=== two-region y read (tail_range, DevIO head + tail)")
    for a in (("tiny", 8, 0), ("small", 16, 0), ("small", 16, 1), ("tiny", 8, 1)):
        ok &= tail_case(*a)
    print("=== few outputs: the y read over a range of PE columns (output_range)")
    for a in (("tiny", 8, 0.7, 0, "row"), ("small", 16, 0.7, 0, "col"), ("small", 12, 0.5, 1, "row"),
              ("small", 16, 0.3, 0, "row"), ("small", 16, 0.7, 0, "row", True), ("tiny", 8, 0.6, 1, "row", True)):
        ok &= yrange_case(*a)
    ok &= yrange_case("tiny", 8, 0.5, 0, "row", True, 1)          # moved rows one more round after a far input
    print("=== batched launch (DevIO.solve_batched, kernel dld_batch)")
    for a in (("tiny", 8, 2, 3, "row", "nat"), ("tiny", 8, None, 2, "col", "plan"), ("small", 12, 3, 4, "row", "dev"),
              ("small", 16, 2, 4, "row", "nat", True), ("small", 16, 2, 2, "col", "nat", True)):
        ok &= batched_case(*a)
    print("=== output homes in row order (plan_dld y_order)")
    for preset, S, frac in [("tiny", 8, 0.6), ("small", 16, 0.4), ("small", 12, 1.0)]:
        ok &= yorder_case(preset, S, frac)
    print("=== packed outputs (24 and 21 bits per value)")
    for preset, S, yp, frac, parts in [("tiny", 8, 2, 0.6, 1), ("tiny", 8, 3, 0.6, 1), ("small", 12, 2, 0.5, 3),
                                       ("small", 12, 3, 0.5, 2), ("tiny", 8, 2, 0.31, 1), ("tiny", 8, 3, 0.33, 1)]:
        ok &= pack_case(preset, S, yp, frac, parts)
    print("=== native host pack / unpack")
    ok &= native_case()
    print("\nALL PASS" if ok else "\nSOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
