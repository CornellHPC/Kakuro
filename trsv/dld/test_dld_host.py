#!/usr/bin/env python3
"""
test_dld_host.py — host-only validation of the DLD solver (no SDK).

Per case: build the system (dld_matrix), class map + rounds, plan, then
  1. rebuild N from the per-PE tables (values included) and compare with the original,
  2. check the chunking against trsv/ v1 when π = i mod S and rounds = levels (same chunks, same x homes),
  3. run the host emulator (device float32 order, two-phase chain, diagonal local solve) and compare x
     with the float64 reference: err_i = |x_i - ref_i| / max(1, scale_i), scale = (I-|N|)^{-1}|b~|.

  python3 test_dld_host.py                       # default sweep (binary/valued GRG, general factor, S 1..16)
  python3 test_dld_host.py --preset small --S 16 --chunk 128 --val-seed 3 --classes tail
  python3 test_dld_host.py --file ../../chr1.merged.igd.final_A.npz --cutoffs ... --S 755 --plan-only
"""
import argparse
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE)); sys.path.insert(0, _HERE)

from dld_matrix import build_system, reference_solve_N, scale_solve_N, add_matrix_args, matrix_cfg   # noqa: E402
from dld_plan import (classes_for, rounds_for, plan_dld, build_buffers, reconstruct_N, emulate,       # noqa: E402
                      gather_y, describe, bytes_per_pe, default_G, ready_keys, defer_outputs, check_map2,
                      nz_tables)


def run_case(cfg, S, chunk, G, cls_mode, rnd_mode, plan_only=False, emulate_on=True, tol=1e-4, order="index", defer=False,
             x_homes="legacy", y_homes="legacy", packnz=True):
    t0 = time.perf_counter()
    sysd = build_system(cfg)
    N, d, height = sysd["N"], sysd["d"], sysd["height"]
    print(f"\n=== {sysd['kind']}: K={sysd['K']:,} nnz={sysd['nnz']:,} heights={int(height.max())+1} | "
          f"S={S} CHUNK={chunk} G={G} classes={cls_mode} rounds={rnd_mode}  ({time.perf_counter()-t0:.1f}s)")
    pi, cinfo = classes_for(N, height, S, cls_mode, verbose=True)
    rnd = rounds_for(N, pi, height, rnd_mode)
    if cls_mode == "tail" and rnd_mode == "round":
        rt = rounds_for(N, pi, height, "round")
        assert (rt == rnd).all()
    if defer:
        rnd, nout = defer_outputs(N, rnd)
        print(f"  deferred {nout:,} rows without consumers to the final round")
    key = ready_keys(N, pi, rnd, height, S) if order == "ready" else None
    y_rows = None
    if cfg.get("_y_share"):
        y_rows = np.random.default_rng(1).random(sysd["K"]) < cfg["_y_share"]
    b_src = bool(cfg.get("_b_sources"))
    pl = plan_dld(N, pi, rnd, S, chunk, G, valued=sysd["valued"], row_key=key, y_rows=y_rows, b_sources=b_src,
                  x_homes=x_homes, y_homes=y_homes, packnz=packnz)
    print(describe(pl))
    # how long a piece has to wait: mean need[] position relative to the chunk's first possible start
    print(f"  row order {order}, defer {defer}: rounds {pl.NR}, mean need {pl.need.mean():.2f}")
    if plan_only:
        return True
    ok = True
    rng = np.random.default_rng(cfg.get("seed", 0) + 1)
    b = rng.random(sysd["K"])
    if sysd["valued"]:
        b = b * np.where(rng.random(sysd["K"]) < 0.5, -1.0, 1.0)
    if cfg.get("_b_sources"):
        b[np.diff(N.indptr) > 0] = 0.0
    bt = b / d
    bufs = build_buffers(pl, bt.astype(np.float32))
    Nr = reconstruct_N(pl, bufs)
    Nf = N.astype(np.float32).astype(np.float64)
    diff = abs(Nr - Nf)
    same = Nr.nnz == N.nnz and (diff.max() if diff.nnz else 0.0) == 0.0
    print(f"  tables -> N rebuild: {'OK' if same else 'MISMATCH'} (nnz {Nr.nnz:,} vs {N.nnz:,})")
    ok &= same
    if cls_mode == "cyclic" and rnd_mode == "level" and sysd["cut"] is not None and x_homes == "legacy":
        from trsv_partition import plan_partition, build_buffers as v1_buffers
        p1 = plan_partition(N, sysd["cut"], S, chunk)
        b1 = v1_buffers(p1, bt.astype(np.float32))
        eq = (np.array_equal(p1.len_tab, pl.len_tab) and np.array_equal(p1.Q_mp, pl.Q)
              and np.array_equal(b1["x_local"][0], bufs["x_local"][0]))
        print(f"  chunks == trsv/ v1 (cyclic, levels): {'OK' if eq else 'MISMATCH'}")
        ok &= eq
    if emulate_on:
        t1 = time.perf_counter()
        ref = reference_solve_N(N, height, bt)
        scale = scale_solve_N(N, height, bt)
        yl0 = emulate(pl, bufs)
        y = gather_y(pl, yl0).astype(np.float64)
        err = np.abs(y - ref[pl.y_sel]) / np.maximum(1.0, scale[pl.y_sel])
        good = err.max() < tol
        print(f"  emulate vs float64 reference: max err {err.max():.2e} (scale max {scale.max():.3e}, "
              f"|x| max {np.abs(ref).max():.3e}, {time.perf_counter()-t1:.1f}s) -> {'PASS' if good else 'FAIL'}")
        ok &= good
    # byte offsets, the only form: every index the @maps read is index * 4 in each 16-bit half (the
    # rebuild and the emulator above decode them), and no two-word nz_pos table is built
    u = bufs["nz_slot"][0].view(np.uint32)
    enc = (not (u & 0x30003).any() and not (bufs["red_pos"][0] & 3).any()
           and not (bufs["loc_pair"][0].astype(np.uint32) & 0x30003).any() and "nz_pos" not in bufs)
    print(f"  byte-offset tables: index * 4 in every half word, no nz_pos: {'OK' if enc else 'MISMATCH'}")
    ok &= enc
    if not sysd["valued"]:
        # MAP2 (two nonzeros per @map callback): the same matrix from the paired table, pairs with two different
        # slots, the pads the rule says (counted here from the single form's table, segment by segment), the
        # emulator against the reference, and nothing else of the plan changed
        p2 = plan_dld(N, pi, rnd, S, chunk, G, valued=False, row_key=key, y_rows=y_rows, b_sources=b_src,
                      x_homes=x_homes, y_homes=y_homes, packnz=packnz, map2=True)
        f2 = build_buffers(p2, bt.astype(np.float32))
        N2 = reconstruct_N(p2, f2)
        d2 = abs(N2 - Nf)
        okp, txt = check_map2(p2, f2)
        sl1, _ps = nz_tables(pl, bufs)
        seg1 = bufs["nz_seg"][0].reshape(pl.MAX_CH + 1, pl.n_pes)
        want = 0
        for pe_ in np.flatnonzero(seg1[pl.MAX_CH] > 0):
            for c_ in np.flatnonzero(np.diff(seg1[:, pe_]) > 0):
                sg = sl1[seg1[c_, pe_]:seg1[c_ + 1, pe_], pe_]
                n_ = len(sg)
                q_ = max(0, 2 * int(np.unique(sg, return_counts=True)[1].max()) - n_)
                want += q_ + ((n_ + q_) & 1)
        same_rest = all(np.array_equal(f2[k_][0], bufs[k_][0]) for k_ in bufs
                        if k_ not in ("nz_slot", "nz_seg", "red_pos"))
        good2 = (N2.nnz == N.nnz and (d2.max() if d2.nnz else 0.0) == 0.0 and okp and p2.n_pad == want
                 and p2.MAX_SLOTS == pl.MAX_SLOTS + 1 and p2.MAX_NNZ % 2 == 0 and same_rest
                 and bytes_per_pe(p2) >= bytes_per_pe(pl))
        msg = (f"  MAP2 tables: rebuild {'OK' if N2.nnz == N.nnz else 'MISMATCH'}, {txt}, by the rule {want:,}, "
               f"MAX_NNZ {pl.MAX_NNZ} -> {p2.MAX_NNZ}, other tables same: {same_rest}")
        if emulate_on:
            y2 = gather_y(p2, emulate(p2, f2)).astype(np.float64)
            e2 = np.abs(y2 - ref[p2.y_sel]) / np.maximum(1.0, scale[p2.y_sel])
            good2 &= bool(e2.max() < tol)
            msg += f", emulate max err {e2.max():.2e}"
        print(msg + f" -> {'OK' if good2 else 'FAIL'}")
        ok &= bool(good2)
        del p2, f2
    # the driver's call: the plan's per-nonzero tables are dropped as their buffers are built; the buffers are the same
    b2 = build_buffers(pl, bt.astype(np.float32), consume=True)
    same2 = list(b2) == list(bufs) and all(L == bufs[k][1] and np.array_equal(a_, bufs[k][0]) for k, (a_, L) in b2.items())
    same2 &= pl.nz_slot_tab is None and pl.nz_pos_tab is None and pl.nz_val_tab is None
    if not same2:
        print("  build_buffers(consume=True) differs from the default -> FAIL")
    ok &= same2
    return ok


def homes_check(cfg, S, chunk, G, cls_mode, rnd_mode, x_homes, y_homes):
    """Balanced homes hold ceil(rows of the busiest class / S) per PE, and y equals the legacy plan's y exactly."""
    sysd = build_system(cfg)
    N, d, height = sysd["N"], sysd["d"], sysd["height"]
    pi, _ = classes_for(N, height, S, cls_mode)
    rnd = rounds_for(N, pi, height, rnd_mode)
    y_rows = np.random.default_rng(1).random(sysd["K"]) < cfg["_y_share"] if cfg.get("_y_share") else None
    b_src = bool(cfg.get("_b_sources"))
    kw = dict(valued=sysd["valued"], y_rows=y_rows, b_sources=b_src)
    pb = plan_dld(N, pi, rnd, S, chunk, G, x_homes=x_homes, y_homes=y_homes, **kw)
    pl0 = plan_dld(N, pi, rnd, S, chunk, G, **kw)
    ok = True
    if x_homes == "balanced":
        brows = np.flatnonzero(np.diff(N.indptr) == 0) if b_src else np.arange(sysd["K"])
        want = -(-int(np.bincount(pi[brows], minlength=S).max()) // S) if len(brows) else 1
        ok &= pb.MAX_X == max(1, want)
    if y_homes == "balanced":
        want = -(-int(np.bincount(pi[pl0.y_sel], minlength=S).max()) // S)
        ok &= pb.MAX_Y == max(1, want)
    rng = np.random.default_rng(cfg.get("seed", 0) + 1)
    b = rng.random(sysd["K"])
    if b_src:
        b[np.diff(N.indptr) > 0] = 0.0
    bt = (b / d).astype(np.float32)
    yb = gather_y(pb, emulate(pb, build_buffers(pb, bt)))
    y0 = gather_y(pl0, emulate(pl0, build_buffers(pl0, bt)))
    assert np.array_equal(pb.y_sel[np.argsort(pb.y_sel)], pl0.y_sel[np.argsort(pl0.y_sel)])
    yb, y0 = yb[np.argsort(pb.y_sel)], y0[np.argsort(pl0.y_sel)]
    same = np.array_equal(yb, y0)
    rel = float(np.max(np.abs(yb.astype(np.float64) - y0) / np.maximum(1.0, np.abs(y0)))) if len(y0) else 0.0
    # y homes alone: bit-identical; balanced x homes move where b~ enters the chain, so f32 sums may differ in the last bits
    ok &= same if x_homes == "legacy" else rel < 1e-5
    print(f"  homes: x {pl0.MAX_X} -> {pb.MAX_X} ({x_homes}), y {pl0.MAX_Y} -> {pb.MAX_Y} ({y_homes}); "
          f"outputs vs legacy plan: {'bit-identical' if same else f'max rel diff {rel:.1e}'} -> {'OK' if ok else 'FAIL'}")
    return ok


def contract_case(cfg, rhs=None, tol=0.0):
    """Exactness of the alias contraction: with b only on rows without inputs, solving the contracted system and
    reading x through `alias` must reproduce the full solve at every original row (bit for bit in float64: the
    contraction removes only additions of nothing). With rhs (grg_rhs.py) also against pygrgl at every node."""
    full = dict(cfg, contract=False)
    sf = build_system(full)
    sc = build_system(dict(cfg, contract=True))
    K, K2 = sf["K"], sc["K"]
    print(f"\n=== contraction: {sc['kind']}, heights {int(sf['height'].max()) + 1} -> {int(sc['height'].max()) + 1}, valued {sc['valued']}")
    if rhs:
        r = np.load(rhs)
        bfull = np.zeros(K); bfull[r["sample_new_ids"]] = r["w"][0]
    else:
        bfull = np.random.default_rng(cfg.get("seed", 0)).random(K)
        bfull[np.diff(sf["N"].indptr) > 0] = 0.0
    xf = reference_solve_N(sf["N"], sf["height"], bfull)
    bc = np.zeros(K2)
    src = np.flatnonzero(np.diff(sf["N"].indptr) == 0)
    bc[sc["alias"][src]] = bfull[src]
    xc = reference_solve_N(sc["N"], sc["height"], bc)
    e = np.abs(xc[sc["alias"]] - xf)
    good = e.max() <= tol
    print(f"  contracted vs full, float64, all {K:,} rows: max |diff| {e.max():.3e} -> {'PASS' if good else 'FAIL'}")
    if rhs:
        ref = r["y_grg"][0]
        ee = np.abs(xc[sc["alias"]] - ref) / np.maximum(1.0, np.abs(ref))
        print(f"  vs pygrgl '{r['labels'][0]}', all nodes: max rel err {ee.max():.3e}")
        good &= ee.max() < 1e-6
    return good, sc


def fused_case(preset, seed, S, chunk, G, cls_mode, scale, share=0.6, tol=1e-4, valp=False, seq=False):
    """--fused (UP -> scale -> DOWN as one system of 2K rows):
      1. its second half equals the DOWN solve of D * (UP's outputs), computed with the two separate systems
      2. plan (b on UP's sample rows, outputs on DOWN's sample rows, balanced homes, packed nonzeros), tables -> N,
         emulator against the float64 reference."""
    import tempfile
    from dld_matrix import fused_scale_values
    base = dict(preset=preset, K=None, levels=14, leaves=None, b1=28.0, file=None, cutoffs=None, seed=seed,
                val_seed=None, general=None, contract=False, val_lo=0.5, val_hi=1.5, diag_lo=1.0, diag_hi=2.0)
    K = build_system(dict(base))["K"]
    rng = np.random.default_rng(seed + 100)
    mut = np.flatnonzero(rng.random(K) < share)                  # "mutation nodes": some of them samples
    with tempfile.TemporaryDirectory() as td:
        op = os.path.join(td, "outputs.npy")
        np.save(op, mut)
        cfg = dict(base, outputs=op)
        if scale == "counts":
            # the real weights of G G^T: the number of mutations on each node (most nodes have one)
            cnt = np.where(rng.random(K) < 0.75, 1.0, rng.integers(2, 7, K).astype(np.float64))
            scale = os.path.join(td, "counts.npy")
            np.save(scale, cnt)
        sU, sD = build_system(cfg), build_system(dict(cfg, down=True))
        sF = build_system(dict(cfg, fused=True, fused_scale=scale))
        D = fused_scale_values(K, scale)
    print(f"\n=== {sF['kind']}: K={sF['K']:,} nnz={sF['nnz']:,} heights={int(sF['height'].max()) + 1} "
          f"valued={sF['valued']} | S={S} CHUNK={chunk} G={G} classes={cls_mode}")
    src = np.diff(sU["N"].indptr) == 0
    b = rng.random(K) * src
    y = reference_solve_N(sU["N"], sU["height"], b)
    v = np.zeros(K)
    v[K - 1 - mut] = D[mut] * y[mut]
    z = reference_solve_N(sD["N"], sD["height"], v)
    b2 = np.concatenate([b, np.zeros(K)])
    xF = reference_solve_N(sF["N"], sF["height"], b2)
    e1 = float(np.abs(xF[:K] - y).max() / max(1.0, np.abs(y).max()))
    e2 = float(np.abs(xF[K:] - z).max() / max(1.0, np.abs(z).max()))
    ok = e1 < 1e-12 and e2 < 1e-12
    ok &= np.array_equal(sF["b_rows"], np.concatenate([src, np.zeros(K, dtype=bool)]))
    ok &= np.array_equal(sF["y_rows"], np.concatenate([np.zeros(K, dtype=bool), src[::-1]]))
    ok &= sF["valued"] == bool((D[mut] != 1.0).any())
    print(f"  one system == UP, scale by D, DOWN: first half {e1:.1e}, second half {e2:.1e} (relative to the largest "
          f"value {np.abs(z).max():.3e}); b rows = UP's samples, output rows = DOWN's samples -> {'OK' if ok else 'FAIL'}")
    N, height = sF["N"], sF["height"]
    if seq:
        # what fused_gate.py --fused-rounds seq writes (its default): the class maps of the two halves, and the UP
        # half's rounds followed by the DOWN half's. Rows are then later than their earliest round.
        pu, _ = classes_for(sU["N"], sU["height"], S, cls_mode)
        pd, _ = classes_for(sD["N"], sD["height"], S, cls_mode)
        ru, rd = rounds_for(sU["N"], pu, sU["height"], "round"), rounds_for(sD["N"], pd, sD["height"], "round")
        pi = np.concatenate([pu, pd])
        rnd = np.concatenate([ru, int(ru.max()) + 1 + rd])
        asap = rounds_for(N, pi, height, "round")
        ok &= bool((rnd >= asap).all()) and bool((rnd > asap).any())
        print(f"  rounds UP then DOWN: {int(ru.max()) + 1} + {int(rd.max()) + 1} (earliest-round schedule: "
              f"{int(asap.max()) + 1}); {int((rnd > asap).sum()):,} rows later than their earliest round "
              f"-> {'OK' if ok else 'FAIL'}")
    else:
        pi, _ = classes_for(N, height, S, cls_mode)
        rnd = rounds_for(N, pi, height, "round")
    pl = plan_dld(N, pi, rnd, S, chunk, G, valued=sF["valued"], y_rows=sF["y_rows"], b_rows=sF["b_rows"],
                  x_homes="balanced", y_homes="balanced", packnz=True, x_cols=min(2, S), y_order="natural", valp=valp)
    print(describe(pl))
    if valp:
        # values only for the non-unit nonzeros: fewer than the nonzeros, and the tables are smaller by the difference
        full_b = bytes_per_pe(pl)
        pl.valp = False
        ok &= pl.MAX_VNZ < pl.MAX_NNZ and bytes_per_pe(pl) - full_b == 4 * (pl.MAX_NNZ - pl.MAX_VNZ - pl.MAX_CH - 1)
        pl.valp = True
        print(f"  values on the non-unit nonzeros only: {pl.MAX_VNZ} of {pl.MAX_NNZ} on the busiest PE, {full_b:,} B/PE "
              f"-> {'OK' if ok else 'FAIL'}")
    bt = b2.astype(np.float32)
    bufs = build_buffers(pl, bt)
    Nr = reconstruct_N(pl, bufs)
    diff = abs(Nr - N.astype(np.float32).astype(np.float64))
    same = Nr.nnz == N.nnz and (diff.max() if diff.nnz else 0.0) == 0.0
    ref = reference_solve_N(N, height, bt.astype(np.float64))
    scl = scale_solve_N(N, height, bt.astype(np.float64))
    yv = gather_y(pl, emulate(pl, bufs)).astype(np.float64)
    err = np.abs(yv - ref[pl.y_sel]) / np.maximum(1.0, scl[pl.y_sel])
    good = same and err.max() < tol and (pl.y_sel >= K).all() and len(pl.y_sel) == int(src.sum())
    print(f"  tables -> N rebuild: {'OK' if same else 'MISMATCH'}; emulate vs float64 reference on the "
          f"{len(pl.y_sel):,} outputs: max err {err.max():.2e} -> {'PASS' if good else 'FAIL'}")
    return bool(ok and good)


def compile_defaults_check():
    """compile_dld.py's options left unset resolve to the fastest build the kernel and the other options allow
    (fast_defaults): combine 1, autozero 1, colbuf 2, packnz 1, pt16 1, balanced x / y homes,
    rp16 1 on the square kernel for the wafer; rp16 0 on an auxiliary kernel and on a simulator build (--local) with
    both home tables balanced; a value given by hand is kept."""
    import compile_dld as cd

    def mk(argv, local=False):
        ap = argparse.ArgumentParser()
        cd.add_plan_args(ap)
        for o in ("--combine", "--colbuf", "--autozero"):       # main()'s own options, as it declares them
            ap.add_argument(o, type=int, default=None)
        a = ap.parse_args(argv)
        a.local = local                                         # main()'s --local (a simulator build)
        return a, cd.plan_cfg(a)

    # unset homes are balanced; a wafer build keeps the 16-bit slot table with them, a simulator build not
    a, p = mk(["--S", "8"])
    ok = (a.combine, a.autozero, a.colbuf, a.packnz, a.rp16, p["packnz"], p["rp16"]) == (1, 1, 2, 1, 1, 1, 1)
    ok &= (a.x_homes, a.y_homes, p["x_homes"], p["y_homes"]) == ("balanced",) * 4
    ok &= a.pt16 == 1 and p["pt16"] == 1
    a, p = mk(["--S", "8"], local=True)
    ok &= a.rp16 == 0 and p["rp16"] == 0 and a.x_homes == "balanced"
    a, p = mk(["--S", "8", "--packnz", "1", "--rp16", "0", "--colbuf", "1", "--combine", "0", "--autozero", "0",
               "--pt16", "0"])
    ok &= (a.combine, a.autozero, a.colbuf, a.packnz, a.rp16, a.pt16, p["pt16"], p["packnz"]) == (0, 0, 1, 1, 0, 0, 0, 1)
    try:                                                    # --packnz 0 is gone (byte offsets need the packed word)
        mk(["--S", "8", "--packnz", "0"])
        ok = False
    except SystemExit:
        pass
    a, p = mk(["--S", "16", "--x-homes", "balanced", "--y-homes", "balanced"], local=True)
    ok &= a.rp16 == 0 and p["rp16"] == 0
    a, p = mk(["--S", "16", "--x-homes", "legacy", "--y-homes", "legacy"])
    ok &= a.rp16 == 1 and (p["x_homes"], p["y_homes"]) == ("legacy", "legacy")
    a, p = mk(["--S", "16", "--x-homes", "legacy"], local=True)
    ok &= a.rp16 == 1 and (a.x_homes, a.y_homes) == ("legacy", "balanced")
    for extra in ([], ["--aux-rows", "1"]):
        a, p = mk(["--S", "13", "--aux", "3"] + extra)
        ok &= a.rp16 == 0 and a.packnz == 1 and a.colbuf == 2 and p["aux"] == 3
        ok &= a.pt16 == 0 and p["pt16"] == 0           # no PT16 in the auxiliary kernels
    print(f"compile defaults (unset options -> the fastest build; given ones kept): {'OK' if ok else 'FAIL'}")
    return bool(ok)


def check_file_loading():
    # Duplicate uint8 weights must be widened before summation (240 + 60).
    with TemporaryDirectory() as tmp:
        graph, levels = Path(tmp) / "graph.npz", Path(tmp) / "levels.npy"
        np.save(levels, [0, 1, 2, 3])
        A = sparse.csr_matrix((np.array([5, 240, 60], np.uint8), [1, 0, 0], [0, 0, 0, 3]), shape=(3, 3))
        sparse.save_npz(graph, A)
        system = build_system(dict(file=graph, cutoffs=levels))
        assert system["valued"] and system["N"][2, 0] == 300 and system["N"][2, 1] == 5

        # A zero-weight dependency still contributes a height. Node 1 is isolated.
        # Original edges (2,0), (3,0), (3,2) become (3,1), (3,0), (1,0)
        # in reversed coordinates, with the original weights attached to their edges.
        A = sparse.csr_matrix(([5., -2., 0.], [0, 0, 2], [0, 0, 0, 1, 3]), shape=(4, 4))
        sparse.save_npz(graph, A)
        np.save(levels, [0, 2, 3, 4])
        down = build_system(dict(file=graph, cutoffs=levels, down=True))
        D = down["N"]
        np.testing.assert_array_equal(D.indptr, [0, 0, 1, 1, 3])
        np.testing.assert_array_equal(D.indices, [0, 0, 1])
        np.testing.assert_array_equal(D.data, [0., -2., 5.])
        np.testing.assert_array_equal(down["height"], [0, 1, 0, 2])

        # A stored diagonal zero in a later block violates strict triangularity.
        n = (1 << 18) + 1
        np.save(levels, [0, n])
        sparse.save_npz(graph, sparse.csr_matrix(([0.], ([n - 1], [n - 1])), shape=(n, n)))
        try:
            build_system(dict(file=graph, cutoffs=levels))
        except AssertionError as err:
            assert "strictly lower" in str(err)
        else:
            raise AssertionError("accepted a diagonal entry")


def main():
    ap = argparse.ArgumentParser()
    add_matrix_args(ap)
    ap.add_argument("--contract-check", default=None, nargs="?", const="", help="check --contract exactness [rhs.npz]")
    ap.add_argument("--S", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--G", type=int, default=None)
    ap.add_argument("--classes", default="cyclic", choices=["cyclic", "tail", "near", "level", "levelcyc"])
    ap.add_argument("--rounds", default="round", choices=["round", "level"])
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--no-emulate", action="store_true")
    args = ap.parse_args()
    if args.contract_check is not None:
        good, sc = contract_case(matrix_cfg(args), args.contract_check or None)
        for cm in ("cyclic", "tail"):
            S_ = args.S or 755
            pi, info = classes_for(sc["N"], sc["height"], S_, cm)
            rnd = rounds_for(sc["N"], pi, sc["height"], args.rounds)
            cnt = np.bincount(rnd)
            print(f"  S={S_} classes={cm} {info}: rounds {len(cnt)}; rows per round: {cnt[:40].tolist()}")
        sys.exit(0 if good else 1)
    if args.preset is None and args.K is None and args.file is None and args.general is None:
        check_file_loading()
        base = dict(preset="tiny", K=None, levels=14, leaves=None, b1=28.0, file=None, cutoffs=None,
                    val_seed=None, general=None, val_lo=0.5, val_hi=1.5, diag_lo=1.0, diag_hi=2.0)
        cases = [  # (overrides, S, chunk, G, classes, rounds)
            (dict(seed=0), 1, 64, 1, "cyclic", "level"),
            (dict(seed=1), 2, 16, 1, "cyclic", "level"),
            (dict(seed=2), 3, 8, 3, "cyclic", "round"),
            (dict(seed=3), 4, 64, 3, "cyclic", "level"),
            (dict(seed=4), 7, 32, 3, "cyclic", "round"),
            (dict(seed=5), 8, 256, 3, "tail", "round"),
            (dict(seed=5, val_seed=11), 8, 256, 3, "cyclic", "level"),
            (dict(seed=6, val_seed=12), 8, 64, 5, "tail", "round"),
            (dict(seed=7, preset="small"), 16, 128, 5, "cyclic", "level"),
            (dict(seed=7, preset="small", val_seed=13), 16, 128, 3, "tail", "round"),
            (dict(seed=8, preset="small"), 13, 64, 1, "cyclic", "round"),
            (dict(seed=9, preset="small", val_seed=14), 13, 512, 15, "tail", "round"),
            (dict(seed=0, general="lap2d:40"), 8, 64, 3, "cyclic", "round"),
            (dict(seed=0, general="lap2d:40:1"), 8, 64, 3, "tail", "round"),
            (dict(seed=0, general="lap2d:60:2"), 16, 128, 5, "tail", "round"),
            (dict(seed=5, contract=True), 8, 256, 3, "cyclic", "round"),
            (dict(seed=7, preset="small", contract=True), 16, 128, 5, "tail", "round"),
        ]
        all_ok = True
        for ov, S, ch, G, cm, rm in cases:
            cfg = dict(base); cfg.update(ov)
            all_ok &= run_case(cfg, S, ch, G, cm, rm)
        for ov, S, ch, G, cm, rm, order, defer in [
            (dict(seed=5), 8, 64, 3, "cyclic", "round", "ready", False),
            (dict(seed=5, contract=True), 8, 64, 3, "cyclic", "round", "ready", True),
            (dict(seed=6, val_seed=12), 8, 64, 5, "tail", "round", "ready", False),
            (dict(seed=7, preset="small"), 16, 128, 5, "tail", "round", "ready", True),
            (dict(seed=0, general="lap2d:40:1"), 8, 64, 3, "tail", "round", "ready", True),
            (dict(seed=5, contract=True, _y_share=0.3, _b_sources=True), 8, 64, 3, "cyclic", "round", "ready", True),
            (dict(seed=7, preset="small"), 16, 128, 5, "near", "round", "ready", False),
            (dict(seed=0, general="lap2d:40:1"), 8, 64, 3, "near", "round", "index", False),
            (dict(seed=7, preset="small", _y_share=0.28, _b_sources=True), 16, 128, 5, "tail", "round", "index", False),
        ]:
            cfg = dict(base); cfg.update(ov)
            all_ok &= run_case(cfg, S, ch, G, cm, rm, order=order, defer=defer)
        # balanced homes: x via the x_pos/x_seg tables (kernel XTAB=1), y round-robin over the PE column.
        # Each case also checks the homes are balanced (MAX = ceil(max rows of a class / S)) and, for y, that the
        # outputs equal the legacy plan's bit for bit (the captured piece is the same value on every PE of the column).
        for ov, S, ch, G, cm, rm, xh, yh in [
            (dict(seed=5), 8, 256, 3, "cyclic", "round", "balanced", "balanced"),
            (dict(seed=6, val_seed=12), 8, 64, 5, "tail", "round", "balanced", "balanced"),
            (dict(seed=0, general="lap2d:40:1"), 8, 64, 3, "tail", "round", "balanced", "legacy"),
            (dict(seed=5, contract=True, _y_share=0.3, _b_sources=True), 8, 64, 3, "cyclic", "round", "balanced", "balanced"),
            (dict(seed=7, preset="small", _y_share=0.28, _b_sources=True), 16, 128, 5, "tail", "round", "balanced", "balanced"),
            (dict(seed=7, preset="small", _y_share=0.28, _b_sources=True), 16, 128, 5, "tail", "round", "legacy", "balanced"),
            (dict(seed=9, preset="small", val_seed=14), 13, 512, 15, "tail", "round", "balanced", "balanced"),
            (dict(seed=4), 7, 32, 3, "cyclic", "level", "balanced", "balanced"),
        ]:
            cfg = dict(base); cfg.update(ov)
            all_ok &= run_case(cfg, S, ch, G, cm, rm, x_homes=xh, y_homes=yh)
            all_ok &= homes_check(cfg, S, ch, G, cm, rm, xh, yh)
        # packed nonzero table in byte offsets (slot*4 | (pos*4) << 16, the only form); binary,
        # valued, general, balanced homes, a large piece
        for ov, S, ch, G, cm, rm, xh in [
            (dict(seed=5), 8, 256, 3, "cyclic", "round", "legacy"),
            (dict(seed=6, val_seed=12), 8, 64, 5, "tail", "round", "balanced"),
            (dict(seed=0, general="lap2d:40:1"), 8, 64, 3, "tail", "round", "legacy"),
            (dict(seed=7, preset="small", _y_share=0.28, _b_sources=True), 16, 2048, 5, "tail", "round", "balanced"),
        ]:
            cfg = dict(base); cfg.update(ov)
            all_ok &= run_case(cfg, S, ch, G, cm, rm, x_homes=xh, y_homes=xh, packnz=True)
        # fused UP -> scale -> DOWN: one system of 2K rows on the unchanged solver; D = 1 (binary) and
        # random D (valued tables)
        for preset, seed, S, ch, G, cm, scale in [
            ("tiny", 5, 8, 64, 3, "tail", None),
            ("tiny", 6, 8, 256, 3, "cyclic", 7),
            ("small", 7, 16, 128, 5, "tail", None),
            ("small", 8, 13, 64, 3, "tail", 3),
        ]:
            all_ok &= fused_case(preset, seed, S, ch, G, cm, scale)
        # ... with the weights of the real operator (mutation counts: mostly 1) and values kept only where they are
        # not 1 (kernel VALUED = 2); and a system where every value differs from 1 (the tail is the whole segment)
        all_ok &= fused_case("tiny", 5, 8, 64, 3, "tail", "counts", valp=True)
        all_ok &= fused_case("small", 7, 16, 128, 5, "tail", "counts", valp=True)
        all_ok &= fused_case("tiny", 6, 8, 256, 3, "cyclic", 7, valp=True)
        # the rounds fused_gate.py writes by default (UP's, then DOWN's)
        all_ok &= fused_case("tiny", 5, 8, 64, 3, "tail", "counts", valp=True, seq=True)
        all_ok &= fused_case("small", 7, 16, 128, 5, "tail", None, seq=True)
        all_ok &= fused_case("tiny", 6, 8, 256, 3, "cyclic", 7, seq=True)
        all_ok &= compile_defaults_check()
        print("\nALL PASS" if all_ok else "\nSOME FAILED")
        sys.exit(0 if all_ok else 1)
    if args.preset is None and args.K is None and args.file is None and args.general is None:
        args.preset = "small"
    cfg = matrix_cfg(args)
    S = args.S or 8
    ok = run_case(cfg, S, args.chunk or 256, args.G if args.G else default_G(S), args.classes, args.rounds,
                  args.plan_only, not args.no_emulate)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
