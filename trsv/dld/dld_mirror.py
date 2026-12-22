#!/usr/bin/env python3
"""dld_mirror.py — the fused operator G D G^T with the graph stored ONCE (host side: plan check + emulator).

The fused build of today (--fused) solves one 2K-row system: UP's nonzeros and DOWN's (the transpose) are two
table sets on different PEs. Here DOWN runs on UP's own tables, as the exact transpose of UP's dataflow:

    UP   (as dld_solve)     column chunk c of class v multicast down PE column v; PE (v, py) applies its run
                            nz_seg[c]: z[slot] += (val *) buf[pos]; row chunk c of class py packed (z -> buf at
                            red_pos) and reduced along PE row py into PE(py, py); local solve; the mutation rows of
                            the chunk are stored where UP leaves them (y_seg / y_pos, times D: the coupling)
    DOWN (this file)        every chunk backwards (rounds and pieces in reverse). For chunk c of class v:
                              PE (v, py)   pk = 0; pk[y_pos] += D y (the coupling stored by UP), then the SAME run
                                           nz_seg[c] read the other way: pk[pos] += (val *) w[slot]
                              reduce       along PE COLUMN v (the two-phase chain, perpendicular) into PE(v, v)
                              PE (v, v)    transposed local solve (the pairs in reverse, source and destination
                                           swapped), then multicast along PE ROW v
                              PE (px, v)   unpack w[slot] = buf[red_pos] for the slots of row chunk c (the same
                                           slots UP packed), and the outputs at the x homes: out[k] = buf[x_pos[k]]

No second nonzero or slot table, and every value stays on the PE that holds it: a sample's output lands on the PE
of its input (x homes), the coupling D y on the PE where UP left y. The one new table is need_d (plan_dld
mirror=True): column chunk c is gathered once row chunk need_d[c] (the smallest row chunk of its slots) has arrived.

usage: python3 dld_mirror.py            # self-test: emulator vs float64 G D G^T on small GRGs, several layouts
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)

from dld_plan import chain_order, emulate, nz_tables, nz_val_full, red_pos_table, loc_pair_table   # noqa: E402

f32 = np.float32


def coupling_home_values(pl, D):
    """D at the UP output homes, as a (MAX_Y, n_pes) float32 array (the kernel's per-home value table)."""
    dv = np.ones((pl.MAX_Y, pl.n_pes), dtype=f32)
    dv[pl.y_local_idx, pl.y_pe] = np.asarray(D, dtype=np.float64)[pl.y_sel].astype(f32)
    return dv


def emulate_mirror(pl, bufs, dv=None, check_need=True):
    """UP (emulate) then the mirrored DOWN, in the device's float32 order. dv: D at the UP output homes
    (coupling_home_values; None = 1). Returns (out, y_up): out = (MAX_X, n_pes) DOWN values at the x homes (the
    samples' own homes), y_up = UP's flat y_local (the mutation values, before D)."""
    n, S, MC = pl.n_pes, pl.S, pl.MAX_CH
    assert pl.xtab, "mirror: table x homes (balanced / paired), the outputs land on them"
    y_up = emulate(pl, bufs)
    yl = y_up.reshape(pl.MAX_Y, n).astype(f32)
    cpl = yl if dv is None else (dv * yl).astype(f32)              # stored by UP's apply: D y
    nz_slot, nz_pos = nz_tables(pl, bufs)
    nz_val = nz_val_full(pl, bufs) if pl.valued else None
    nz_seg = bufs["nz_seg"][0].reshape(MC + 1, n)
    red_pos = red_pos_table(pl, bufs)
    red_seg = bufs["red_seg"][0].reshape(MC + 1, n)
    need_d = bufs["need_d"][0].reshape(MC, n)
    pair = loc_pair_table(pl, bufs)
    lval = bufs["loc_val"][0].reshape(pl.MAX_LOC, n) if pl.valued else None
    lseg = bufs["loc_seg"][0].reshape(MC + 1, n)
    x_pos = bufs["x_pos"][0].reshape(pl.MAX_X, n)
    x_seg = bufs["x_seg"][0].reshape(MC + 1, n)
    y_pos = bufs["y_pos"][0].reshape(pl.MAX_Y, n)
    y_seg = bufs["y_seg"][0].reshape(MC + 1, n)
    w = np.zeros((pl.MAX_SLOTS, n), dtype=f32)                     # the kernel reuses z: UP is done with a slot
    out = np.zeros((pl.MAX_X, n), dtype=f32)
    arrived = np.full(n, MC, dtype=np.int64)                       # smallest row chunk unpacked so far
    orders = [chain_order(S, pl.G, v) for v in range(S)]

    def partial(pe, c, ln):
        pk = np.zeros(ln, dtype=f32)
        a, b = y_seg[c, pe], y_seg[c + 1, pe]
        for k in range(a, b):                                      # the coupling first (a short scalar loop)
            p = y_pos[k, pe]
            pk[p] = f32(pk[p] + cpl[k, pe])
        a, b = nz_seg[c, pe], nz_seg[c + 1, pe]
        if b > a:                                                  # the gather: @map over the run, in table order
            t = w[nz_slot[a:b, pe], pe]
            if pl.valued:
                t = (nz_val[a:b, pe] * t).astype(f32)
            np.add.at(pk, nz_pos[a:b, pe], t)
        return pk

    for r in range(pl.NR - 1, -1, -1):
        for t in range(int(pl.Q[r].max()) - 1, -1, -1):
            for v in range(S):
                if t >= pl.Q[r, v]:
                    continue
                c = int(pl.Coff[r, v] + t)
                ln = int(pl.len_tab[v, c])
                if check_need:
                    for py in range(S):
                        pe = v * S + py
                        nd = int(need_d[c, pe])
                        assert nd >= MC or arrived[pe] <= nd, f"need_d violated at PE ({v},{py}) chunk {c}"
                halves = []
                for segs in orders[v]:                             # the same two-phase order, along PE column v
                    lead = None
                    for seg in segs:
                        acc = None
                        for py in seg[:-1]:
                            mine = partial(v * S + py, c, ln)
                            acc = mine if acc is None else (mine + acc).astype(f32)
                        mine = partial(v * S + seg[-1], c, ln)
                        if acc is not None:
                            mine = (mine + acc).astype(f32)
                        lead = mine if lead is None else (mine + lead).astype(f32)
                    halves.append(lead)
                pe = v * S + v
                buf = partial(pe, c, ln)
                for h in halves:                                   # the half above (py < v) first
                    if h is not None:
                        buf = (buf + h).astype(f32)
                a, b = lseg[c, pe], lseg[c + 1, pe]
                for k in range(b - 1, a - 1, -1):                  # transposed local solve: pairs in reverse
                    d, s = int(pair[k, pe] & 0xFFFF), int(pair[k, pe] >> 16)
                    term = f32(lval[k, pe] * buf[d]) if pl.valued else buf[d]
                    buf[s] = f32(buf[s] + term)
                for px in range(S):                                # multicast along PE row v: unpack + outputs
                    pe = px * S + v
                    a, b = red_seg[c, pe], red_seg[c + 1, pe]
                    if b > a:
                        w[a:b, pe] = buf[red_pos[a:b, pe]]
                    a, b = x_seg[c, pe], x_seg[c + 1, pe]
                    if b > a:
                        out[a:b, pe] = buf[x_pos[a:b, pe]]
                    arrived[pe] = c
    return out, y_up


def gather_out(pl, out, rows):
    """The DOWN values of `rows` (rows with an x home, e.g. the samples) from the (MAX_X, n_pes) output."""
    rows = np.asarray(rows, dtype=np.int64)
    return out[pl.x_idx[rows], pl.x_pe[rows]]


def fused_reference(sU, sD, b, mut, D):
    """float64 G D G^T b on the node numbering: UP y = (I - N)^-1 b, c = D y on the mutation rows, DOWN (the
    reversed transpose system sD) z, returned on the node numbering (node i = DOWN row K - 1 - i)."""
    from dld_matrix import reference_solve_N
    K = sU["K"]
    y = reference_solve_N(sU["N"], sU["height"], b)
    v = np.zeros(K)
    v[K - 1 - mut] = D[mut] * y[mut]
    z = reference_solve_N(sD["N"], sD["height"], v)
    return z[::-1], y


def _case(preset, seed, S, chunk, G, cls_mode, scale, valued_graph=False, share=0.6):
    """One self-test: plan UP alone (mirror=True), emulate UP + mirrored DOWN, compare with float64."""
    import tempfile
    from dld_matrix import build_system, fused_scale_values, scale_solve_N
    from dld_plan import classes_for, rounds_for, plan_dld, build_buffers, describe, bytes_per_pe
    base = dict(preset=preset, K=None, levels=14, leaves=None, b1=28.0, file=None, cutoffs=None, seed=seed,
                val_seed=(seed + 7 if valued_graph else None), general=None, contract=False, val_lo=0.5, val_hi=1.5,
                diag_lo=1.0, diag_hi=1.0)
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
        sU, sD = build_system(cfg), build_system(dict(cfg, down=True))
        D = fused_scale_values(K, scale)
    N, height = sU["N"], sU["height"]
    src = np.diff(N.indptr) == 0                                    # the samples: rows without inputs
    ymask = np.zeros(K, dtype=bool)
    ymask[mut] = True
    pi, _ = classes_for(N, height, S, cls_mode)
    rnd = rounds_for(N, pi, height, "round")
    valued = bool(sU["valued"])
    pl = plan_dld(N, pi, rnd, S, chunk, G, valued=valued, y_rows=ymask, b_rows=src, x_homes="balanced",
                  y_homes="balanced", packnz=True, y_order="natural", valp=valued, mirror=True)
    b = rng.random(K) * src
    ref, _y = fused_reference(sU, sD, b, mut, D)
    bufs = build_buffers(pl, b.astype(f32))
    dv = coupling_home_values(pl, D) if (D[mut] != 1.0).any() else None
    out, _ = emulate_mirror(pl, bufs, dv)
    samples = np.flatnonzero(src)
    got = gather_out(pl, out, samples).astype(np.float64)
    # componentwise scale of the float32 result: |N| solves of |b|, |D| |y|
    from dld_matrix import reference_solve_N
    sb = scale_solve_N(N, height, np.abs(b))
    vv = np.zeros(K)
    vv[K - 1 - mut] = np.abs(D[mut]) * sb[mut]
    scl = scale_solve_N(sD["N"], sD["height"], vv)[::-1]
    err = float((np.abs(got - ref[samples]) / np.maximum(1.0, scl[samples])).max())
    ok = err < 1e-5
    print(f"  {preset} seed {seed} S={S} CHUNK={chunk} G={G} {cls_mode} D={'1' if dv is None else 'counts'} "
          f"valued graph={valued}: K={K:,} samples {len(samples):,} mutations {len(mut):,} | MAX_NNZ {pl.MAX_NNZ} "
          f"MAX_SLOTS {pl.MAX_SLOTS} MAX_CH {pl.MAX_CH} MAX_X {pl.MAX_X} MAX_Y {pl.MAX_Y} | {bytes_per_pe(pl):,} B/PE | "
          f"max err {err:.2e} -> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ok = True
    for args in [("tiny", 1, 8, 64, 3, "cyclic", None),
                 ("tiny", 2, 8, 32, 3, "tail", "counts"),
                 ("tiny", 3, 5, 16, 1, "cyclic", "counts"),
                 ("tiny", 4, 12, 64, 5, "tail", "counts"),
                 ("small", 5, 16, 128, 5, "tail", "counts")]:
        ok &= _case(*args)
    ok &= _case("tiny", 6, 8, 64, 3, "tail", "counts", valued_graph=True)
    print("dld_mirror self-test:", "ALL PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
