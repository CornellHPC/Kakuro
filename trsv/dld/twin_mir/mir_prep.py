#!/usr/bin/env python3
"""mir_prep.py — a mirror build (compile_dld.py --mirror: the stored-once operator) as the two solves the twin runs.

    python3 mir_prep.py <twin_tables.npz of the build (dump_tables.py)> --out <dir> [--log <prof_op_0.npz>]
                        [--rz-all 0|1]

The kernel's DOWN half is UP's state machine on the transposed dataflow (pe_program.csl: select_role_down, red_len /
rcv_len / pack_ready, down_pack / down_unpack / local_solve_t), with the same ev() ids in the same order. So:

    <dir>/up_tables.npz   the build's tables, mode 1 (the PE's end is its ev(14, 1))
    <dir>/dn_tables.npz   DOWN as a square solve in the TRANSPOSED frame (PE index py * S + px), mode 2. With
                          n_row_s / n_col_s the PE's row / column pieces of UP and c' = n - 1 - c (chunks backwards):
                              len_row'[p] = len_col[n_col_s-1-p]      (red_len: column reduce of column chunk)
                              len_col'[q] = len_row[n_row_s-1-q]      (rcv_len: row multicast of row chunk)
                              need'[p]    = 0 if need_d >= MAX_CH else max(0, n_row_s - need_d[n_col_s-1-p])
                                            (pack_ready: col_applied + nd >= n_row_s)
                              red'[p]     = nz_cnt[n_col_s-1-p]       (down_pack: gather over the nonzero run)
                              xc'[p]      = y_cnt[n_col_s-1-p]        (down_pack: the coupling loop over UP's y homes)
                              nz'[q]      = red_cnt[n_row_s-1-q]      (down_unpack: gather into the slots)
                              yc'[q]      = x_cnt[n_row_s-1-q]        (down_unpack: the outputs at the x homes)
                              loc'[c]     = loc_cnt[n_col_s-1-c]      (local_solve_t)
                          XC = 0 (no b~ block in down_pack), no round stamps.
With --log (the whole-grid event log of the build's dld_solve, run_pca.py --prof-steps op -> prof_op_0.npz):
    <dir>/up_log.npz      the UP half of every PE's log, as a square solve's (evlog.SimLog format): the entries
                          between the start markers ev(14, 0) / ev(14, 8) and ev(14, 1), then the ev(13) of the task
                          that found UP complete; end = the ev(14, 1) stamp. Times from stamp(0).
    <dir>/dn_log.npz      the DOWN half, transposed: the entries after ev(14, 1) (the first is that ev(13)) up to
                          ev(14, 2); times from the ev(14, 1) stamp; end = stamp(1) - ev(14, 1).
    <dir>/chip_halves.npz per PE (chip index px * S + py): t_dn (ev(14, 1)), end (stamp(1)), t_rs (ev(14, 2)),
                          t_e15, delta0 (a PE without the aligned wait stamps slot 0 at its launch: its init is
                          inside its total; the logs above take it out), launch_total.
--rz-all 1: the kernel of the builds c21_mirp / c21_mirt / c1_mirt (up_restore zeroes two buffers on every PE whose UP role
does not zero at its packs; twin_logic.h mode 3). With --log it is read from the log (ev(14, 2) -> ev(14, 15) on the
members) unless given.
A log merged from windows (prof_window; PROF entries each): the first entry of every window is flagged (skip): the
interval before it joins two launches. Its stamp(1) is launch 0's while its last entries are a later launch's
(chr1: -927 cycles at the median PE): a PE's end is then taken as its ev(14, 15) + --c15 (the one-window log of
chr21: 28 cycles; default 35 for the kernel with the window code, whose ev() is 7 cycles longer back to back), and
the halves are those of the spliced timeline, not of one launch.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evlog as E                                                   # noqa: E402
import twin_replay as TR                                            # noqa: E402


def arg(name, default=None, cast=str):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return v
    return default


def rev(A, cnt):
    """B[pe, p] = A[pe, cnt[pe] - 1 - p] for p < cnt[pe], else 0."""
    MC = A.shape[1]
    src = cnt.astype(np.int64)[:, None] - 1 - np.arange(MC)[None, :]
    return np.where(src >= 0, np.take_along_axis(A, np.clip(src, 0, MC - 1), axis=1), 0).astype(np.int32)


def tr(A, S):
    """PE index px * S + py -> py * S + px (rows of A)."""
    return np.ascontiguousarray(A.reshape((S, S) + A.shape[1:]).swapaxes(0, 1).reshape(A.shape))


def tables(tabs, par, out, rz_all=0):
    S, MC, NR = par["S"], par["MAX_CH"], par["NR"]
    assert int(par["cparams"].get("MIRROR", 0)) == 1, "not a mirror build"
    assert "need_d" in tabs, "tables without need_d (dump_tables.py of a tree with the mirror planner)"
    nr, nc = TR.pe_counts(tabs, S)
    up = dict(par)
    up["mode"] = 1
    np.savez(os.path.join(out, "up_tables.npz"), params=json.dumps(up), **{k: v for k, v in tabs.items()})
    nd = rev(tabs["need_d"], nc)
    valid_p = np.arange(MC)[None, :] < nc[:, None]
    need = np.where(valid_p & (nd < MC), np.maximum(0, nr.astype(np.int64)[:, None] - nd), 0).astype(np.int32)
    dn = dict(len_row=rev(tabs["len_col"], nc), len_col=rev(tabs["len_row"], nr), need=need,
              red_cnt=rev(tabs["nz_cnt"], nc), x_cnt=rev(tabs["y_cnt"], nc), nz_cnt=rev(tabs["red_cnt"], nr),
              y_cnt=rev(tabs["x_cnt"], nr), loc_cnt=rev(tabs["loc_cnt"], nc),
              q_row=np.zeros((S * S, NR), np.int32), q_col=np.zeros((S * S, NR), np.int32))
    dn = {k: tr(v, S) for k, v in dn.items()}
    dpar = dict(par)
    dpar["mode"] = 3 if rz_all else 2
    dpar["XC"] = 0
    np.savez(os.path.join(out, "dn_tables.npz"), params=json.dumps(dpar), **dn)
    print(f"tables: UP pieces row {int(nr.sum()):,} col {int(nc.sum()):,}; DOWN (transposed) row "
          f"{int((dn['len_row'] > 0).sum()):,} col {int((dn['len_col'] > 0).sum()):,}; need' > 0 on "
          f"{int((dn['need'] > 0).sum()):,} pieces; saved {out}/up_tables.npz, dn_tables.npz")
    return nr, nc


def take(A, src, ok, fill):
    """A[entry, pe] -> [pe, k] = A[src[pe, k], pe] where ok."""
    v = np.take_along_axis(A, np.clip(src, 0, A.shape[0] - 1).T, axis=0).T
    return np.where(ok, v, fill)


def split_log(path, out, par, c15=35):
    z = np.load(path)
    pb = np.asarray(z["pb"], dtype=np.uint32)
    ts = np.asarray(z["ts"], dtype=np.uint32)
    S, G, PROF = int(z["S"]), int(z["G"]), int(z["PROF"])
    n = S * S
    raw, tw = pb[0::2], pb[1::2]
    NE = raw.shape[0]
    valid = (raw | tw) != 0
    n_ev = valid.sum(axis=0)
    assert (np.where(valid.all(axis=0), NE, np.argmin(valid, axis=0)) == n_ev).all(), "an event log with a gap"
    t00 = (ts[0] & 0xFFFF) | ((ts[1] & 0xFFFF) << 16)
    t01 = (ts[2] & 0xFFFF) | ((ts[3] & 0xFFFF) << 16)
    ids = np.where(valid, raw >> 12, 255).astype(np.uint8)
    pcs = (raw & 0xFFF).astype(np.int16)
    t = (tw - t00[None, :]).astype(np.int32)
    end = ((t01 - t00) & 0xFFFFFFFF).astype(np.int64)
    end_stamp = end.copy()
    del raw, tw, pb
    mk = ids == 14

    def where(piece, need=True):
        m = mk & (pcs == piece)
        c = m.sum(axis=0)
        assert (c <= 1).all() and (not need or (c == 1).all()), f"ev(14, {piece}): {np.bincount(c).tolist()} per PE"
        return np.where(c == 1, np.argmax(m, axis=0), -1)
    i0, i8, idn, irs, ie = where(0), where(8, False), where(1), where(2), where(15)
    assert (i0 == 0).all() and (ie == n_ev - 1).all() and (irs == ie - 1).all()
    no8 = i8 < 0
    ifirst = np.where(no8, 1, 2)
    assert ((i8 == 1) | no8).all()
    pe = np.arange(n)
    assert (ids[idn + 1, pe] == 13).all(), "ev(14, 1) is not followed by its task's ev(13)"
    t_dn, t_rs, t_e15 = t[idn, pe].astype(np.int64), t[irs, pe].astype(np.int64), t[ie, pe].astype(np.int64)
    merged = bool(n_ev.max() > PROF)
    if merged:
        print(f"   merged from windows: stamp(1) - ev(14, 15) p1/50/99 {np.percentile(end - t_e15, [1, 50, 99]).tolist()}; "
              f"every PE's end taken as ev(14, 15) + {c15}")
        end = t_e15 + c15
    t8 = np.where(no8, 0, t[np.maximum(i8, 0), pe])
    print(f"log {path}: S {S} PROF {PROF} entries per PE {n_ev.min()}..{n_ev.max()}; stamp(0) -> ev(14, 8): "
          f"{np.unique(t8[~no8], return_counts=True)[0][:6].tolist()}; ev(14, 15) -> stamp(1): p1/50/99 "
          f"{np.percentile(end - t_e15, [1, 50, 99]).tolist()}; PEs without the aligned wait: "
          f"{[(int(p // S), int(p % S)) for p in np.flatnonzero(no8)]}")
    # a PE without the wait: slot 0 is its launch stamp, its init is inside its times. Its start as the others': the
    # first event at the median first-event time of the PEs that begin with the same event
    f_id, f_t = ids[ifirst, pe], t[ifirst, pe].astype(np.int64)
    delta0 = np.zeros(n, dtype=np.int64)
    for p in np.flatnonzero(no8):
        m = (~no8) & (f_id == f_id[p])
        delta0[p] = f_t[p] - int(np.median(f_t[m]))
        print(f"   PE ({p // S},{p % S}): first event {E.NAMES[f_id[p]]} at {f_t[p]} against {int(np.median(f_t[m]))} "
              f"-> delta0 {delta0[p]} (its total {end[p]:,} = {end[p] - delta0[p]:,} from the start the others have)")
    # T1 of the start model (launch stamp -> first poll of the wait), this kernel, logged: the PE without the wait
    # gives the members' (delta0); the launch -> ev(14, 0) part D0 by role from the PEs the wait rules
    # (t(14, 0) = D0 - W, W in [want, want + P)): leaders and the diagonal do not zero two buffers there
    import start_model as SM
    cp = par["cparams"]
    want = SM.want_of(S, int(cp["ALIGNX"]), int(cp["ALIGN"]))
    R = E.roles(S, G)
    t0m = t[0, pe].astype(np.float64)
    lead = R["has_s1"] | R["root"]
    ruled = want > 1500
    d0 = {nm: float(np.percentile((want + t0m)[ruled & m], 99.9))
          for nm, m in (("members", ~lead), ("leaders", lead & ~R["root"]), ("diagonal", R["root"]))}
    T1 = float(delta0[no8].max()) if no8.any() else float("nan")
    T1L = T1 - (d0["members"] - d0["leaders"])
    print(f"   launch -> ev(14, 0) (p99.9 of want + t(14, 0) where the wait rules): {d0}; T1 = {T1:.0f} (members, the PE "
          f"without the wait), {T1L:.0f} (leaders); 2 CHUNK words zeroed in {d0['members'] - d0['leaders']:.0f} cycles")
    # ---- UP
    n_up = idn - ifirst + 1                                  # ... + the ev(13) after the marker
    PU = int(n_up.max())
    k = np.arange(PU)[None, :]
    src = ifirst[:, None] + k
    src = np.where(k == (n_up - 1)[:, None], (idn + 1)[:, None], src)
    ok = k < n_up[:, None]
    seam = ok & (src % PROF == 0) & (src > 0)
    u_ids = take(ids, src, ok, 255).astype(np.int8)
    u_ids[~ok] = -1
    u_pcs = take(pcs, src, ok, -1).astype(np.int16)
    u_t = (take(t, src, ok, -1) - np.where(ok, delta0[:, None], 0)).astype(np.int32)
    assert (u_ids[ok] >= 0).all() and (u_ids[ok] <= 13).all(), "a marker inside the UP half"
    np.savez(os.path.join(out, "up_log.npz"), ids=u_ids, pcs=u_pcs, t=u_t, n_ev=n_up.astype(np.int64),
             end=(t_dn - delta0), S=S, G=G, skip=seam)
    # ---- DOWN (transposed)
    n_dn = irs - idn - 1
    PD = int(n_dn.max())
    k = np.arange(PD)[None, :]
    src = (idn + 1)[:, None] + k
    ok = k < n_dn[:, None]
    seam_d = ok & (src % PROF == 0)
    d_ids = take(ids, src, ok, 255).astype(np.int8)
    d_ids[~ok] = -1
    d_pcs = take(pcs, src, ok, -1).astype(np.int16)
    d_t = (take(t, src, ok, -1) - np.where(ok, t_dn[:, None], 0)).astype(np.int32)
    d_t[~ok] = -1
    assert (d_ids[ok] >= 0).all() and (d_ids[ok] <= 13).all(), "a marker inside the DOWN half"
    np.savez(os.path.join(out, "dn_log.npz"), ids=tr(d_ids, S), pcs=tr(d_pcs, S), t=tr(d_t, S),
             n_ev=tr(n_dn.astype(np.int64), S), end=tr(end - t_dn, S), S=S, G=G, skip=tr(seam_d, S))
    lt = int(z["launch_total"]) if "launch_total" in z.files else int(end.max())
    np.savez(os.path.join(out, "chip_halves.npz"), t_dn=t_dn, end=end, end_stamp=end_stamp, merged=merged, t_rs=t_rs, t_e15=t_e15, delta0=delta0,
             launch_total=lt, S=S, G=G, PROF=PROF, T1=T1, T1L=T1L,
             window_totals=np.asarray(z["window_totals"]) if "window_totals" in z.files else np.array([lt]))
    b = int(np.argmax(end))
    print(f"   chip: launch total {lt:,} (max over PEs of stamp(1) - stamp(0): {int(end.max()):,} at ({b // S},{b % S})); "
          f"UP end ev(14, 1): max {int(t_dn.max()):,} mean {t_dn.mean():,.0f} min {int(t_dn.min()):,}; DOWN (ev(14, 1) -> "
          f"stamp(1)): max {int((end - t_dn).max()):,} mean {(end - t_dn).mean():,.0f}; up_restore ev(14, 2) -> ev(14, 15): "
          f"p1/50/99 {np.percentile(t_e15 - t_rs, [1, 50, 99]).tolist()}")
    memb = ~R["pack_zero"] & ~tr(R["pack_zero"], S) & ~R["root"]
    rest_m = float(np.median((t_e15 - t_rs)[memb]))
    print(f"   UP log {PU} entries per PE at most, DOWN {PD}; window seams flagged: UP {int(seam.sum()):,}, DOWN "
          f"{int(seam_d.sum()):,}; saved {out}/up_log.npz, dn_log.npz, chip_halves.npz")
    return rest_m


def main():
    out = arg("--out")
    logp = arg("--log")
    rz = arg("--rz-all", None, int)
    c15 = arg("--c15", 35, int)
    os.makedirs(out, exist_ok=True)
    tabs, par = E.load_tables(sys.argv[1])
    if logp:
        m = split_log(logp, out, par, c15)
        if rz is None:
            rz = int(m > 400)
        print(f"   up_restore on the members (neither role zeroes): {m:.0f} cycles from ev(14, 2) to ev(14, 15) -> "
              f"rz_all {rz}")
    tables(tabs, par, out, rz or 0)


if __name__ == "__main__":
    main()
