#!/usr/bin/env python3
"""start_model.py — when every PE starts its solve: the launch wave + the launch handler's init + the aligned wait.

    python3 start_model.py fit <o_chip.npz from chip_offsets.py> [--alignx 41 --aligny 34] [--out start.npz]
    python3 start_model.py field <start.npz> [--t1 m,l | --t1 <twin_tables.npz>] --out o.npy   # the model's field
                                    # for a build (F(py) of the fit; T1 given, or from the build's parameters: t1_of)

The kernel (pe_program.csl dld_solve -> solve_begin -> align_arm -> progress):
    launch at l(px, py)  ->  stamp, init (init_once; two CHUNK buffers zeroed unless the PE zeroes at its packs;
    z zeroed)  ->  first poll of the wait T1(role) after the launch  ->  polls every P cycles until
    (now - launch) >= want = (ALIGNX (S - 1 - px) + ALIGN py) >> 4  ->  start stamp.
So    start - launch = W(want) = T1 + P ceil(max(0, want + dl - T1) / P)
and the PEs whose wait is shorter than their init (the corner of high px and low py) start at launch + T1: there
the start keeps the launch's own slope, and a combining leader (no init zeroing) starts earlier than its neighbours.
The launch: l(px, py) = lx(px) + F(py); F is read from the log (the arrival along the west edge, with the steps
between the host's channel bands), lx from the row links (2 cycles per PE column in the gauge of equal latencies).
"""
import sys

import numpy as np

import evlog as E


def arg(name, default=None, cast=str):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return v
    return default


# Die boundaries of the WSE-3 in the kernel's PE coordinates (S = 755, --fabric-offsets=4,1, hardware builds): DIE_X[i]
# lies between the PE columns DIE_X[i] and DIE_X[i] + 1 (a 64-column pitch), DIE_Y[i] between two PE rows (167 to
# 168). A word that crosses one takes DIE_E cycles more, in both directions (the chip's logs: a column's last word
# reaches (x, b + 1) 2 cycles after (x, b) everywhere, and at the four DIE_Y rows 36-37 cycles after on the side
# above the diagonal against +1 .. -4 "before" on the side below: with equal latencies 18.5 / 17.5 / 17.0 / 16.5 more
# and a launch that crosses 17.5 - 20.5 later; chr21 and chr1 agree to 0.5; the row links see lx(j + 1) - lx(j) =
# 20.5 at DIE_X against 2). The launch wave crosses them too: F(py) and lx(px) step there.
DIE_X = (55, 119, 183, 247, 311, 375, 439, 503, 567, 632, 696)
DIE_Y = (163, 330, 498, 664)
DIE_E = 17.5
# The launch wave along a PE row, in the gauge of equal latencies: AX_LAUNCH cycles per PE column + SX_DIE more at a
# die boundary. The first fit took 2.0 + 18.5 (the median over all row links, die steps on top); with it a leader
# link's tail (round 0: no column load, no races) was 2 cycles short for streams that run west and
# 3 - 6 long for streams that run east, on chr21, chr1 and chr7 alike, and the diagonals' first multicast was 50 - 58
# cycles early in the west half of the wafer and 0 - 26 late in the east half. With 2.10 + 15.3 the links agree in
# both directions (+- 0.8 on chr21, with and without a die crossing) and the diagonals are flat (-10 .. -32).
AX_LAUNCH = 2.10
SX_DIE = 15.3


def die_bounds(S):
    """(columns, rows) as int32 arrays; none for another grid (not measured)."""
    if S != 755:
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    return np.array(DIE_X, np.int32), np.array(DIE_Y, np.int32)


def die_index(b, v):
    """The number of boundaries below position v (b[i] < v)."""
    return np.searchsorted(np.asarray(b), np.asarray(v) - 1, side="right")


def want_of(S, alignx, aligny):
    px, py = np.arange(S * S) // S, np.arange(S * S) % S
    return ((alignx * (S - 1 - px) + aligny * py) >> 4).astype(np.float64)


def wait(want, T1, P, dl):
    return T1 + P * np.ceil(np.maximum(0.0, want + dl - T1) / P)


def colrow(v, S, sel, it=3):
    """v[px, py] ~ c[px] + F[py] on sel, by medians: returns c, F, residual."""
    m = np.where(sel, v, np.nan).reshape(S, S)
    c = np.zeros(S)
    F = np.zeros(S)
    with np.errstate(all="ignore"):
        for _ in range(it):
            c = np.nanmedian(m - F[None, :], axis=1)
            F = np.nanmedian(m - c[:, None], axis=0)
    return c, F, (m - c[:, None] - F[None, :]).reshape(-1)


def fit(path, alignx, aligny, out):
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    z = np.load(path)
    S, G = int(z["S"]), int(z["G"])
    n = S * S
    R = E.roles(S, G)
    px, py, d = R["px"], R["py"], R["d"]
    a = z["a"]
    bx_, by_ = die_bounds(S)
    nby = np.abs(die_index(by_, py) - die_index(by_, px))      # die boundaries between the diagonal's row and the PE
    oc = 2.0 * d + DIE_E * nby - a                     # o(x, y) - g(x), hop 2 + the die boundaries
    want = want_of(S, alignx, aligny)
    lead = R["has_s1"] & ~R["root"]                    # combining leaders: zero at their packs
    memb = ~R["root"] & ~lead                          # zero two CHUNK buffers at the launch
    fin = np.isfinite(oc)

    def score(T1, P, dl, sel):
        r = oc - wait(want, T1, P, dl)
        c, F, res = colrow(r, S, sel & fin, it=2)
        ok = sel & fin & np.isfinite(res)
        return float(np.mean(np.abs(res[ok]) <= 1.0)), c, F, res

    # ---- T1 of the combining leaders (no init zeroing) against the members: where the init outlasts both waits a
    # leader starts dT before its two column neighbours; where only the members' init does, the leader's start is
    # its wait: T1 + (leader - neighbours) lies in [want, want + P)
    P = 30.0
    o2 = oc.reshape(S, S)
    nb = np.full((S, S), np.nan)
    nb[:, 1:-1] = 0.5 * (o2[:, :-2] + o2[:, 2:])
    ld = (o2 - nb).reshape(-1)
    nbm = np.zeros((S, S), dtype=bool)
    mm = memb.reshape(S, S)
    nbm[:, 1:-1] = mm[:, :-2] & mm[:, 2:]
    okl = lead & nbm.reshape(-1) & np.isfinite(ld)
    lo = okl & (want < 400)
    dT = float(-np.median(ld[lo]))
    ramp = okl & (ld > -dT + 45) & (ld < -45)
    T1 = float(np.percentile((want - ld)[ramp], 98))
    T1L = T1 - dT
    print(f"  combining leaders start {dT:.1f} before their column neighbours where the init outlasts both waits "
          f"({int(lo.sum())} leaders, p10/90 {np.percentile(ld[lo], [10, 90]).tolist()}); T1 = {T1:.1f} (members), {T1L:.1f} "
          f"(leaders) from {int(ramp.sum())} leaders between the two; want - (leader - neighbours) p2/50/98 "
          f"{np.percentile((want - ld)[ramp], [2, 50, 98]).round(1).tolist()}")
    dl = 0.0
    sel = (memb | lead) & fin
    t1 = np.where(lead, T1L, T1)
    # the hop gauge: the columns were integrated with 2 cycles per hop; a hop of 2 + eta leaves eta |px - py|
    best = (0,)
    for eta in np.arange(-0.04, 0.161, 0.02):
        c, F, res = colrow(oc + eta * d - wait(want, t1, P, dl), S, sel, it=2)
        sc = float(np.mean(np.abs(res[sel]) <= 1.5))
        if sc > best[0]:
            best = (sc, eta)
    sc, eta = best
    oc = oc + eta * d
    # F from the PEs whose init outlasts their wait (no poll grid there); the rows without such PEs from the others
    initr = sel & (want < t1 - 20)
    c, F, res = colrow(oc - wait(want, t1, P, dl), S, sel, it=3)
    r0 = (oc - wait(want, t1, P, dl) - c[px]).reshape(S, S)
    Fi = np.nanmedian(np.where(initr.reshape(S, S), r0, np.nan), axis=0)
    ni = initr.reshape(S, S).sum(axis=0)
    F = np.where(ni >= 40, Fi, F)
    res = oc - wait(want, t1, P, dl) - c[px] - F[py]
    print(f"  P {P}, hop 2{eta:+.2f}: {np.mean(np.abs(res[sel]) <= 1.5) * 100:.2f} % of the PEs within 1 cycle of launch + wait; "
          f"within 3: {np.mean(np.abs(res[sel]) <= 3) * 100:.2f} %, within 8: {np.mean(np.abs(res[sel]) <= 8) * 100:.2f} %, within 16: "
          f"{np.mean(np.abs(res[sel]) <= 16) * 100:.2f} %; sd {np.nanstd(res[sel]):.1f}; p1/99 {np.nanpercentile(res[sel], [1, 99]).round(0).tolist()}")
    for nm, m in (("init outlasts the wait", sel & (want < T1 - 40) & memb), ("the wait rules", sel & (want > T1 + 40) & memb),
                  ("leaders", sel & lead)):
        print(f"    {nm} ({int(m.sum()):,} PEs): within 1: {np.mean(np.abs(res[m]) <= 1.5) * 100:.1f} %, within 8: "
              f"{np.mean(np.abs(res[m]) <= 8) * 100:.1f} %, sd {np.nanstd(res[m]):.1f}, mean {np.nanmean(res[m]):+.2f}")
    dF = np.diff(F)
    print(f"    F(py) (the launch along the west edge): rows from the init region {int((ni >= 40).sum())}; steps p1/50/99 "
          f"{np.nanpercentile(dF, [1, 50, 99]).round(2).tolist()}, mean {np.nanmean(dF):+.4f}; steps off the median by more than 4: "
          + ", ".join(f"row {i}: {dF[i]:+.0f}" for i in np.flatnonzero(np.abs(dF - np.nanmedian(dF)) > 4)[:30]))
    # ---- the launch along a row: the row links (members), with the wait removed
    p, u, Rv = z["row_p"], z["row_u"], z["row_R"]
    both = memb[p] & memb[u] & np.isfinite(Rv)
    Wp, Wu = wait(want[p], T1, P, dl), wait(want[u], T1, P, dl)
    q = Rv - (Wu - Wp) - (F[py[u]] - F[py[p]])            # = c_h + lx(px_u) - lx(px_p)   (same row: F cancels)
    west = px[p] < py[p]
    for nm, m in (("flow east (west of the diagonal)", both & west), ("flow west", both & ~west)):
        v, cnt = np.unique(np.rint(q[m]), return_counts=True)
        top = np.argsort(-cnt)[:7]
        print(f"    row links, {nm}: " + "  ".join(f"{v[i]:+.0f}: {cnt[i] / m.sum() * 100:.1f}%" for i in sorted(top)))
    qe = np.nanmedian(q[both & west])
    qw = np.nanmedian(q[both & ~west])
    c_h, ax = 0.5 * (qe + qw), 0.5 * (qw - qe)
    print(f"    -> c_row {c_h:.2f}, launch along a PE row {ax:+.2f} cycles per column (gauge: equal latencies both ways)")
    # per column pair: is lx linear?
    j = np.where(west, px[u], px[p])
    A = np.full(S, np.nan)
    B = np.full(S, np.nan)
    for arr, m in ((A, both & west), (B, both & ~west)):
        o_ = np.lexsort((q[m], j[m]))
        jj, qq = j[m][o_], q[m][o_]
        cnt = np.bincount(jj, minlength=S)
        st = np.r_[0, np.cumsum(cnt)[:-1]]
        has = cnt >= 20
        arr[has] = qq[(st + cnt // 2)[has]]
    dl_x = 0.5 * (B - A)
    okx = np.isfinite(dl_x)
    print(f"    per column pair (median of its rows): lx(j + 1) - lx(j) p1/10/50/90/99 "
          f"{np.nanpercentile(dl_x, [1, 10, 50, 90, 99]).tolist()}, mean {np.nanmean(dl_x):+.4f}; c_row sd {np.nanstd(0.5 * (A + B)):.2f}; "
          f"pairs {int(okx.sum())}")
    F = np.where(np.isfinite(F), F, np.interp(np.arange(S), np.flatnonzero(np.isfinite(F)), F[np.isfinite(F)]))
    # the launch along a row: ax per column + sx at a die boundary
    isb = np.zeros(S, dtype=bool)
    isb[bx_] = True
    # (ax: the median over all links; the mean of the per-pair values is not used: where a column's rows mix the
    # init region and the poll grid of the wait the pair's median is a grid artifact: chr21 2.41, chr1 1.98)
    ax0 = float(ax)
    sx = float(np.nanmedian(dl_x[okx & isb]) - ax0) if (okx & isb).any() else 0.0
    cr = 0.5 * (A + B)
    print(f"    lx(j + 1) - lx(j): {ax0:.3f} off the die boundaries (per pair: mean {float(np.nanmean(dl_x[okx & ~isb])):.3f} of {int((okx & ~isb).sum())} pairs), at them "
          f"{dl_x[bx_].tolist()} -> step {sx:+.2f}; c_row at them {cr[bx_].tolist()} against {np.nanmedian(cr[okx & ~isb]):.1f}; "
          f"F steps at the row boundaries {np.diff(F)[by_].round(1).tolist()} against {np.nanmedian(np.diff(F)):.2f}")
    if out:
        np.savez_compressed(out, S=S, G=G, alignx=alignx, aligny=aligny, T1=T1, T1L=T1L, P=P, dl=dl, F=F, ax=ax, c_row=c_h,
                            dl_x=dl_x, eta=eta, ax0=ax0, sx=sx, die=DIE_E)
        print(f"saved {out}")
    return dict(T1=T1, T1L=T1L, P=P, F=F, ax=ax)


def field(S, G, alignx, aligny, T1, T1L, P, F, ax=2.0, dl=0.0, T1R=None, sx=0.0):
    """The model's start of every PE (index px * S + py), mean 0. The launch along a row: ax per PE column + sx at
    every die boundary."""
    R = E.roles(S, G)
    px, py = R["px"], R["py"]
    want = want_of(S, alignx, aligny)
    lead = R["has_s1"] & ~R["root"]
    t1 = np.where(lead, T1L, T1).astype(np.float64)
    if T1R is not None:
        t1 = np.where(R["root"], T1R, t1)
    else:
        t1 = np.where(R["root"], T1L, t1)
    o = ax * px + sx * die_index(die_bounds(S)[0], px) + F[py] + wait(want, t1, P, dl)
    return o - o.mean()


def t1_of(cp):
    """T1 of a build from its compile-time parameters (cycles from the launch stamp to the first poll of the wait).
    The launch handler runs init_once (a loop over the NR rounds), zeroes z (MAX_SLOTS words) and, on a PE that does
    not zero at its packs (the members), two CHUNK buffers. Two builds measured (start_model.py fit): chr21 NR 10,
    MAX_SLOTS 314: 638.5 (leaders) / 1,198 (members); chr1 NR 12, MAX_SLOTS 927: 845.5 / 1,403. The members' excess
    (559.5 / 557.5 for 2,048 words) gives the zeroing rate 0.273 cycles per word; with it the two leaders' values
    give 20.0 cycles per round and 352.6 fixed. Returns (members, leaders)."""
    zr = 0.273
    t1l = 352.6 + 20.0 * float(cp["NR"]) + zr * float(cp["MAX_SLOTS"])
    return t1l + zr * 2.0 * float(cp["CHUNK"]), t1l


def main():
    cmd = sys.argv[1]
    alignx = arg("--alignx", 41, int)
    aligny = arg("--aligny", 34, int)
    out = arg("--out")
    t1 = arg("--t1")
    ax = arg("--ax", None, float)
    sx = arg("--sx", None, float)
    if cmd == "fit":
        fit(sys.argv[2], alignx, aligny, out)
    else:
        z = np.load(sys.argv[2])
        if t1 and t1.endswith(".npz"):                  # a build's twin_tables.npz: T1 from its parameters
            _tabs, _par = E.load_tables(t1)
            T1, T1L = t1_of(_par["cparams"])
        else:
            T1, T1L = (float(v) for v in t1.split(",")) if t1 else (float(z["T1"]), float(z["T1L"]))
        if "sx" in z.files:                             # a fit with the die boundaries
            ax = AX_LAUNCH if ax is None else ax        # (the fit's own values: z["ax0"], z["sx"])
            sx = SX_DIE if sx is None else sx
        else:                                           # an older fit: the mean slope
            ax = 2.2 if ax is None else ax
            sx = 0.0 if sx is None else sx
        o = field(int(z["S"]), int(z["G"]), alignx, aligny, T1, T1L, float(z["P"]), z["F"], ax, float(z["dl"]), sx=sx)
        np.save(out, o)
        print(f"start_model field: T1 {T1} / {T1L}, P {float(z['P'])}, ax {ax:.3f} + {sx:.2f} per die boundary: sd {o.std():.1f}, range "
              f"{o.min():.0f} .. {o.max():.0f}; saved {out}")


if __name__ == "__main__":
    main()
