#!/usr/bin/env python3
"""
test_lane_host.py — host-only checks of the lane model (lane_fit.py; docs/design/schedule.md §6,
docs/design/placement_proofs.md Propositions 14, 15 and Theorem 16). No SDK.

  1. With one rate (cycle time = latency, no apply term) and without the finish term lane_fit.sim is
     sched_study.simulate: same total on the presets, for tail / center schedules, two grid sizes (the lane model
     extends the model in use, it does not replace its dependency terms). The finish term adds at most one column
     of router hops and one apply.
  2. The lane model is monotone in every constant (raising a rate, a fixed cost or the apply factor never makes a
     solve faster). Proposition 14 uses this for the latencies; here it is checked for the lane constants.
  3. Proposition 15: on a busy lane the error of one rate per row is the sum over rounds of
     (c - c_T) B_r + (o - o_T) n_r - alpha A_r; a lane can have a total error of zero while a fat round is thousands
     of cycles too slow in the model and the round after it as many too fast.
  4. Theorem 16 on the presets: the compute of the busiest PE (its streams for every row of its lane + its applies)
     is reported against the lane model's total with the frozen constants.
  3b. Proposition 17 (3): the one-rate model's (and the lane model's) time is non-decreasing in the input
     latencies and in the distance factor.
  5. lane_fit.predict runs end to end on a schedule file in dld_place.py's format, and dld_autofill.py's
     --lane-model hook returns the same number; its window choice (lane_pick) takes the kept window with the lowest
     lane model time among those that fit at the full piece size and leaves the rest alone.

  python3 test_lane_host.py
"""
import argparse
import os
import sys
import tempfile

import numpy as np
import scipy.sparse as sp

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
import sched_study as ss                                            # noqa: E402
import lane_fit as lf                                               # noqa: E402
from dld_matrix import build_system, add_matrix_args, matrix_cfg     # noqa: E402


def preset_files(preset, tmp):
    mp = argparse.ArgumentParser()
    add_matrix_args(mp)
    sysd = build_system(matrix_cfg(mp.parse_args(["--preset", preset])))
    N = sp.csr_matrix(sysd["N"])
    height = np.asarray(sysd["height"]).astype(np.int64)
    assert (np.diff(height) >= 0).all(), "preset rows are expected in level order"
    cut = np.r_[0, np.cumsum(np.bincount(height))]
    A, c = os.path.join(tmp, preset + "_A.npz"), os.path.join(tmp, preset + "_cutoffs.npy")
    sp.save_npz(A, N)
    np.save(c, cut)
    return A, c


def check_one_rate(tmp):
    worst = 0.0
    lf.FINISH = False        # sched_study's total stops at the last multicast; the lane model's adds its way down the column
    for preset in ("tiny", "small"):
        A, c = preset_files(preset, tmp)
        for S in (8, 16):
            for spec in ("tail", "center:64:4:2"):
                r = dict(name="t", A=A, cutoffs=c, spec=spec, layout=f"square:{S}", hw=1, chunk=64, G=3)
                R = lf._prep(r)
                N, height = ss.load(A, c)
                dst, src = ss.edges(N)
                lay = ss.make_layout(f"square:{S}")
                pi, g, _r, _i, fch = ss.schedule(N, N.T.tocsr(), height, lay, spec)
                P = ss.build_pieces(N, dst, src, pi, g, lay, 64, fch)
                for L0, o, cs in ((1.1, 883.4, 1.29), (448.7, 802.3, 1.2024)):
                    T1 = ss.simulate(P, lay, L0, o, ss.C1["r3_140"], cs=cs, skew=ss.CS3_STAGGER)
                    cl = ss.C1["r3_140"] * lay.load * cs
                    T2, _M = lf.sim(R, (L0, cl, o, cl, o, 0.0, 0.0))
                    worst = max(worst, abs(T1 - T2) / T1)
                    assert abs(T1 - T2) <= 1e-9 * T1 + 1e-6, f"{preset} S={S} {spec}: simulate {T1} lane_fit {T2}"
                    lf.FINISH = True
                    T3, _M = lf.sim(R, (L0, cl, o, cl, o, 0.0, 0.0))
                    lf.FINISH = False
                    assert T2 <= T3 <= T2 + lay.h_mc * (S - 1) + lf.APP_FIX + 1e-6, "the finish adds at most one column"
    lf.FINISH = True
    return worst


def check_monotone(tmp, rng, trials=40):
    A, c = preset_files("small", tmp)
    R = lf._prep(dict(name="t", A=A, cutoffs=c, spec="tail", layout="square:16", hw=1, chunk=64, G=4))
    base = np.array(lf.CS3_SQUARE)
    for _ in range(trials):
        x = base * rng.uniform(0.5, 1.5, len(base))
        x[5] = 0.0
        T, _M = lf.sim(R, tuple(x))
        for i in (0, 1, 2, 3, 4, 6):
            y = x.copy()
            y[i] = y[i] * 1.2 + 1.0
            T2, _M = lf.sim(R, tuple(y))
            assert T2 >= T - 1e-6, f"raising constant {i} made the solve faster: {T} -> {T2}"
    return trials * 6


def check_prop17(tmp, rng, trials=30):
    """Proposition 17 (3): with the rows per class and round fixed, the one-rate model's time never falls when an
    input's latency grows (so it never prefers the wider of two windows that differ only in distance); the same
    for the lane model, and for the distance factor (constant 11) on both."""
    A, c = preset_files("small", tmp)
    R = lf._prep(dict(name="t", A=A, cutoffs=c, spec="tail", layout="square:16", hw=1, chunk=64, G=4))
    one = (1.1, 4.076, 883.4, 4.076, 883.4, 0.0, 0.0)
    n = 0
    for x in (one, tuple(lf.CS3_SQUARE)):
        T0, _M = lf.sim(R, x)
        for _ in range(trials):
            R2 = dict(R)
            R2["dlat"] = R["dlat"] + rng.uniform(0.0, 400.0, len(R["dlat"])) * (rng.random(len(R["dlat"])) < 0.3)
            T2, _M = lf.sim(R2, x)
            assert T2 >= T0 - 1e-6, f"a longer input latency made the solve faster: {T0} -> {T2}"
            n += 1
        prev = T0
        for cd in (1.5, 2.0, 4.0):
            Td, _M = lf.sim(R, tuple(x) + (0.0,) * (11 - len(x)) + (cd,))
            assert Td >= prev - 1e-6, f"a larger distance factor made the solve faster: {prev} -> {Td}"
            prev = Td
            n += 1
    return n


def check_prop15(rng, trials=200):
    """A busy lane: every piece follows the one before. The lane model's cycle rule against one rate per row."""
    worst = 0.0
    for _ in range(trials):
        cT, oT, al = rng.uniform(2.5, 3.5), rng.uniform(300, 700), rng.uniform(1.0, 1.4)
        c, o = rng.uniform(3.5, 4.5), rng.uniform(700, 900)
        nr = int(rng.integers(2, 12))
        E = t1 = t2 = 0.0
        for _r in range(nr):
            n = int(rng.integers(1, 9))
            rows = rng.integers(1, 1025, n).astype(float)
            A = float(rng.uniform(0, 8000))                        # apply cycles of the busiest PE in this round
            t2 += cT * rows.sum() + oT * n + al * A                # shared over the round's pieces by rows: the sum
            t1 += c * rows.sum() + o * n
            E += (c - cT) * rows.sum() + (o - oT) * n - al * A
        assert abs((t1 - t2) - E) <= 1e-6 * max(1.0, abs(E)), (t1 - t2, E)
        worst = max(worst, abs((t1 - t2) - E))
    # (ii): a lane whose total is exact under one rate, with a fat round and a round after it (CS-3 constants)
    cT, oT, al, c, o = 3.08, 607.0, 1.20, 4.08, 883.0
    fat = (5000.0, 5)                                              # rows, pieces
    late = (600.0, 1)
    A_fat = 3000.0
    A_late = ((c - cT) * (fat[0] + late[0]) + (o - oT) * (fat[1] + late[1])) / al - A_fat      # makes E = 0
    e_fat = (c - cT) * fat[0] + (o - oT) * fat[1] - al * A_fat
    e_late = (c - cT) * late[0] + (o - oT) * late[1] - al * A_late
    assert abs(e_fat + e_late) < 1e-6 and e_fat > 1000 and e_late < -1000
    return worst, e_fat, e_late


def check_theorem16(tmp):
    out = []
    for preset in ("tiny", "small"):
        A, c = preset_files(preset, tmp)
        for S, G in ((8, 3), (16, 4)):
            N, height = ss.load(A, c)
            dst, src = ss.edges(N)
            lay = ss.make_layout(f"square:{S}")
            pi, g, _r, _i, fch = ss.schedule(N, N.T.tocsr(), height, lay, "tail")
            R = lf._prep(dict(name="t", A=A, cutoffs=c, spec="tail", layout=f"square:{S}", hw=1, chunk=64, G=G))
            T, _M = lf.sim(R, lf.CS3_SQUARE)
            c1 = lf.CS3_SQUARE[1] / 3.0
            Rv = np.bincount(pi, minlength=S).astype(float)
            nnz = np.zeros((S, S))
            np.add.at(nnz, (pi[dst], pi[src]), 1.0)                # block N[v, x]: rows of class v, sources of class x
            d = np.abs(np.arange(S)[:, None] - np.arange(S)[None, :])
            k = np.where((d % G == 1) | (d == 0), 3.0, 2.0)
            bound = float((k * c1 * Rv[:, None] + ss.C_MAP * nnz).max())
            out.append((preset, S, bound, T))
    return out


def check_top_pack(tmp):
    """top_pack.py: the rows above the cut end up in one class, the schedule is legal (Theorem 2's rule) and has no
    more rounds than before."""
    import subprocess
    A, c = preset_files("small", tmp)
    N, height = ss.load(A, c)
    dst, src = ss.edges(N)
    lay = ss.make_layout("square:16")
    pi, g, _r, _i, _f = ss.schedule(N, N.T.tocsr(), height, lay, "tail")
    rnd = np.unique(g // 2, return_inverse=True)[1]
    f, out = os.path.join(tmp, "tp_in.npz"), os.path.join(tmp, "tp_out.npz")
    np.savez(f, pi=pi.astype(np.int32), rnd=rnd.astype(np.int32), spec="tail", layout="square:16")
    L = int(height.max()) + 1
    cut = L - 4
    res = subprocess.run([sys.executable, os.path.join(_HERE, "top_pack.py"), A, c, f, "--cut", str(cut), "--out", out,
                          "--S", "16", "--chunk", "64"], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    d = np.load(out)
    p2, r2 = d["pi"].astype(np.int64), d["rnd"].astype(np.int64)
    top = height > cut
    assert len(np.unique(p2[top])) == 1 and (p2[~top] == pi[~top]).all()
    assert (r2[dst] >= r2[src] + (p2[dst] != p2[src])).all()
    # --chain: legal, never more rounds, rows below the cut untouched, and equal to Theorem 2's rounds for its map
    import top_pack
    from dld_plan import rounds_for
    r0 = rounds_for(N, pi, height, "round")
    for cc in (L - 4, L - 6, 2):
        p3, r3, moved, worst = top_pack.chain_pack(N, height, pi, cc, cap=8)
        assert (r3[dst] >= r3[src] + (p3[dst] != p3[src])).all() and (p3[height <= cc] == pi[height <= cc]).all()
        assert np.array_equal(r3, rounds_for(N, p3, height, "round")) and r3.max() <= r0.max() and worst <= 8
    return int(rnd.max()) + 1, int(r2.max()) + 1, int(top.sum())


def check_predict(tmp):
    # the default build path: SDK 2.10 whatever the shell ($CSLC is set by the usernode's 2.10.1 wrappers too);
    # the legacy SDK 1.4.0 set only when LF_BUILD names it
    assert lf.default_build({}) == "sdk210" and lf.default_build({"CSLC": "/x/cslc"}) == "sdk210"
    assert lf.default_build({"LF_BUILD": "sdk14"}) == "sdk14" and lf.default_build({"LF_BUILD": "sdk210", "CSLC": "x"}) == "sdk210"
    A, c = preset_files("tiny", tmp)
    N, height = ss.load(A, c)
    lay = ss.make_layout("square:8")
    pi, g, r, _i, _f = ss.schedule(N, N.T.tocsr(), height, lay, "tail")
    f = os.path.join(tmp, "sched.npz")
    np.savez(f, pi=pi.astype(np.int32), rnd=(g // 2).astype(np.int32))
    T = lf.predict(A, c, f, layout="square:8", chunk=64)
    T2, _M = lf.sim(lf._prep(dict(name="t", A=A, cutoffs=c, spec="file:" + f, layout="square:8", hw=1, chunk=64)),
                    lf.CS3_SQUARE + lf.CS3_AUX)
    assert T > 0 and abs(T - T2) < 1e-6
    # the second constant set (appliance builds): chosen by lf.BUILD, a different and smaller time on this schedule
    lf.BUILD = "sdk210"
    Tb = lf.predict(A, c, f, layout="square:8", chunk=64)
    lf.BUILD = "sdk14"
    Tb2, _M = lf.sim(lf._prep(dict(name="t", A=A, cutoffs=c, spec="file:" + f, layout="square:8", hw=1, chunk=64)),
                     lf.CS3_SQUARE_210)
    assert abs(Tb - Tb2) < 1e-6 and Tb != T and abs(lf.predict(A, c, f, layout="square:8", chunk=64) - T) < 1e-6
    import dld_autofill                                           # the hook of `dld_autofill.py --lane-model`
    T3 = dld_autofill.lane_T(A, c, f, 64, ["--layout", "square:8"])
    assert abs(T - T3) < 1e-6
    # the window choice of --lane-model: among the kept windows that fit at the full piece size the lowest lane model
    # time replaces the placer's schedule; a window that does not fit, or fits only with smaller pieces, is ignored
    rest = ["--layout", "square:8", "--chunk", "64"]
    out = os.path.join(tmp, "pick.npz")
    kw = out[:-4] + "_windows"
    os.makedirs(kw, exist_ok=True)
    scheds, Ts = {}, {}
    rnd0 = np.unique(g // 2, return_inverse=True)[1].astype(np.int32)
    prng = np.random.default_rng(3)
    for name in ("l1", "l2", "l4"):                                # the tail and two relabelings of its classes
        perm = np.arange(8) if name == "l1" else prng.permutation(8)   # (legal: only class equality matters)
        scheds[name] = (perm[pi].astype(np.int32), rnd0)
    names = sorted(scheds)
    for k, name in enumerate(names):
        pi_, rnd_ = scheds[name]
        np.savez(os.path.join(kw, f"place_{name}.npz"), pi=pi_, rnd=rnd_, spec=f"place:b1.0:{name}", layout="square:8",
                 model_T=1000.0 + k, bytes_pe=5000 + k, fit_chunk=64, lam=float(name[1:]), fat=1.0)
        Ts[name] = dld_autofill.lane_T(A, c, os.path.join(kw, f"place_{name}.npz"), 64, rest)
    # one more window with the lowest possible time on file but no fit: must never be chosen
    pi_, rnd_ = scheds[names[0]]
    np.savez(os.path.join(kw, "place_l8.npz"), pi=pi_, rnd=rnd_, spec="place:b1.0:l8", layout="square:8",
             model_T=1.0, bytes_pe=99999, fit_chunk=0, lam=8.0, fat=1.0)
    worst = max(names, key=lambda n: Ts[n])
    bestn = min(names, key=lambda n: Ts[n])
    assert Ts[bestn] < Ts[worst], "the test needs schedules with different lane model times"
    pi_, rnd_ = scheds[worst]                                      # the "placer's choice": the worst of them
    np.savez(out, pi=pi_, rnd=rnd_, spec=f"place:b1.0:{worst}", layout="square:8", model_T=1.0, bytes_pe=1)
    Tp, Tpl, by, spec = dld_autofill.lane_pick(A, c, out, 64, rest, 1.0, 1, f"place:b1.0:{worst}", "test")
    d = np.load(out)
    assert abs(Tp - Ts[bestn]) < 1e-6 and Tp <= Ts[worst] + 1e-9
    if Ts[bestn] < Ts[worst]:
        assert np.array_equal(d["pi"], scheds[bestn][0]) and spec == f"place:b1.0:{bestn}" and by >= 5000
    # at a smaller piece size than the full one nothing is replaced
    np.savez(out, pi=pi_, rnd=rnd_, spec=f"place:b1.0:{worst}", layout="square:8", model_T=1.0, bytes_pe=1)
    Tq, _, by2, spec2 = dld_autofill.lane_pick(A, c, out, 32, rest, 1.0, 1, f"place:b1.0:{worst}", "test")
    assert spec2 == f"place:b1.0:{worst}" and by2 == 1 and np.array_equal(np.load(out)["pi"], pi_)
    return T


def check_pick_with_collapse():
    """dld_autofill.pick_with_collapse: the collapse is tried on every rung tied with the lowest, and the margin rule
    is applied to the rungs at their better form (the chr21 case and its neighbours)."""
    import dld_autofill as da
    mk = lambda F, T: dict(F=F, T=float(T))
    def run(Ts, cols, margin=0.02):
        rows = [mk(F, T) for F, T in Ts]
        best = rows[0]
        for r in rows[1:]:
            if r["T"] < best["T"] * (1 - margin):
                best = r
        tried = []
        def collapse(r):
            tried.append(r["F"])
            return None if cols.get(r["F"]) is None else dict(T=float(cols[r["F"]]), cut=9)
        b, c = da.pick_with_collapse(rows, best, margin, collapse)
        return b["F"], (None if c is None else c["T"]), tried
    # chr21: 32 is 2.1 % above 64 and out; 64 and 128 tie; 128's collapse is 5 % ahead and wins
    assert run([(8, 63674), (16, 58740), (32, 56390), (64, 55251), (128, 54653)], {64: 51424, 128: 48779}) == (128, 48779.0, [64, 128])
    # the same with a collapse of 128 that is ahead by less than the margin: the lower rung stays
    assert run([(64, 55251), (128, 54653)], {64: 51424, 128: 50900}) == (64, 51424.0, [64, 128])
    # one rung clearly ahead: only it is tried
    assert run([(64, 100437), (128, 96740)], {128: 93239}) == (128, 93239.0, [128])
    # no admissible collapse anywhere: the margin rule's pick, uncollapsed
    assert run([(64, 100.0), (128, 99.0)], {}) == (64, None, [64, 128])
    # the pick collapses, the tied higher rung does not and is not 2 % ahead of the collapsed pick
    assert run([(64, 100.0), (128, 99.0)], {64: 96.0}) == (64, 96.0, [64, 128])
    # the pick does not collapse, the tied higher rung does and is ahead by the margin
    assert run([(64, 100.0), (128, 99.0)], {128: 95.0}) == (128, 95.0, [64, 128])
    print("pick_with_collapse: tied rungs each get their collapse; the margin rule decides among them")


def main():
    check_pick_with_collapse()
    os.environ["LF_BUILD"] = "sdk14"        # the checks below are written against the first constant set; pinned
    lf.BUILD = "sdk14"                      # here and for any scoring process, whatever the shell is
    rng = np.random.default_rng(7)
    ss.C_MAP = 16.08
    with tempfile.TemporaryDirectory() as tmp:
        w = check_one_rate(tmp)
        print(f"1. one rate: lane_fit.sim equals sched_study.simulate on the presets (largest relative difference {w:.1e})")
        n = check_monotone(tmp, rng)
        print(f"2. monotone in every lane constant ({n} perturbations)")
        w, ef, el = check_prop15(rng)
        print(f"3. Proposition 15: error identity on 200 random busy lanes (largest deviation {w:.1e} cycles); a lane with "
              f"a total error of 0 has its fat round {ef:+,.0f} and the round after it {el:+,.0f} cycles off")
        n17 = check_prop17(tmp, rng)
        print(f"3b. Proposition 17 (3): neither model's time falls when input latencies or the distance factor grow ({n17} cases)")
        ra, rb, nt = check_top_pack(tmp)
        print(f"3c. top_pack.py: {nt} rows above the cut on one class, legal schedule, rounds {ra} -> {rb}")
        ok = True
        for preset, S, bound, T in check_theorem16(tmp):
            print(f"4. Theorem 16 [{preset} S={S}]: busiest PE needs {bound:,.0f} cycles of compute; lane model total {T:,.0f}"
                  + ("" if bound <= T else "   <-- the model's total is below the compute bound"))
            ok &= bound <= T
        T = check_predict(tmp)
        print(f"5. lane_fit.predict on a schedule file: {T:,.0f}")
    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
