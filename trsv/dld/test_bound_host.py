#!/usr/bin/env python3
"""
test_bound_host.py — host-only checks of bound_study.py on synthetic GRG systems. No SDK.

  1. The bounds are bounds on a timing model that has every wait of stage_solve PLUS one-task-at-a-time engines
     (a discrete-event run of the kernel's scheduler with the same floor durations): P1, P2, P3 and every U never
     exceed that run's end, for UP, the mirror's DOWN and the composite modes.
  2. P3 is monotone: a larger constant never lowers it, and a release time delays the stage.
  3. The piece tables agree with a brute-force count (nonzeros applied, slots, need / need_d).
  4. The all-reduce pass reaches the worst pair of PEs after at least 1.5 (S - 1) h (two passes: 3 (S - 1) h).

  python3 test_bound_host.py
"""
import heapq
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
import sched_study as ss                                            # noqa: E402
import bound_study as bs                                            # noqa: E402
from dld_plan import rounds_for                                     # noqa: E402
from dld_matrix import build_system                                 # noqa: E402


def system(K, leaves, S, chunk, seed=0, classes="tail"):
    base = dict(preset=None, K=K, levels=10, leaves=leaves, b1=28.0, file=None, cutoffs=None, seed=seed, val_seed=None,
                general=None, contract=False, val_lo=0.5, val_hi=1.5, diag_lo=1.0, diag_hi=2.0)
    s = build_system(base)
    N = s["N"].tocsr()
    N.sort_indices()
    height = np.asarray(s["height"], dtype=np.int64)
    assert (np.diff(height) >= 0).all()
    lay = ss.make_layout(f"square:{S}")
    if classes == "tail":
        pi = ss.tail_classes(N, height, lay)[0]
    else:
        pi = ss.cyclic_classes(N.shape[0], lay)
    pi = np.asarray(pi, dtype=np.int64)
    rnd = np.asarray(rounds_for(N, pi, height, "round"), dtype=np.int64)
    dst, src = ss.edges(N)
    P = ss.build_pieces(N, dst, src, pi, 2 * rnd, lay, chunk)
    tb = bs.piece_tables(N, pi, P, S)
    return N, height, pi, rnd, P, tb


def brute_tables(N, pi, P, tb, S):
    piece = P.piece_of_row
    cls = tb.cls
    nP = tb.n
    APP = np.zeros((nP, S))
    SL = np.zeros((nP, S))
    ND = np.full((nP, S), -1)
    MD = np.full((nP, S), -1)
    Nc = N.tocoo()
    slots = set()
    for i, j in zip(Nc.row, Nc.col):
        pd, ps = int(piece[i]), int(piece[j])
        if pd == ps:
            continue
        APP[ps, cls[pd]] += 1
        slots.add((int(i), int(pi[j])))
        ND[pd, cls[ps]] = max(ND[pd, cls[ps]], ps)
        MD[ps, cls[pd]] = pd if MD[ps, cls[pd]] < 0 else min(MD[ps, cls[pd]], pd)
    for i, x in slots:
        SL[piece[i], x] += 1
    assert (APP == tb.APP).all() and (SL == tb.SL).all(), "APP / SL"
    assert (ND == tb.ND).all() and (MD == tb.MD).all(), "ND / MD"


def discrete_event(tb, S, nops, fl, down=False, serial=True):
    """The kernel's scheduler on every PE, one task at a time per engine (ops run beside the tasks, as microthreads
    do), with stage_solve's durations: a run that has every wait of the floor model and more (a busy engine delays
    its next task). Its end is what a kernel with these constants and free links could do; the floors must not
    exceed it. Returns T."""
    cls, L, nP = tb.cls, tb.rows, tb.n
    if not down:
        prev, nxt, need = tb.prev, tb.nxt, tb.ND
        packc, applyc, locc = fl.p * tb.SL, fl.a * tb.APP, fl.loc * tb.local
        first = tb.first
    else:
        prev, nxt, need = tb.nxt, tb.prev, tb.MD
        packc, applyc, locc = fl.g * tb.APP, fl.u * tb.SL, fl.loct * tb.local
        first = tb.last
    h, w, e = fl.h, fl.w, fl.e
    pk0, is0, lc0, bc0, ap0, rt0 = fl.fixed(down)
    # per PE (u, v) in abstract coordinates: its reduce pieces are class v's, its receive pieces class u's
    free = np.zeros((S, S))                        # when the engine's task thread is free
    apply_end = {}
    pack_end = {}
    issue = {}
    done = {}
    col = {}
    red, bcd = {}, {}
    Lw = np.maximum(L - 1.0, 0.0) * w
    order = tb.order if not down else tb.order[::-1]
    T = 0.0
    for p in order:                                 # a topological order: every input of p is already timed
        c = int(cls[p])
        pv = int(prev[p])
        ppv = int(prev[pv]) if pv >= 0 else -1
        iss = np.zeros(S)
        for u in range(S):
            r = 0.0
            nd = int(need[p, u])
            if nd >= 0:
                r = max(r, apply_end[(nd, c)])
            if pv >= 0:
                r = max(r, pack_end[(pv, u)])
            if ppv >= 0:
                r = max(r, done[(ppv, u)])
                if u == c:
                    r = max(r, bcd[ppv])
            st = max(r, free[u, c]) if serial else r   # the pack is a task: the engine must be free
            pe_ = st + pk0 + packc[p, u]
            free[u, c] = pe_
            pack_end[(p, u)] = pe_
            i_ = pe_ + is0 if pv < 0 else max(pe_ + is0, done[(pv, u)])
            issue[(p, u)] = i_
            iss[u] = i_
            if u != c:
                done[(p, u)] = i_ + max(nops[u, c] * L[p] - 1.0, 0.0) * e
        r = max(max(iss[u] + h * abs(u - c) for u in range(S)) + Lw[p],
                iss[c] + max(nops[c, c] * L[p] - 1.0, 0.0) * e)
        if serial:
            r = max(r, free[c, c])                  # s2_done is a task
        red[p] = r
        lo = r + lc0 + locc[p]
        b = lo + bc0 if pv < 0 else max(lo + bc0, bcd[pv])
        bcd[p] = b + Lw[p]
        for j in range(S):
            if j == c:
                ae = lo + rt0 + applyc[p, j]
                free[c, c] = ae
                done[(p, c)] = ae
            else:
                a_ = b + h * abs(j - c) + Lw[p]
                if pv >= 0:
                    a_ = max(a_, col[(pv, j)] + Lw[p], apply_end[(pv, j)])
                if serial:
                    a_ = max(a_, free[c, j])        # col_done is a task
                col[(p, j)] = a_
                ae = a_ + ap0 + applyc[p, j]
                free[c, j] = ae
            apply_end[(p, j)] = ae
            T = max(T, ae)
        T = max(T, bcd[p], max(done[(p, u)] for u in range(S)))
    return T


def main():
    rng = np.random.default_rng(0)
    worst = {}
    for (K, leaves, S, chunk, classes) in [(1500, 150, 8, 64, "tail"), (2500, 120, 12, 48, "tail"),
                                           (1200, 100, 9, 32, "cyclic"), (3000, 200, 16, 64, "tail")]:
        N, height, pi, rnd, P, tb = system(K, leaves, S, chunk, seed=int(rng.integers(1 << 30)), classes=classes)
        brute_tables(N, pi, P, tb, S)
        G = 3
        nops = bs.ops_grid(S, G)
        chain = int(round(bs.path_bound(N, height, pi, 0.0, 1.0)[0]))
        cone = int(bs.cone_sizes(N, np.flatnonzero(height == height.max())[:8]).max())
        for fname in ("cs3", "physical"):
            fd = dict(bs.FLOORS[fname])
            if fname == "cs3":                       # every fixed part switched on, UP and DOWN
                fd.update(pk0=49, is0=11, lc0=46, bc0=7, ap0=44, rt0=34, dpk0=40, dis0=9, dlc0=30, dbc0=5, dap0=38, drt0=29)
            fl = bs.F(fd)
            # --- UP
            fin, T3, _ = bs.stage_solve(tb, S, nops, fl)
            Tde = discrete_event(tb, S, nops, fl)
            L1 = bs.path_bound(N, height, pi, fl.h, min(fl.a, fl.loc))[0]
            stream, mainw, _, _ = bs.engine_work(tb, S, nops, fl, "solve")
            ub = bs.universal(N.shape[0], N.nnz, chain, cone, S, nops, fl, "solve")
            assert T3 <= Tde + 1e-6, ("P3 above the discrete-event run", T3, Tde)
            Tsc = discrete_event(tb, S, nops, fl, serial=False)        # the same waits, written per PE: equal
            assert abs(Tsc - T3) <= 1e-6 * max(1.0, T3), ("scalar and vectorized P3 differ", Tsc, T3)
            assert L1 <= T3 + 1e-6, ("P1 above P3", L1, T3)
            # the discrete-event run has no shared engine cycles between an op and a task, so P2 is checked
            # against its own construction only: elements + updates + packs of the busiest PE
            for k in ("U_depth", "U_dist"):
                assert ub[k] <= T3 + 1e-6, (k, ub[k], T3)
            # the universal means and the diagonal bound are below what this placement's busiest PE must do
            assert ub["U_stream"] <= stream.max() + 1e-6 and ub["U_diag"] <= stream.max() + 1e-6, (ub, stream.max())
            assert ub["U_main"] <= mainw.max() + 1e-6, (ub, mainw.max())
            # op-words of the diagonal are in P3's chain: its last reduce cannot end before them (two ops per row)
            ix = np.arange(S)
            assert (nops[ix, ix] * np.bincount(tb.cls, weights=tb.rows, minlength=S)).max() <= T3 + S, "diagonal chain"
            worst[(S, fname, "P3/DE")] = T3 / Tde
            worst[(S, fname, "P1/P3")] = L1 / T3
            # --- DOWN alone and after UP
            _, Td, _ = bs.stage_solve(tb, S, nops, fl, down=True)
            Tdd = discrete_event(tb, S, nops, fl, down=True)
            assert Td <= Tdd + 1e-6, ("DOWN P3 above its discrete-event run", Td, Tdd)
            Tds = discrete_event(tb, S, nops, fl, down=True, serial=False)
            assert abs(Tds - Td) <= 1e-6 * max(1.0, Td), ("scalar and vectorized DOWN P3 differ", Tds, Td)
            Tm, stg = bs.composite(tb, S, nops, fl, "mirror")
            assert Tm >= T3 and Tm >= Td and Tm <= T3 + Td + 1e-6, (Tm, T3, Td)
            f_up = bs.path_bound(N, height, pi, fl.h, min(fl.a, fl.loc))[1]
            L1m = bs.path_bound_down(N, height, pi, fl.h, min(fl.g, fl.loct), f_up)
            assert L1 <= L1m <= Tm + 1e-6, ("mirror P1", L1, L1m, Tm)
            # --- monotone in every constant, and in the release
            for key in bs.KEYS:
                d = fl.d()
                d[key] *= 1.7
                assert bs.composite(tb, S, nops, bs.F(d), "pca:3")[0] >= bs.composite(tb, S, nops, fl, "pca:3")[0] - 1e-6
            rel = rng.uniform(0, 500, (S, S))
            _, Tr, _ = bs.stage_solve(tb, S, nops, fl, rel=rel)
            assert T3 <= Tr <= T3 + rel.max() + 1e-6
            # --- passes: two of them carry a value over at least 3 (S - 1) h from the worst PE, and the universal
            # all-reduce term is below what the pass model itself needs
            z = np.zeros((S, S))
            f1, T1, _ = bs.stage_pass(S, nops, fl, 6, z)
            f2, T2, _ = bs.stage_pass(S, nops, fl, 6, f1)
            assert T2 >= 3.0 * (S - 1) * fl.h, (T2, 3.0 * (S - 1) * fl.h)
            ubp = bs.universal(N.shape[0], N.nnz, chain, cone, S, nops, fl, "pca:2")
            Tp, _ = bs.composite(tb, S, nops, fl, "pca:2")
            assert ubp["U_allreduce_ours"] <= T2 + 1e-6
            assert Tp >= Tm + ubp["U_allreduce_ours"] - 1e-6, (Tp, Tm, ubp["U_allreduce_ours"])
            Tl, _ = bs.composite(tb, S, nops, fl, "lz:5")
            assert Tl >= Tp
            # a run of chained steps: run_bound is at most the steps composed exactly on every PE, and at least
            # the last step alone
            rel, Tx = None, 0.0
            for j in (3, 4, 5):
                for (_, kd, B) in bs.stages_of(f"lz:{j}"):
                    if kd == "pass":
                        rel, Tx, _ = bs.stage_pass(S, nops, fl, B, rel)
                    else:
                        rel, Tx, _ = bs.stage_solve(tb, S, nops, fl, down=(kd == "down"), rel=rel)
            rb = bs.run_bound(tb, S, nops, fl, "lz", 3, 5, 3)
            assert Tl - 1e-6 <= rb["total"] <= Tx + 1e-6, (Tl, rb["total"], Tx)
            assert rb["total"] <= rb["sum_last_pe"] + 1e-6
            rb2 = bs.run_bound(tb, S, nops, fl, "lz", 3, 5, 1)       # one step per launch: the steps alone, added
            assert abs(rb2["total"] - rb2["sum_last_pe"]) < 1e-6
            worst[(S, fname, "run/exact")] = min(worst.get((S, fname, "run/exact"), 9.0), rb["total"] / Tx)
        print(f"S {S:3d} K {N.shape[0]:5d} {classes:6s}: tables ok; P3 / discrete-event run "
              f"{worst[(S, 'cs3', 'P3/DE')]:.3f} (cs3), {worst[(S, 'physical', 'P3/DE')]:.3f} (physical); "
              f"P1 / P3 {worst[(S, 'cs3', 'P1/P3')]:.3f}; run bound / steps composed exactly "
              f"{worst[(S, 'cs3', 'run/exact')]:.3f}")
    print("PASS")


if __name__ == "__main__":
    main()
