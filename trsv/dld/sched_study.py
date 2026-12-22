#!/usr/bin/env python3
"""
sched_study.py — host-only study for the DLD solver (no SDK): (1) "super-PE" / rectangular grid layouts that use more of
the 762 x 1172 wafer than the 755 x 755 square, (2) round schedules other than height levels (Mikado's wavefront).

Event model, one record per piece (a piece = <= CHUNK rows of one class streamed as one row reduce + one multicast):
    ready(p)  = max over column classes u feeding p:  avail(last needed piece of u) + L0 + h_mc |ρ_u - ρ_v| + h_red |γ_u - γ_v|
    start(p)  = max(ready(p), lane_free(λ_v))
    lane_free = start(p) + c_lane * n_p + o                (λ_v = the PE row that streams class v; the bottleneck PE of a row
                                                            runs 2 row passes + 1 column sink, so c_lane = c1 (2 + R/C))
    avail(p)  = lane_free + c_loc * loc_p + c_out * n_p   (diagonal local solve, then the multicast stream)
    T         = max avail
  (γ_v, ρ_v) = PE column / row of class v's root (the "diagonal" PE). A dependency travels down column γ_u from the root of u
  to PE row ρ_v (multicast, router hops h_mc = 2.07) and then along row ρ_v to the root of v (two-phase reduce: router
  transit 2.07 + leader adds 12.1 / G per hop). "Last needed piece of u": column chunks are applied in order (need[]).
  Constants: hop 12.1 / router 2.07 (hopbench), c1 from opbench (3 streams 3.16-3.26 cycles/element), c_loc 20.
  Fitted: L0 (per-dependency fixed cost: pack, apply, task, segment fill) and o (per-piece overhead), see --calibrate.

Layouts (all keep the DLD layout lemma: N[i, j] on PE(γ(π(j)), ρ(π(i))), x_i born at the root of π(i)):
  square:S          today: S x S, classes = PE rows = PE columns, root (v, v)
  superpe:K         a 3x2 super-PE, split: 3K x 2K PEs (K = 377 -> 1131 x 754). Super block k has 3 PE rows
                    (row lanes 3k..3k+2, one reduce each) and 2 PE columns. Roots: lane 0 -> (2k, 3k), lane 2 -> (2k+1, 3k+2),
                    lane 1 split: half its pieces root at (2k, 3k+1), half at (2k+1, 3k+1). Every lane carries N/(3K) rows,
                    every PE column N/(2K) values, each column has 2 roots (two multicast colors, 6 of 6 input queues).
  superpe-unbal:K   same block, lane 1 rooted only at (2k+1, 3k+1): columns 2k carry 2 lanes, 2k+1 one (no lane split).
  literal:K         one class per super block (K classes, root (2k, 3k+1)): the 6 PEs pool memory, one PE per block
                    is the root and streams the whole class (N/K rows); a multicast tree covers both PE columns.
  rect:RxC          rectangle, lanes split across columns like superpe (balanced), roots on a staircase.

Schedules (class map π + group key per row; pieces = rows of one (class, group) cut at CHUNK):
  levels            π = i mod S, group = height (trsv/ v1 = Mikado's level-set wavefront)
  cyclic            π = i mod S, DLD rounds (r2 "cyclic")
  tail              tail packing (r2/r3 "tail"), DLD rounds
  split[:s[:FCH[:mode[:m]]]]   tail π; rows with round slack >= s (ALAP - ASAP, same π) leave their round's piece and go to
                    filler pieces (<= FCH rows) streamed between two critical pieces of their class, at the earliest /
                    spread / latest legal slot (mode e|s|l), keeping m groups (default 2) to producers and consumers in
                    other classes. Critical pieces run first; fillers fill the latency gaps.
  flat[:mode]       tail π, every row re-timed inside [ASAP, ALAP] rounds (mode e|s|l): EDF-style flattening, one group per round
  grow:ROWS[:CAP]   tail packing extended to every height with < ROWS rows per class (GrowLocal-like superstep growing),
                    CAP tail rows per class (default 2x mean)
  center:T[:TGT[:WMIN]]  heights with < T rows per class go to the classes nearest the grid centre, window = rows / TGT
                    classes (>= WMIN): the latency of a wide thin round is set by the hop distance, not by work
  file:PATH         the class map of a saved schedule .npz (dld_place.py), DLD rounds; usable as @base of split / fill
  filer:PATH        the class map and the rounds of a saved schedule .npz

  python3 sched_study.py --file ../../chr21_red8_A.npz --cutoffs ../../chr21_red8_cutoffs.npy --study
"""
import argparse
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
from dld_plan import rounds_for, ragged_arange                      # noqa: E402
from dld_matrix import contract_aliases                             # noqa: E402
from trsv_gen import heights_from_adjacency                         # noqa: E402

T0 = time.perf_counter()


def log(msg):
    print(f"[{time.perf_counter() - T0:6.1f}s] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------
# matrix
# ------------------------------------------------------------------------------------------------
def load(file, cutoffs, contract=False):
    A = sp.load_npz(file).tocsr()
    A.sum_duplicates()
    A.sort_indices()
    cut = np.load(cutoffs).astype(np.int64)
    height = np.repeat(np.arange(len(cut) - 1, dtype=np.int64), np.diff(cut))
    if contract:
        A, _, _ = contract_aliases(A)
        height = heights_from_adjacency(A).astype(np.int64)
    A = sp.csr_matrix((np.ones(A.nnz, dtype=np.int8), A.indices.astype(np.int32), A.indptr.astype(np.int64)),
                      shape=A.shape)
    return A, height


def edges(N):
    """dst <- src for every nonzero N[dst, src] (src < dst, topological)."""
    dst = np.repeat(np.arange(N.shape[0], dtype=np.int32), np.diff(N.indptr))
    return dst, N.indices.astype(np.int32)


# ------------------------------------------------------------------------------------------------
# layouts
# ------------------------------------------------------------------------------------------------
# fabric latencies (hopbench): cycles per router transit and per store-and-forward hop. CS-3: 2.07 and 12.1;
# SDK 1.4.0 fabric simulator: about 1.0 and 9.0. Set before make_layout() to model another platform.
H_ROUTER = 2.07
H_HOP = 12.1


class Layout:
    """n_classes roots at (gamma, rho); slot_class maps the cyclic slot i mod n_slots to a class (rows per class are
    proportional to the slots it owns); lane[c] = PE row that streams class c; R x C PEs; load = c_lane / c1."""

    def __init__(self, name, gamma, rho, lane, slot_class, R, C, load, G=None):
        self.name = name
        self.gamma = np.asarray(gamma, dtype=np.int64)
        self.rho = np.asarray(rho, dtype=np.int64)
        self.lane = np.asarray(lane, dtype=np.int64)
        self.slot_class = np.asarray(slot_class, dtype=np.int64)
        self.n_classes = len(self.gamma)
        self.n_lanes = int(self.lane.max()) + 1
        self.R, self.C = int(R), int(C)
        self.load = float(load)
        g = G if G is not None else max(1, int(round(C ** 0.5)))
        self.G = g if g % 2 == 1 else g + 1
        self.h_mc = H_ROUTER
        self.h_red = H_ROUTER + H_HOP / self.G

    @property
    def pes(self):
        return self.R * self.C

    def __str__(self):
        return (f"{self.name}: {self.C} x {self.R} PEs ({self.pes:,}), {self.n_classes} classes, {self.n_lanes} row lanes, "
                f"lane load {self.load:.2f} c1, G {self.G}")


def make_layout(spec):
    kind, _, arg = spec.partition(":")
    if kind == "square":
        S = int(arg)
        a = np.arange(S)
        return Layout(spec, a, a, a, a, S, S, 3.0)
    if kind in ("superpe", "superpe-unbal"):
        K = int(arg)
        R, C = 3 * K, 2 * K
        if kind == "superpe":
            # 4 roots per block: lane 0 (2 slots), lane 1 west (1), lane 1 east (1), lane 2 (2)
            g0 = [0, 0, 1, 1]
            r0 = [0, 1, 1, 2]
            slots = [0, 0, 1, 2, 3, 3]
            load = 2.0 + R / C                                    # rows N/R per lane, values N/C per column
        else:
            g0 = [0, 1, 0]                                        # lane 0 -> col 0, lane 1 -> col 1, lane 2 -> col 0
            r0 = [0, 1, 2]
            slots = [0, 1, 2]
            load = 4.0                                            # leader in a 2-lane column: 2 N/R + 2 N/R
        nr = len(g0)
        k = np.repeat(np.arange(K), nr)
        gamma = 2 * k + np.tile(g0, K)
        rho = 3 * k + np.tile(r0, K)
        slot_class = (np.repeat(np.arange(K), len(slots)) * nr + np.tile(slots, K))
        return Layout(spec, gamma, rho, rho, slot_class, R, C, load)
    if kind == "literal":
        K = int(arg)
        a = np.arange(K)
        # one root per block streams all N/K rows of its class: today's diagonal load on twice the rows
        return Layout(spec, 2 * a, 3 * a + 1, a, a, 3 * K, 2 * K, 3.0)
    if kind in ("aux", "auxr"):
        # ("auxr:W:g" is the same layout turned by 90 degrees: W is then the lane length in PE rows.)
        # W PE columns of which every (g + 1)-th (0, g + 1, 2 (g + 1), ..., and W - 1) is an auxiliary column that holds
        # no class: its PEs take no column stream and no nonzeros, they only join row streams. One class per remaining
        # column and one PE row per class. With the joins on auxiliary PEs and the diagonal receiving its finished piece
        # from the nearest one, no PE runs more than two streams per row (CS-3 opbench: 2.12 cycles per element against
        # 3.16 for three), so load = 2.
        f = arg.split(":")
        W = int(f[0])
        g = int(f[1]) if len(f) > 1 else 28
        aux = set(range(0, W, g + 1)) | {W - 1}
        cols = np.array([x for x in range(W) if x not in aux])
        a_ = np.arange(len(cols))
        lay = Layout(spec, cols, a_, a_, a_, len(cols), W, 2.0, G=g)
        lay.aux_cols = np.array(sorted(aux), dtype=np.int64)
        lay.turned = kind == "auxr"          # auxiliary ROWS: the same lanes along N-S (compile_dld.py --aux-rows)
        return lay
    if kind == "rect-unbal":
        # one class per PE row (lane l), root in the staircase column floor(C l / R): a PE column holds one or two
        # roots. A leader that sits in a two-root column takes 2 N/R (its lane, twice) + 2 N/R (two column streams).
        R, C = (int(x) for x in arg.lower().split("x"))
        a = np.arange(R)
        return Layout(spec, (a * C) // R, a, a, a, R, C, 4.0 if R > C else 3.0)
    if kind == "rect":
        R, C = (int(x) for x in arg.lower().split("x"))
        # balanced: lane l carries 2 slots split over the staircase columns floor(C*(2l)/(2R)), floor(C*(2l+1)/(2R))
        lanes = np.repeat(np.arange(R), 2)
        half = np.arange(2 * R)
        gam = (half * C) // (2 * R)
        key = lanes * C + gam
        uniq, inv = np.unique(key, return_inverse=True)
        gamma = uniq % C
        rho = uniq // C
        return Layout(spec, gamma, rho, rho, inv, R, C, 2.0 + R / C)
    raise ValueError(spec)


# ------------------------------------------------------------------------------------------------
# class maps and schedules
# ------------------------------------------------------------------------------------------------
def cyclic_classes(K, lay):
    return lay.slot_class[np.arange(K, dtype=np.int64) % len(lay.slot_class)]


def tail_classes(N, height, lay, tail_level=None, tail_cap=None, pi0=None):
    """dld_plan.classes_for(mode='tail') on an arbitrary layout: cyclic head (or pi0), tail rows greedily into the class
    of a source that gives the smallest round (cap per class), else the least-loaded class."""
    K = N.shape[0]
    S = lay.n_classes
    pi = cyclic_classes(K, lay) if pi0 is None else pi0.copy()
    sizes = np.bincount(height)
    if tail_level is None:
        small = np.flatnonzero(sizes < S)
        tail_level = int(small[0]) if len(small) else int(height.max()) + 1
    tail = np.flatnonzero(height >= tail_level)
    if len(tail) == 0:
        return pi, dict(tail_level=tail_level, tail_rows=0)
    if tail_cap is None:
        tail_cap = max(1, int(np.ceil(2.0 * len(tail) / S)))
    r = rounds_for(N, pi, height, "round")
    load = np.zeros(S, dtype=np.int64)
    indptr, indices = N.indptr, N.indices
    for i in tail:
        src = indices[indptr[i]:indptr[i + 1]]
        if len(src) == 0:
            c = int(np.argmin(load))
            pi[i] = c
            r[i] = 0
            load[c] += 1
            continue
        rs, ps = r[src], pi[src]
        best, best_key = -1, None
        for c in np.unique(ps):
            if load[c] >= tail_cap:
                continue
            rc = int(np.max(rs + (ps != c)))
            key = (rc, -int(np.sum(ps == c)), int(load[c]))
            if best_key is None or key < best_key:
                best, best_key = int(c), key
        if best < 0:
            best = int(np.argmin(load))
        pi[i] = best
        r[i] = int(np.max(rs + (ps != best)))
        load[best] += 1
    return pi, dict(tail_level=tail_level, tail_rows=int(len(tail)), tail_cap=int(tail_cap),
                    tail_max_per_class=int(load.max()))


def center_classes(N, height, lay, thin_rows, target, wmin):
    """Thin heights (fewer than thin_rows rows per class) go to a window of classes around the grid centre: a fat-round
    source is then at most half the diameter away, and thin -> thin dependencies stay inside the window. Window width
    per height = clip(rows / target, wmin, n_classes) classes nearest the centre (by the model's hop metric)."""
    K = N.shape[0]
    pi = cyclic_classes(K, lay)
    dist = lay.h_mc * np.abs(lay.rho - (lay.R - 1) / 2) + lay.h_red * np.abs(lay.gamma - (lay.C - 1) / 2)
    near = np.argsort(dist, kind="stable")
    order, bounds = _level_groups(height)
    moved, levels = 0, []
    for h in range(len(bounds) - 1):
        rows = np.sort(order[bounds[h]:bounds[h + 1]])
        n = len(rows)
        if n == 0 or n >= thin_rows * lay.n_classes:
            continue
        W = int(min(lay.n_classes, max(wmin, int(np.ceil(n / target)))))
        pi[rows] = near[:W][np.arange(n) % W]
        moved += n
        levels.append(h)
    return pi, dict(center_levels=f"{levels[0]}..{levels[-1]}" if levels else "-", center_rows=moved)


def grow_level(height, lay, rows_per_class):
    """First height whose rows per class drop below rows_per_class (tail packing starts there)."""
    sizes = np.bincount(height)
    small = np.flatnonzero(sizes < rows_per_class * lay.n_classes)
    return int(small[0]) if len(small) else int(height.max()) + 1


def _level_groups(height):
    order = np.argsort(height, kind="stable")
    bounds = np.searchsorted(height[order], np.arange(int(height.max()) + 2))
    return order, bounds


def alap_rounds(N, NT, pi, rnd, height):
    """Latest round of every row with the same class map: a(i) = min over consumers k (a(k) - [π(i) != π(k)]),
    rows without consumers a = last round. NT = N.T in CSR (consumers of a row)."""
    D = int(rnd.max())
    a = np.full(len(rnd), D, dtype=np.int64)
    order, bounds = _level_groups(height)
    for h in range(len(bounds) - 2, -1, -1):
        rows = order[bounds[h]:bounds[h + 1]]
        cnt = NT.indptr[rows + 1] - NT.indptr[rows]
        rows = rows[cnt > 0]
        if len(rows) == 0:
            continue
        cnt = cnt[cnt > 0]
        st = NT.indptr[rows]
        cons = NT.indices[np.repeat(st, cnt) + ragged_arange(cnt)]
        src = np.repeat(rows, cnt)
        val = a[cons] - (pi[cons] != pi[src])
        a[rows] = np.minimum.reduceat(val, np.cumsum(cnt) - cnt)
    assert (a >= rnd).all(), "ALAP below ASAP"
    return a


def _pick(lo, hi, mode, rng_u):
    if mode == "e":
        return lo
    if mode == "l":
        return hi
    return lo + np.floor(rng_u * (hi - lo + 1)).astype(np.int64)


def retime(N, NT, pi, rnd, height, s_min, mode, flat=False, seed=0, margin=2):
    """Group key per row (pieces never span groups; lane order = group order).
    split (flat=False): critical rows (slack < s_min) keep group 2 r(i); the others get a group in [lb, dl], odd when
                        possible (a filler piece between two critical pieces), chosen per mode.
    flat (flat=True):   every row gets an even group 2 r'(i) with r' in [lb, dl] (whole rounds, no separate fillers).
    Legal: for every edge j -> i, g(j) < g(i) across classes and g(j) <= g(i) inside a class (forward pass from
    lower bounds, deadlines from a backward pass). Lanes run their pieces in order, so a filler that depends on the group
    just before it (or feeds the group just after it) stalls its lane and adds a latency hop: fillers keep `margin` groups
    to their producers and consumers in other classes when the window allows (else they fall back to the legal bound)."""
    K = len(rnd)
    a = alap_rounds(N, NT, pi, rnd, height)
    slack = a - rnd
    D = int(rnd.max())
    if flat:
        crit = np.zeros(K, dtype=bool)
    else:
        crit = slack < s_min
    order, bounds = _level_groups(height)
    # deadlines (backward): critical rows fixed at 2 r; others: min over consumers (g(k) or dl(k)) - [π differs]
    dl = np.full(K, 2 * D + 1, dtype=np.int64)
    if flat:
        dl[:] = 2 * a
    dl[crit] = 2 * rnd[crit]
    dlm = dl.copy()
    if not flat:
        for h in range(len(bounds) - 2, -1, -1):
            rows = order[bounds[h]:bounds[h + 1]]
            rows = rows[~crit[rows]]
            cnt = NT.indptr[rows + 1] - NT.indptr[rows]
            rows, cnt = rows[cnt > 0], cnt[cnt > 0]
            if len(rows) == 0:
                continue
            cons = NT.indices[np.repeat(NT.indptr[rows], cnt) + ragged_arange(cnt)]
            src = np.repeat(rows, cnt)
            dif = pi[cons] != pi[src]
            val = dl[cons] - dif
            dl[rows] = np.minimum(dl[rows], np.minimum.reduceat(val, np.cumsum(cnt) - cnt))
            valm = dl[cons] - margin * dif
            dlm[rows] = np.minimum(dlm[rows], np.minimum.reduceat(valm, np.cumsum(cnt) - cnt))
    # forward pass
    rng = np.random.default_rng(seed)
    g = np.full(K, -1, dtype=np.int64)
    for h in range(len(bounds) - 1):
        rows = order[bounds[h]:bounds[h + 1]]
        cnt = N.indptr[rows + 1] - N.indptr[rows]
        lb = np.zeros(len(rows), dtype=np.int64)
        lbm = np.zeros(len(rows), dtype=np.int64)
        m = cnt > 0
        if m.any():
            rr, cc = rows[m], cnt[m]
            src = N.indices[np.repeat(N.indptr[rr], cc) + ragged_arange(cc)]
            dst = np.repeat(rr, cc)
            assert (g[src] >= 0).all()
            dif = pi[src] != pi[dst]
            lb[m] = np.maximum.reduceat(g[src] + dif, np.cumsum(cc) - cc)
            lbm[m] = np.maximum.reduceat(g[src] + margin * dif, np.cumsum(cc) - cc)
        hi = dl[rows]
        assert (lb <= hi).all(), f"height {h}: no legal group"
        cr = crit[rows]
        out = np.empty(len(rows), dtype=np.int64)
        out[cr] = hi[cr]
        nc = ~cr
        if nc.any():
            l2, h2 = lb[nc], hi[nc]
            u = rng.random(int(nc.sum()))
            if flat:
                lo_r = (l2 + 1) // 2                              # even groups only: rounds in [ceil(lb/2), floor(dl/2)]
                hi_r = h2 // 2
                ok = lo_r <= hi_r
                pick = np.where(ok, 2 * _pick(lo_r, np.maximum(hi_r, lo_r), mode, u), l2)
            else:
                lm, hm = lbm[nc], np.minimum(dlm[rows][nc], h2)
                wide = lm <= hm
                l2 = np.where(wide, lm, l2)
                h2 = np.where(wide, hm, h2)
                o1 = l2 | 1
                o2 = np.where(h2 % 2 == 1, h2, h2 - 1)
                ok = o1 <= o2
                po = o1 + 2 * _pick(np.zeros_like(o1), np.maximum((o2 - o1) // 2, 0), mode, u)
                pick = np.where(ok, po, l2)
            out[nc] = pick
        g[rows] = out
    return g, dict(crit=int(crit.sum()), slack_median=float(np.median(slack)), rows=K)


CTX = {}          # dst, src, chunk and the model constants (L0, o, cs, c1), set in main; used by the "fill" schedule


def fill_schedule(N, NT, height, lay, pi, rnd, s_min=1, fch=512, margin=2, safety=0.8, select="slack"):
    """Model-guided list scheduling (critical path first, earliest deadline first into the latency gaps).
    1. Critical rows (round slack < s_min) keep their round: group 2 r. Simulate those pieces alone to get, per lane and
       round t, the idle gap between its last critical piece of round <= t and its first of round > t.
    2. Every other row is a filler: slot t = a piece streamed in that gap (group 2 t + 1, <= fch rows). Slots are filled
       in increasing t; a row is a candidate once its filler inputs are placed and t >= its legal bound (crit input
       rounds, filler input slots + 1); it is placed by EDF on its soft deadline while the lane's gap has room
       (capacity = safety * gap / lane time per row), and unconditionally at its legal deadline (crit consumer round - 1,
       filler consumer slot - 1). Soft bounds keep `margin` slots to producers and consumers so a filler does not stall
       the in-order lane (it is ready when the lane reaches it, and done a round before it is needed).
    The order is static, so the hardware can follow it with the existing need[] gating; if the model's timing is off,
    a lane stalls instead of running ahead (correctness does not depend on the model)."""
    K = len(rnd)
    dst, src = CTX["dst"], CTX["src"]
    c_lane = CTX["c1"] * lay.load * CTX["cs"]
    a = alap_rounds(N, NT, pi, rnd, height)
    slack = a - rnd
    D = int(rnd.max()) + 1

    def timeline(crit):
        """Simulate the pieces of the rows in `crit` alone: per lane and round t, filler capacity (rows) of the gap
        between the lane's last piece of round <= t and its first of round > t (inf after its last piece)."""
        keep = np.flatnonzero(crit)
        newid = np.full(K, -1, dtype=np.int64)
        newid[keep] = np.arange(len(keep))
        m = crit[dst] & crit[src]
        Pc = build_pieces(None, newid[dst[m]].astype(np.int32), newid[src[m]].astype(np.int32), pi[keep],
                          2 * rnd[keep], lay, CTX["chunk"])
        del m, newid
        Tc, st, dn = simulate(Pc, lay, CTX["L0"], CTX["o"], CTX["c1"], cs=CTX["cs"], want_times=True)
        rc = Pc.grp // 2
        done = np.full((lay.n_lanes, D), -np.inf)
        np.maximum.at(done, (Pc.lane, rc), dn)
        done = np.maximum.accumulate(np.where(np.isfinite(done), done, 0.0), axis=1)
        nxt = np.full((lay.n_lanes, D + 1), np.inf)
        np.minimum.at(nxt, (Pc.lane, rc), st)
        nxt = np.minimum.accumulate(nxt[:, ::-1], axis=1)[:, ::-1]
        gap = nxt[:, 1:] - done
        return Tc, np.floor(np.maximum(0.0, safety * gap) / (c_lane + CTX["o"] / fch))

    if select == "slack":
        crit = slack < s_min
    else:
        # "cap": start from every row in its round; move only as many rows (largest slack first, per lane) out of their
        # rounds as the finite gaps of that schedule can hold; everything else stays where it is
        _, cap0 = timeline(np.ones(K, dtype=bool))
        budget = np.where(np.isfinite(cap0), cap0, 0.0).sum(axis=1)
        lane_of = lay.lane[pi]
        elig = np.flatnonzero(slack >= 2 * margin - 1)
        o2 = np.lexsort((-slack[elig], lane_of[elig]))
        el = lane_of[elig][o2]
        cnt = np.bincount(el, minlength=lay.n_lanes)
        rank = ragged_arange(cnt[cnt > 0])
        movers = elig[o2][rank < budget[el]]
        crit = np.ones(K, dtype=bool)
        crit[movers] = False
    Tc, cap = timeline(crit)
    # 2. deadlines of fillers (backward): legal (hi_leg) and soft (hi_m), in slots. A filler whose legal window is
    #    empty (earliest slot after its stay inputs and filler chain > latest slot before its stay consumers, e.g. the
    #    middle of an intra-class chain inside one round) goes back to its round; repeat until every window is non-empty.
    BIG = 10 ** 6
    order, bounds = _level_groups(height)
    for _it in range(20):
        filler = ~crit
        hi_leg = np.full(K, BIG, dtype=np.int64)
        hi_m = np.full(K, BIG, dtype=np.int64)
        for h in range(len(bounds) - 2, -1, -1):
            rows = order[bounds[h]:bounds[h + 1]]
            rows = rows[filler[rows]]
            cnt = NT.indptr[rows + 1] - NT.indptr[rows]
            rows, cnt = rows[cnt > 0], cnt[cnt > 0]
            if len(rows) == 0:
                continue
            cons = NT.indices[np.repeat(NT.indptr[rows], cnt) + ragged_arange(cnt)]
            seg = np.cumsum(cnt) - cnt
            cc = crit[cons]
            vleg = np.where(cc, rnd[cons] - 1, hi_leg[cons] - 1)
            vm = np.where(cc, rnd[cons] - margin, hi_m[cons] - margin)
            hi_leg[rows] = np.minimum.reduceat(vleg, seg)
            hi_m[rows] = np.minimum.reduceat(vm, seg)
        lo_f = np.zeros(K, dtype=np.int64)
        for h in range(len(bounds) - 1):
            rows = order[bounds[h]:bounds[h + 1]]
            rows = rows[filler[rows]]
            cnt = N.indptr[rows + 1] - N.indptr[rows]
            rows, cnt = rows[cnt > 0], cnt[cnt > 0]
            if len(rows) == 0:
                continue
            ins = N.indices[np.repeat(N.indptr[rows], cnt) + ragged_arange(cnt)]
            v = np.where(crit[ins], rnd[ins], lo_f[ins] + 1)
            lo_f[rows] = np.maximum.reduceat(v, np.cumsum(cnt) - cnt)
        bad = filler & (lo_f > hi_leg)
        if not bad.any():
            break
        crit[bad] = True
    filler = ~crit
    # 3. forward over slots
    fe = filler[dst] & filler[src]
    pend = np.bincount(dst[fe], minlength=K)
    del fe
    ce = crit[src] & filler[dst]
    lo_leg = np.zeros(K, dtype=np.int64)
    np.maximum.at(lo_leg, dst[ce], rnd[src[ce]])
    lo_m = lo_leg.copy()
    np.maximum.at(lo_m, dst[ce], rnd[src[ce]] + 1)
    del ce
    ts = np.full(K, -1, dtype=np.int64)
    lane_of = lay.lane[pi]
    left = int(filler.sum())
    t, over = 0, 0
    while left > 0:
        idx = np.flatnonzero(filler & (ts < 0) & (pend == 0) & (lo_leg <= t))
        forced = idx[hi_leg[idx] <= t]
        pref = idx[(hi_leg[idx] > t) & (lo_m[idx] <= t)]
        capl = cap[:, t].copy() if t < D else np.full(lay.n_lanes, np.inf)
        capl -= np.bincount(lane_of[forced], minlength=lay.n_lanes)
        over += int(np.maximum(0, -capl).sum()) if t < D else 0
        if len(pref):
            ln = lane_of[pref]
            o2 = np.lexsort((hi_m[pref], ln))
            ln_s = ln[o2]
            c = np.bincount(ln_s, minlength=lay.n_lanes)
            rank = ragged_arange(c[c > 0])
            take = pref[o2][rank < capl[ln_s]]
        else:
            take = idx[:0]
        place = np.concatenate([forced, take])
        ts[place] = t
        left -= len(place)
        if len(place):
            cnt = NT.indptr[place + 1] - NT.indptr[place]
            cons = NT.indices[np.repeat(NT.indptr[place], cnt) + ragged_arange(cnt)]
            cons = cons[filler[cons]]
            np.subtract.at(pend, cons, 1)
            np.maximum.at(lo_leg, cons, t + 1)
            np.maximum.at(lo_m, cons, t + margin)
        t += 1
        assert t < 50 * D + 1000, "fill: no progress"
    g = np.where(crit, 2 * rnd, 2 * ts + 1)
    return g, dict(crit=int(crit.sum()), fillers=int(filler.sum()), slots=int(ts.max()) + 1,
                   crit_only_T=int(Tc), forced_over_capacity=over)


def schedule(N, NT, height, lay, spec):
    """spec = kind[:args][@base[:args]]: split / flat / fill re-time the rows of a base class map (default tail)."""
    spec, _, base = spec.partition("@")
    kind, _, arg = spec.partition(":")
    parts = arg.split(":") if arg else []
    info = {}
    if kind == "levels":
        pi = cyclic_classes(N.shape[0], lay)
        return pi, 2 * height, height.copy(), {}, None
    if kind == "file":                        # file:<schedule.npz>: the class map of a saved schedule (dld_place.py, ...)
        pi = np.load(arg)["pi"].astype(np.int64)
        assert len(pi) == N.shape[0], f"{arg}: K {len(pi)} != {N.shape[0]}"
        r = rounds_for(N, pi, height, "round")
        return pi, 2 * r, r, dict(file=arg), None
    if kind == "filer":                       # filer:<schedule.npz>: its class map AND its rounds (a schedule whose
        d = np.load(arg)                      # rows are not all in their earliest round: fused_gate --fused-rounds seq)
        pi, r = d["pi"].astype(np.int64), d["rnd"].astype(np.int64)
        assert len(pi) == N.shape[0], f"{arg}: K {len(pi)} != {N.shape[0]}"
        assert (r >= rounds_for(N, pi, height, "round")).all(), f"{arg}: a row before its earliest round"
        return pi, 2 * r, r, dict(file=arg), None
    if kind == "cyclic":
        pi = cyclic_classes(N.shape[0], lay)
        r = rounds_for(N, pi, height, "round")
        return pi, 2 * r, r, {}, None
    if kind == "center":
        thin = float(parts[0]) if parts else 256
        target = float(parts[1]) if len(parts) > 1 else 32
        wmin = int(parts[2]) if len(parts) > 2 else 64
        pi, info = center_classes(N, height, lay, thin, target, wmin)
        r = rounds_for(N, pi, height, "round")
        return pi, 2 * r, r, info, None
    if kind == "grow":
        rows_pc = float(parts[0]) if parts else 64
        cap = int(parts[1]) if len(parts) > 1 else None
        pi0, info = (schedule(N, NT, height, lay, base)[0], {}) if base else (None, {})
        pi, i2 = tail_classes(N, height, lay, tail_level=grow_level(height, lay, rows_pc), tail_cap=cap, pi0=pi0)
        info = dict(info, **i2)
        r = rounds_for(N, pi, height, "round")
        return pi, 2 * r, r, info, None
    if kind == "tail":
        pi, info = tail_classes(N, height, lay)
        r = rounds_for(N, pi, height, "round")
        return pi, 2 * r, r, info, None
    if kind in ("split", "flat", "fill"):
        pi, _, r, info, _ = schedule(N, NT, height, lay, base or "tail")
        info = dict(info)
        if kind == "fill":
            s_min = int(parts[0]) if parts else 1
            fch = int(parts[1]) if len(parts) > 1 else 512
            margin = int(parts[2]) if len(parts) > 2 else 2
            safety = float(parts[3]) if len(parts) > 3 else 0.8
            select = parts[4] if len(parts) > 4 else "slack"
            g, i2 = fill_schedule(N, NT, height, lay, pi, r, s_min, fch, margin, safety, select)
            info.update(i2)
            return pi, _pin_sources(N, g), r, info, fch
        if kind == "split":
            s_min = int(parts[0]) if parts else 2
            fch = int(parts[1]) if len(parts) > 1 else 512
            mode = parts[2] if len(parts) > 2 else "s"
            margin = int(parts[3]) if len(parts) > 3 else 2
            g, i2 = retime(N, NT, pi, r, height, s_min, mode, margin=margin)
            info.update(i2)
            return pi, _pin_sources(N, g), r, info, fch
        mode = parts[0] if parts else "s"
        g, i2 = retime(N, NT, pi, r, height, 0, mode, flat=True)
        info.update(i2)
        g = _pin_sources(N, g)
        return pi, g, g // 2, info, None
    raise ValueError(spec)


def _pin_sources(N, g):
    """Rows without inputs (GRG samples, the only rows with b) go to group 0: legal (no inputs), and required by the
    planner's --b-sources (x H2D homes only round-0 chunks)."""
    g = g.copy()
    g[np.diff(N.indptr) == 0] = 0
    return g


# ------------------------------------------------------------------------------------------------
# pieces, dependencies, memory
# ------------------------------------------------------------------------------------------------
class Pieces:
    pass


AUX_PATH = True    # the auxiliary-column layout charges the kernel's real reduce path (aux_reduce_latency)
# what the square's linear rule (h_red per column) leaves out on average over a segment of 27, and the fitted constants
# therefore hold: a value rides its segment chain through (d - 1) mod G compute engines, not routers, and passes one
# leader per started segment
SEG_MEAN = (H_HOP - H_ROUTER) * 13.0 + H_HOP / 2.0


def aux_reduce_latency(lay, u, v):
    """Row-reduce latency of the auxiliary-column kernel (aux_geom.py), cycles, for a value applied on PE(X(u), v)
    until the diagonal of lane v has it. The path is not the straight line of the square kernel:
        class PE x  -> along its segment chain AWAY from the join R, through the compute engine of every class PE on
                       the way (H_HOP each; the diagonal's router passes the chain), into the auxiliary PE at the far
                       end of the segment
        that aux PE -> the auxiliary chain back towards R: past the routers of the class PEs (H_ROUTER per column) and
                       through the join of every auxiliary PE on the way and of R (H_HOP each)
        R -> D      -> |x_R - x_D| routers and the diagonal's receive
    A source next to the diagonal therefore pays up to a segment of chain hops plus the segment twice at router speed,
    where the square pays a few hops. SEG_MEAN (the part of the square's own chain the fitted constants hold) is taken
    off so that the two layouts are on one scale."""
    e = lay.aux_cols
    x = lay.gamma[u]
    xd = lay.gamma[v]
    sd = np.searchsorted(e, xd, side="right") - 1
    r = np.where(xd - e[sd] <= e[sd + 1] - xd, sd, sd + 1)
    xr = e[r]
    s_ = np.searchsorted(e, x, side="right") - 1
    a, b = e[s_], e[s_ + 1]
    west = x < xr
    skip = np.where(west, (a < xd) & (xd < x), (x < xd) & (xd < b)).astype(np.int64)
    ce_chain = np.where(west, x - a, b - x) - skip
    router_l = np.where(west, xr - a, b - xr)
    ce_l = np.where(west, r - s_, s_ + 1 - r)
    lat = H_HOP * (ce_chain + ce_l + 1) + H_ROUTER * (skip + router_l + np.abs(xr - xd)) - SEG_MEAN
    return np.where(u == v, 0.0, np.maximum(lat, 0.0))


SQ_PATH = False    # True: the square layout charges its real reduce path too (square_reduce_latency); an experiment


def square_reduce_latency(lay, u, v):
    """Row-reduce latency of the square kernel's two-phase reduce (layout.csl), cycles, for a value applied d =
    |class distance| columns from the diagonal: q = (d - 1) mod G compute engines along its segment chain to the
    segment leader (the leaders sit at d = 1 mod G), then the leader chain: d - q routers and one engine per leader
    passed, then the diagonal's join. SEG_MEAN is taken off as in aux_reduce_latency, so that the constants fitted
    with the linear rule (h_red per column) stay on the same scale."""
    d = np.abs(lay.gamma[u] - lay.gamma[v])
    G = lay.G
    q = np.where(d > 0, (d - 1) % G, 0)
    dl = d - q
    lat = H_HOP * (q + np.where(d > 0, (dl - 1) // G + 1, 0)) + H_ROUTER * dl - SEG_MEAN
    return np.where(d == 0, 0.0, np.maximum(lat, 0.0))


def build_pieces(N, dst, src, pi, g, lay, CHUNK, fchunk=None):
    """Rows of one (class, group) in index order, cut at CHUNK (odd groups = fillers: fchunk). Pieces are numbered by
    (class, group, t), so inside a class a larger id is later in the multicast order."""
    K = len(pi)
    P = Pieces()
    order = np.lexsort((np.arange(K), g, pi))
    gk = pi[order].astype(np.int64) * (int(g.max()) + 1) + g[order]
    starts = np.flatnonzero(np.r_[True, gk[1:] != gk[:-1]])
    sizes = np.diff(np.r_[starts, K])
    pos = np.arange(K, dtype=np.int64) - np.repeat(starts, sizes)
    gg = g[order]
    lim = np.full(K, CHUNK, dtype=np.int64)
    if fchunk:
        lim[gg % 2 == 1] = fchunk
    t = pos // lim
    # piece id = rank of (group-start index, t)
    pk = np.repeat(np.arange(len(starts)), sizes) * (K + 1) + t
    upk, pid_sorted = np.unique(pk, return_inverse=True)
    piece = np.empty(K, dtype=np.int32)
    piece[order] = pid_sorted
    del pk, pid_sorted, gk, pos, t, lim, gg
    nP = len(upk)
    P.n = nP
    first = np.full(nP, K, dtype=np.int64)
    np.minimum.at(first, piece[order], np.arange(K))
    rows0 = order[first]
    del order
    P.cls = pi[rows0]
    P.grp = g[rows0]
    P.rows = np.bincount(piece, minlength=nP)
    P.lane = lay.lane[P.cls]
    P.piece_of_row = piece
    # edges: local (same piece) vs dependencies
    pd, ps = piece[dst], piece[src]
    loc = pd == ps
    P.loc = np.bincount(pd[loc], minlength=nP)
    P.n_local = int(loc.sum())
    nl = ~loc
    del loc
    pd, ps = pd[nl], ps[nl]
    del nl
    # @map apply on PE (γ_u, ρ_v): every nonzero of column chunk Q landing on a row of lane λ_v
    akey, acnt = np.unique(ps.astype(np.int64) * lay.n_lanes + P.lane[pd], return_counts=True)
    # last needed piece of each feeding class: max piece id per (consumer piece, source class)
    comp = (pd.astype(np.int64) * lay.n_classes + P.cls[ps]) * np.int64(nP) + ps
    del pd, ps
    comp.sort()
    key = comp // nP
    last = np.ones(len(comp), dtype=bool)
    np.not_equal(key[1:], key[:-1], out=last[:-1])
    del key
    sel = comp[last]
    del comp, last
    dep_p = (sel // nP) // lay.n_classes
    P.dep_q = (sel % nP).astype(np.int32)
    del sel
    P.dep_ptr = np.searchsorted(dep_p, np.arange(nP + 1))
    u, v = P.cls[P.dep_q], P.cls[dep_p]
    if AUX_PATH and getattr(lay, "aux_cols", None) is not None:
        red = aux_reduce_latency(lay, u, v)
    elif SQ_PATH and lay.name.startswith("square"):
        red = square_reduce_latency(lay, u, v)
    else:
        red = lay.h_red * np.abs(lay.gamma[u] - lay.gamma[v])
    P.dep_lat = (lay.h_mc * np.abs(lay.rho[u] - lay.rho[v]) + red).astype(np.float32)
    k = P.dep_q.astype(np.int64) * lay.n_lanes + P.lane[dep_p]
    ix = np.searchsorted(akey, k)
    assert (akey[ix] == k).all()
    P.dep_app = acnt[ix].astype(np.float32)
    del akey, acnt, k, ix, u, v
    # processing order: group, then class, then piece id; check it is topological
    P.order = np.lexsort((np.arange(nP), P.cls, P.grp))
    rank = np.empty(nP, dtype=np.int64)
    rank[P.order] = np.arange(nP)
    assert (rank[P.dep_q] < rank[dep_p]).all(), "schedule is not legal (a dependency is not earlier)"
    return P


def memory(N, dst, src, pi, P, lay, CHUNK, valued=False, colbuf=2, packnz=True, rp16=False):
    """Per-PE bytes as dld_plan.bytes_per_pe (+ second column buffer and the FIFO, which bytes_per_pe omits)."""
    pd, ps = P.piece_of_row[dst], P.piece_of_row[src]
    nl = pd != ps
    pe = lay.gamma[pi[src[nl]]] * lay.R + lay.rho[pi[dst[nl]]]
    nnz = np.bincount(pe, minlength=lay.pes)
    slots = np.unique(pe * np.int64(N.shape[0]) + dst[nl]) // N.shape[0]
    ns = np.bincount(slots, minlength=lay.pes)
    ch_lane = np.bincount(P.lane, minlength=lay.n_lanes)              # row chunks a PE row streams
    ch_col = np.bincount(lay.gamma[P.cls], minlength=lay.C)           # column chunks a PE column receives
    MAX_CH = int(max(ch_lane.max(), ch_col.max()))
    NR = int(P.grp.max()) + 1
    root_pe = lay.gamma[P.cls] * lay.R + lay.rho[P.cls]
    MAX_LOC = int(np.bincount(root_pe, weights=P.loc, minlength=lay.pes).max())
    mx_nnz, mx_slot = int(nnz.max()), int(ns.max())
    b = (1 if packnz else 2) * mx_nnz * 4 + (mx_nnz * 4 if valued else 0)
    b += 3 * (MAX_CH + 1) * 4 + (6 if rp16 else 8) * mx_slot + 3 * MAX_CH * 4 + 2 * NR * 4     # rp16: red_pos in 16 bits
    b += (1 + 2 * 4 + MAX_CH + 1) * 4                                  # balanced homes: x 1, y 4 words
    b += MAX_LOC * 4 * (2 if valued else 1)
    b += (2 + colbuf) * CHUNK * 4 + 128 + 3 * (2 + 64) * 4
    return dict(max_nnz=mx_nnz, mean_nnz=float(nnz.mean()), max_slots=mx_slot, MAX_CH=MAX_CH, MAX_LOC=MAX_LOC,
                bytes=int(b), table_bytes=int(b - (2 + colbuf) * CHUNK * 4 - 128))


# ------------------------------------------------------------------------------------------------
# event model
# ------------------------------------------------------------------------------------------------
C_MAP = 18.08     # @map cycles per nonzero (opbench: 16.08 on SDK 1.4.0, 18.08 on 2.10); set from --c1 in main


def occupancy(P, lay, dst, src, a_fix=257.0, multi=False):
    """Apply work that competes with a row piece, in cycles, per piece (for simulate(occ=)).

    While lane v streams a piece of round r, the class PEs of PE row v also apply the column pieces of round r as
    they arrive. A class PE runs two streams (its row, its column) beside that apply, so its time per row piece is
    two streams + the apply of one column piece; the lane moves at the pace of its slowest PE. The table gives, for
    every piece p, C_MAP * a + a_fix with a = the largest number of nonzeros that one column piece of the same round
    puts on one PE of p's PE row (CS-3 event log: an apply costs 16.4 cycles per nonzero + 257).
    Local edges (source and row in one piece) are not applies.
    multi: charge only the pieces of a (PE row, round) that has more than one piece. A single piece waits for its
    inputs once, and that wait is already the dependency's apply term; the occupancy is about the pieces that follow
    each other on a lane while column pieces keep arriving."""
    piece = P.piece_of_row
    pd, ps = piece[dst], piece[src]
    nl = pd != ps
    nL = lay.n_lanes
    cnt = np.bincount(ps[nl].astype(np.int64) * nL + P.lane[pd[nl]], minlength=P.n * nL).reshape(P.n, nL)
    rq = (P.grp // 2).astype(np.int64)
    amax = np.zeros((int(rq.max()) + 1, nL), dtype=cnt.dtype)
    np.maximum.at(amax, rq, cnt)
    a = amax[rq, P.lane]
    occ = np.where(a > 0, C_MAP * a + a_fix, 0.0)
    if multi:
        per = np.bincount(rq * nL + P.lane, minlength=(int(rq.max()) + 1) * nL)
        occ = np.where(per[rq * nL + P.lane] > 1, occ, 0.0)
    return occ


LAUNCH_SKEW = 0.0  # cycles per PE row by which the launch reaches a PE row later than the row below it (CS-3: ~7.6)
# The launch stagger as measured (run_dld_test.py prints LAUNCH_STAGGER from every run), (a, b): the launch reaches
# PE (x, y) at a x + b (rows - 1 - y): a cycles later per PE column to the east, b per PE row up. When set it replaces
# LAUNCH_SKEW (which put the whole stagger across rows; the aligned-start runs showed that most of it
# is along the row). See simulate().
LAUNCH_STAGGER = None
ROUND0_TRANSIT = True   # with a stagger: charge the first piece of a lane the reduce's transit from its farther end
# CS-3. Measured to 0.01: launch per column + round-0 transit per column + launch per row = 7.21 cycles
# (seven runs). The split is known less well: launch per PE row 2.2 (a row wait of 2.13 left 0.05); launch per PE
# column 2.1 to 2.9 (2.1 from a square build that over-waited, 2.3 / 2.6 / 2.9 from what three turned builds had left
# after a wait of 2.56); the transit is the rest, 2.2 to 3.0, and h_red = 2.52 is inside that. The value below is the
# one the aligned builds were made with (--align 2.55,2.14).
CS3_STAGGER = (2.55, 2.15)
BC_BUSY = None     # cycles per row of a multicast that shares its root with the next piece's reduce (CS-3: ~3.16);
#                    None: every multicast takes c_out per row and multicasts of one class do not queue (the old model)


def simulate(P, lay, L0, o, c1, c_loc=20.0, c_out=1.1, t0=0.0, want_rounds=False, cs=1.0, want_times=False,
             skew=None, bc_busy=-1.0, occ=None):
    """cs scales the lane rate (c1 from opbench is the raw stream rate; the per-row part of pack and task overhead
    rides on it, the fixed part is o).

    skew (default LAUNCH_SKEW), a number: the first form of the start term, kept because the constants in use were
    fitted with it. Lane l is free from skew * (rows - 1 - l). It was read off the event logs as "the launch reaches
    every PE row 7.6 cycles after the row below it"; builds that waited before starting showed that this is not what
    happens (see LAUNCH_STAGGER and below): the 7.2 cycles per PE are launch along the row, launch across the rows
    and the round-0 transit of the reduce together. As a start term for a HOST-LAUNCHED solve it has nearly the same
    effect on a lane, which is why it fits; it says nothing right about an aligned start or a turned layout. Pass a
    tuple (a, b), or set LAUNCH_STAGGER, for the form that does.

    bc_busy (default BC_BUSY): the multicast of a piece. The root sends piece p down its column after the reduce of
    p, one multicast at a time. Alone it runs at c_out per row. When the next piece of the same class and round is
    reduced meanwhile, the root's three streams share its compute engine and the multicast takes bc_busy per row
    (event log of the chr10 placement, root (377, 377): 3.1 to 3.4k cycles per 1,024-row piece in the fat rounds,
    1.9 to 2.1k for the last piece of a round).

    occ (from occupancy(), default None = the old model): apply work as occupancy. A piece of n rows then takes
        2 streams * n + o + max((load - 2) streams * n, occ[p])
    instead of load streams * n + o: the PE with the extra streams (a segment leader or the diagonal of the square
    kernel, load 3) and the class PE with the heaviest apply of the round both set the pace, whichever is slower.
    With load 2 (the auxiliary-column kernel) only the apply is left. No new constant."""
    c_lane = c1 * lay.load * cs
    c_two = c1 * 2.0 * cs
    c_extra = c1 * max(lay.load - 2.0, 0.0) * cs
    avail = np.zeros(P.n)
    skew = LAUNCH_SKEW if skew is None else skew
    bc_busy = BC_BUSY if bc_busy == -1.0 else bc_busy
    # stagger (a, b), from the argument (a tuple as skew) or LAUNCH_STAGGER: the launch reaches PE (x, y) at
    # a x + b (rows - 1 - y). A lane streams through all its PEs, so its first piece waits for the last of them to
    # start: the east end of PE row l, at a (columns - 1) + b (rows - 1 - l). The chip reports max over PEs of
    # (finish - own launch): the PEs of class column x finish with the last piece of class x and started at a x or
    # later (the earliest in the last PE row), so the reported time is max over pieces of avail - a x(class).
    # In the layout turned by 90 degrees (lay.turned: lanes along N-S, gamma = PE row of the class) a lane is a PE
    # column: its last PE to start is its top one, at a l + b (lane length - 1), and the PEs that take class u's
    # pieces sit in PE row gamma_u and started at b (lane length - 1 - gamma_u) or later.
    stag = skew if isinstance(skew, (tuple, list)) else LAUNCH_STAGGER
    off = None
    if stag is not None:
        sa, sb = float(stag[0]), float(stag[1])
        ln_i = np.arange(lay.n_lanes, dtype=np.float64)
        # Round 0 also has a transit that the later rounds do not: every PE of the lane starts its stream at its own
        # launch, and the root has the piece when the stream of the end that started last has travelled to it, at
        # the reduce's transit per position (lay.h_red: router + one join per segment; measured 2.2 to 3.0). (Later pieces of a lane ride a pipeline that is already
        # full, and a dependency's own way along the row is in its latency.) This is in the solve with or without a
        # launch stagger; with (0, 0) it is h_red * (distance from the root to the farther end).
        gl = np.zeros(lay.n_lanes)
        gl[lay.lane] = lay.gamma                                   # position of the lane's root along the lane
        tr = lay.h_red if ROUND0_TRANSIT else 0.0
        if getattr(lay, "turned", False):
            lane_free = t0 + sa * ln_i + np.maximum(sb * (lay.C - 1) + tr * gl, tr * (lay.C - 1 - gl))
            off = sb * (lay.C - 1 - lay.gamma.astype(np.float64))
        else:
            lane_free = t0 + sb * (lay.R - 1 - ln_i) + np.maximum(sa * (lay.C - 1) + tr * (lay.C - 1 - gl), tr * gl)
            off = sa * lay.gamma.astype(np.float64)
    else:
        lane_free = t0 + skew * (lay.R - 1 - np.arange(lay.n_lanes, dtype=np.float64))
    ptr, dq = P.dep_ptr, P.dep_q
    dlat = P.dep_lat + C_MAP * P.dep_app
    lane, rows, loc = P.lane, P.rows, P.loc
    order, cls, grp = P.order, P.cls, P.grp
    n = len(order)
    bc_free = np.zeros(lay.n_classes)
    if want_times:
        start = np.zeros(P.n)
        fin = np.zeros(P.n)
    nxt, nxt_ready = -1, 0.0
    for k in range(n):
        p = order[k]
        if p == nxt:
            ready = nxt_ready
        else:
            a, b = ptr[p], ptr[p + 1]
            ready = (avail[dq[a:b]] + dlat[a:b]).max() + L0 if b > a else t0
        ln = lane[p]
        st = ready if ready > lane_free[ln] else lane_free[ln]
        if occ is None:
            done = st + c_lane * rows[p] + o
        else:
            ex = c_extra * rows[p]
            done = st + c_two * rows[p] + o + (ex if ex > occ[p] else occ[p])
        lane_free[ln] = done
        if bc_busy is None:
            avail[p] = done + c_loc * loc[p] + c_out * rows[p]
        else:
            c = cls[p]
            t = done + c_loc * loc[p]
            if bc_free[c] > t:
                t = bc_free[c]
            rate = c_out
            if k + 1 < n:
                q = order[k + 1]
                if cls[q] == c and grp[q] == grp[p]:
                    a, b = ptr[q], ptr[q + 1]
                    nxt, nxt_ready = q, ((avail[dq[a:b]] + dlat[a:b]).max() + L0 if b > a else t0)
                    if max(nxt_ready, done) < t + c_out * rows[p]:
                        rate = bc_busy                      # the next reduce starts before this multicast could end
            avail[p] = t + rate * rows[p]
            bc_free[c] = avail[p]
        if want_times:
            start[p] = st
            fin[p] = done
    T = float(avail.max()) if off is None else float((avail - off[cls]).max())
    if want_times == "avail":
        return T, start, fin, avail
    if want_times:
        return T, start, fin
    if not want_rounds:
        return T
    rg = P.grp // 2
    per = np.zeros(int(rg.max()) + 1)
    np.maximum.at(per, rg, avail)
    return T, np.maximum.accumulate(per)


def critical_path_share(P, lay, L0, o, c1, c_loc=20.0, c_out=1.1, cs=1.0):
    """Walk the binding constraint back from the last piece: how much of T is latency (dependency hops) vs lane work."""
    c_lane = c1 * lay.load * cs
    avail = np.zeros(P.n)
    lane_free = np.zeros(lay.n_lanes)
    prev_lane = np.full(lay.n_lanes, -1)
    why = np.zeros(P.n, dtype=np.int64)          # >= 0: dep piece that bound; -2: lane; -1: none
    ptr, dq = P.dep_ptr, P.dep_q
    dlat = P.dep_lat + C_MAP * P.dep_app
    for p in P.order:
        a, b = ptr[p], ptr[p + 1]
        ready, arg = 0.0, -1
        if b > a:
            v = avail[dq[a:b]] + dlat[a:b]
            k = int(np.argmax(v))
            ready, arg = v[k] + L0, int(dq[a + k])
        ln = P.lane[p]
        if lane_free[ln] > ready:
            why[p] = -2 - prev_lane[ln]          # encode lane predecessor
            st = lane_free[ln]
        else:
            why[p] = arg
            st = ready
        done = st + c_lane * P.rows[p] + o
        lane_free[ln] = done
        prev_lane[ln] = p
        avail[p] = done + c_loc * P.loc[p] + c_out * P.rows[p]
    p = int(np.argmax(avail))
    hops = lanes = 0
    while p >= 0:
        w = why[p]
        if w >= 0:
            hops += 1
            p = int(w)
        elif w <= -2:
            lanes += 1
            p = int(-w - 2)
        else:
            break
    return dict(dep_hops=hops, lane_steps=lanes)


# ------------------------------------------------------------------------------------------------
# hardware calibration data (cycles_max on the CS-3, S = 755, CHUNK 1024)
# ------------------------------------------------------------------------------------------------
HW = {
    # r2 kernel, SDK 1.4.0, unreduced real chr21 (6,088,637 rows)
    "r2_cyclic": 188_387, "r2_tail": 158_742,
    # r3 k3 kernel + I/O tables, SDK 1.4.0
    "r3_alias_140": 134_605, "r3_fill8_140": 114_823,
    # r3 k3, SDK 2.10
    "r3_fill8_210": 108_761,
}
HW_CRIT = {   # crit cum on the bottleneck PE, per round
    "r3_fill8_210": [9778, 25308, 33573, 42582, 46986, 54547, 57411, 64372, 67096, 74031, 76334, 82880, 84167, 91285,
                     92981, 99403, 100341, 100404, 100467, 100530, 108686],
    "r3_fill8_140": [8991, 25145, 34016, 46432, 51982, 61622, 64408, 71547, 74230, 80827, 83057, 89574, 90675, 97994,
                     99422, 105825, 106604, 106660, 106716, 106773, 114754],
    "r2_tail": [10845, 29627, 42889, 58546, 68462, 78075, 83664, 90519, 96170, 100961, 106093, 110801, 115808, 119609,
                124996, 129373, 133706, 136972, 141038, 145839, 146683, 146738, 146794, 146849, 146904, 146960, 158672],
}
C1 = {"r2": 3.17 / 3, "r3_140": 3.16 / 3, "r3_210": 3.10 / 3}   # opbench: 3 concurrent streams on a leader
# The placer's event-model constants per SDK build (dld_place.py --consts; fits in dld_place.py).
# sdk210 is the default of every tool (SDK 2.10 only).
PLACER_CONSTS = {"sdk210": dict(c1="r3_210", c_map=18.08, L0=70.0, o=625.5, cs=1.3897),
                 "sdk14": dict(c1="r3_140", c_map=16.08, L0=1.1, o=883.4, cs=1.2900)}


def fit(runs, c1, x0s=((300, 600, 1.0), (1000, 200, 1.4), (100, 1200, 0.9))):
    """Nelder-Mead on (L0, o, cs) over runs = [(P, lay, HW key)]: sum of |T / HW - 1| plus half the mean relative error
    of each run's per-round cumulative profile (bottleneck-PE stamps) where one is recorded."""
    from scipy.optimize import minimize

    def err(x):
        L0, o, cs = max(0.0, x[0]), max(0.0, x[1]), max(0.3, x[2])
        e = 0.0
        for P, lay, key in runs:
            T, cum = simulate(P, lay, L0, o, c1, want_rounds=True, cs=cs)
            e += abs(T / HW[key] - 1)
            prof = np.asarray(HW_CRIT.get(key, []), dtype=float)
            if len(prof) == len(cum):
                e += 0.5 * float(np.mean(np.abs(cum - prof))) / HW[key]
        return e

    best = None
    for x0 in x0s:
        r = minimize(err, np.asarray(x0, dtype=float), method="Nelder-Mead",
                     options=dict(xatol=10, fatol=1e-4, maxiter=300))
        if best is None or r.fun < best.fun:
            best = r
    L0, o, cs = max(0.0, best.x[0]), max(0.0, best.x[1]), max(0.3, best.x[2])
    return best.fun, L0, o, cs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", required=True)
    ap.add_argument("--cutoffs", required=True)
    ap.add_argument("--contract", action="store_true", help="remove one-input rows first (r3 'aliases')")
    ap.add_argument("--layouts", default="square:755")
    ap.add_argument("--scheds", default="levels,tail")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--L0", type=float, default=None)
    ap.add_argument("--o", type=float, default=None)
    ap.add_argument("--c1", default="r3_210", help="opbench rate key: r2, r3_140, r3_210")
    ap.add_argument("--memory", action="store_true")
    ap.add_argument("--rounds", action="store_true", help="print per-round model completion times")
    ap.add_argument("--crit", action="store_true", help="critical path: dependency hops vs lane steps")
    ap.add_argument("--fit", default=None, help="HW keys k1,k2,..: fit L0, o, cs jointly on the first layout x the first "
                    "len(keys) schedules, then predict the rest")
    ap.add_argument("--cs", type=float, default=1.0, help="lane-rate scale (fitted with --fit)")
    ap.add_argument("--hw", default=None, help="sched=HWkey,... : print model / hardware for these schedules")
    ap.add_argument("--write-schedule", default=None, help="dir: save (pi, rnd) per row for each square-layout schedule, "
                    "for compile_dld.py --schedule")
    args = ap.parse_args()

    N, height = load(args.file, args.cutoffs, args.contract)
    dst, src = edges(N)
    NT = N.T.tocsr()
    log(f"matrix {args.file}: {N.shape[0]:,} rows, {N.nnz:,} edges, {int(height.max()) + 1} levels")
    c1 = C1[args.c1]
    global C_MAP
    C_MAP = 18.08 if args.c1 == "r3_210" else 16.08
    L0 = args.L0 if args.L0 is not None else 1000.0
    o = args.o if args.o is not None else 800.0
    cs = args.cs
    layouts = args.layouts.split(",")
    scheds = args.scheds.split(",")
    cache = {}
    if args.fit:
        keys = args.fit.split(",")
        lay = make_layout(layouts[0])
        runs = []
        for ss, key in zip(scheds, keys):
            pi, g, r, info, fch = schedule(N, NT, height, lay, ss)
            P = build_pieces(N, dst, src, pi, g, lay, args.chunk, fch)
            cache[(layouts[0], ss)] = (pi, g, r, info, fch, P)
            runs.append((P, lay, key))
        e, L0, o, cs = fit(runs, c1)
        print(f"  FIT {args.fit} on {layouts[0]} {scheds[:len(keys)]}: L0 {L0:.0f}, o {o:.0f}, cs {cs:.3f} "
              f"(c_lane {c1 * lay.load * cs:.2f} cycles/row on a square lane), objective {e:.4f}", flush=True)
    CTX.update(dst=dst, src=src, chunk=args.chunk, L0=L0, o=o, cs=cs, c1=c1)
    hw = dict(x.split("=") for x in args.hw.split(",")) if args.hw else {}
    for ls in layouts:
        lay = make_layout(ls)
        log(str(lay))
        for ss in scheds:
            if (ls, ss) in cache:
                pi, g, r, info, fch, P = cache.pop((ls, ss))
            else:
                pi, g, r, info, fch = schedule(N, NT, height, lay, ss)
                P = build_pieces(N, dst, src, pi, g, lay, args.chunk, fch)
            if args.write_schedule and lay.name.startswith("square"):
                # groups -> dense rounds (monotone, so still legal); the DLD planner (dld_plan.plan_dld) takes (π, rnd)
                _, rr = np.unique(g, return_inverse=True)
                rr = rr.astype(np.int32)
                ok = (rr[dst] >= rr[src] + (pi[dst] != pi[src])).all()
                assert ok, f"{ss}: written schedule violates r(i) >= r(j) + [π(j) != π(i)]"
                os.makedirs(args.write_schedule, exist_ok=True)
                fn = os.path.join(args.write_schedule, ss.replace(":", "_").replace("@", "-at-") + ".npz")
                np.savez(fn, pi=pi.astype(np.int32), rnd=rr, spec=ss, layout=ls, K=len(pi), matrix=args.file,
                         contract=args.contract)
                log(f"  wrote {fn} ({int(rr.max()) + 1} rounds)")
            res = simulate(P, lay, L0, o, c1, want_rounds=args.rounds, cs=cs)
            T = res[0] if args.rounds else res
            rpc = np.bincount(pi * (int(r.max()) + 1) + r).max()
            line = (f"  {ss:30s} rounds {int(r.max()) + 1:3d} groups {len(np.unique(g)):3d} pieces {P.n:7,} "
                    f"local {P.n_local:9,} max rows/(class,round) {rpc:6,}  model T {T:10,.0f}")
            if ss in hw and ls == layouts[0]:
                line += f"  HW {HW[hw[ss]]:,} (model/HW {T / HW[hw[ss]]:.3f})"
            if args.memory:
                m = memory(N, dst, src, pi, P, lay, args.chunk)
                line += (f"  bytes/PE {m['bytes']:,} tables {m['table_bytes']:,} (nnz max {m['max_nnz']} mean "
                         f"{m['mean_nnz']:.0f}, slots {m['max_slots']}, CH {m['MAX_CH']}, loc {m['MAX_LOC']})")
            print(line, flush=True)
            if info:
                print(f"      {info}")
            if args.rounds:
                print("      per-round completion: " + " ".join(f"{x:,.0f}" for x in res[1]))
            if args.crit:
                print(f"      critical path: {critical_path_share(P, lay, L0, o, c1, cs=cs)}")
            del P


if __name__ == "__main__":
    main()
