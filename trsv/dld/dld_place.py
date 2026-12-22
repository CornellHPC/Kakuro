#!/usr/bin/env python3
"""
dld_place.py — communication-aware class placement for the DLD solver (host only, no SDK, no kernel change).

The kernel fixes the data movement: the finished value of row j is broadcast down PE column π(j), a nonzero N[i, j] sits
on PE (π(j), π(i)), and row i is reduced along PE row π(i) to the diagonal PE (π(i), π(i)). So the only freedom is the
class map π (and the round of each row), and every edge j -> i costs, in the chip-validated event model
(sched_study.simulate):
    fixed L0  +  4.59 cycles x |π(i) - π(j)|  +  c_map x (nonzeros of j's piece on PE (π(j), π(i)))
(c_map = the @map rate: 18.08 with the default SDK 2.10 constants, 16.08 with --consts sdk14)
A row's piece waits for the LATEST of these over all rows in the piece. Rows of level l wait for level l-1, so the
edges between consecutive levels ("critical" edges) set the time; edges from much earlier levels have slack.

Placement = put the two ends of every critical edge close together on the line of classes (a graph bandwidth problem
on the critical sub-graph, NP-hard in general), but not on the same PE (the @map apply is serial per PE), with every
class holding the same share of every level (so the row reduce stays balanced) and bounded nonzeros per PE (memory).

Algorithm (all vectorized; chr21 fill 8, 4.46 M rows / 95.5 M edges, runs in about a minute plus the model):
  1. critical graph: internal edges with level gap 1 (sources carry b and are available at t = 0).
  2. order: reverse Cuthill-McKee on the critical graph (the standard bandwidth heuristic) -> one position per row.
  3. base class per row: each LEVEL is mapped to the classes by rank along the order (balanced per class and level).
  4. sweeps (Gauss-Seidel, level by level, up then down): each row moves to the midrange of its critical neighbours'
     classes (the point that minimizes its longest critical edge), then the level is legalized: at most cap rows per
     class, moving rows as little as possible (legalize(): exact for the max displacement up to rounding).
  5. spread: every row is shifted by a hashed jitter inside a window w_l ~ lam * 1.87 * sqrt(E_l), E_l = critical
     edges per class of level l: the minimum of  4.59 w  +  c_map E / w  (distance against apply). No critical edge
     stays inside one class, so rounds = levels and nothing is solved locally (the regime the model was checked in).
  6. rows without critical edges (level-1 rows nobody at level 2 reads, ...) fill the classes evenly.
  7. lam, the capacity slack and the number of sweeps are chosen by the event model; the result is kept only if it
     beats the reference schedules by more than the model's error (dld_autoplan's rule).

Output: --out schedule.npz (pi, rnd) for compile_dld.py --schedule, same format as sched_study.py --write-schedule.

  python3 dld_place.py --file ../../chr21_red8_A.npz --cutoffs ../../chr21_red8_cutoffs.npy --out place.npz
"""
import argparse
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import reverse_cuthill_mckee

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
import sched_study as ss                                            # noqa: E402
import dld_profile as dp                                            # noqa: E402
from dld_plan import rounds_for                                     # noqa: E402

# The placer's kernel constants per SDK build (model_refit.py on CS-3 square host-start runs, --skew 7.6):
#   sdk210, the default (every build is SDK 2.10): opbench rate r3_210 (3.10 per row on a leader),
#     @map 18.08; L0 70.0, o 625.5, cs 1.3897 fitted on 8 of 29 SDK 2.10 runs (model_refit_runs_210.json: chr21,
#     chr1, chr2 fills 8-128, CHUNK 256-1024, windows 2/4, 12 genomes' best squares). Mean / max |error|: fit 2.6 % /
#     5.5 %, held out (21) 4.5 % / 9.3 %. The sdk14 set on the same runs: 4.5 % / 10.8 % and 5.5 % / 13.3 %. L0 and o
#     are weakly identified (three starts: L0 1 / 504 / 70, o 661 / 414 / 626 at objectives 0.222 / 0.209 / 0.204);
#     cs 1.38-1.42 is stable. Left as in sdk14: dense collapsed squares 4-8 % low, window-4 chr1/chr2 5-9 % high.
#   sdk14 (legacy SDK 1.4.0 builds): r3_140, @map 16.08, L0 1.1, o 883.4, cs 1.29 (25 runs, see main()).
PLACER_CONSTS = ss.PLACER_CONSTS                    # the table lives in sched_study (shared by the diagnostic tools)
_PC = PLACER_CONSTS["sdk210"]


def kernel_costs(S, c_map=_PC["c_map"], L0=_PC["L0"], o=_PC["o"], c1=ss.C1[_PC["c1"]], cs=_PC["cs"], c_out=1.1,
                 chunk=1024, layout=None):
    """The cost table the placer works with. Nothing here depends on the matrix: c_dist comes from the grid (router
    hops of the column multicast + the two-phase row reduce with segment length G = sqrt(S)), the rest are the kernel's
    measured constants (sched_study: opbench rates, L0 / o / cs fitted on chip). Other kernels or SDKs: pass theirs.

    layout (a sched_study layout spec, default the S x S square): the placer works on the layout's slots in root
    order. On every layout of make_layout the roots form a staircase (PE column and PE row both non-decreasing in
    slot order), so the hop cost between two slots is additive along the order and c_dist is its mean per slot:
    (h_mc (R - 1) + h_red (C - 1)) / (slots - 1). On the square that is h_mc + h_red."""
    lay = ss.make_layout(layout or f"square:{S}")
    ns = len(lay.slot_class)
    if lay.name.startswith("square"):
        c_dist = float(lay.h_mc + lay.h_red)
    else:
        c_dist = float((lay.h_mc * (lay.R - 1) + lay.h_red * (lay.C - 1)) / max(ns - 1, 1))
    return dict(c_dist=c_dist, c_map=float(c_map), L0=float(L0), o=float(o),
                c_row=float(c1 * lay.load * cs + c_out), chunk=int(chunk))


def log(msg):
    ss.log(msg)


# ------------------------------------------------------------------------------------------------
# dealing rows that have no preferred class
# ------------------------------------------------------------------------------------------------
def deal(give):
    """Class of each of n = sum(give) rows, in row order, when class c is to receive give[c] of them: the k-th row of
    class c sits at position (k + 1/2) / give[c] of the unit interval and the rows are read off in position order
    (proportional interleaving; with equal shares this is the cyclic map).

    Bound (docs/design/placement_proofs.md, Theorem 9): of any m consecutive rows at most
    (m + C) * give[c] / n + 1 go to class c, where C is the number of classes with a share. Rows that follow each
    other in a GRG are related, so this bounds how many related rows one class can get from the fill."""
    g = np.asarray(give, dtype=np.int64)
    cls_seq = np.repeat(np.arange(len(g)), g)
    k = np.arange(len(cls_seq)) - np.repeat(np.cumsum(g) - g, g)
    return cls_seq[np.lexsort((cls_seq, (k + 0.5) / np.repeat(g, g)))]


# ------------------------------------------------------------------------------------------------
# legalization: at most cap rows per class, each row as close to its target as possible
# ------------------------------------------------------------------------------------------------
def legalize(t, cap, S):
    """t: target class per row (float, any order). Returns int classes in [0, S) with at most cap rows per class.
    Rows keep the order of their targets. R = everything pushed right only as far as capacity forces, Lp = pushed left;
    both are legal, and so is their midpoint (c_i >= c_{i-cap} + 1 survives averaging and flooring), which halves the
    largest displacement of either."""
    n = len(t)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    cap = int(max(1, cap))
    assert n <= cap * S, f"legalize: {n} rows do not fit {S} classes x {cap}"
    order = np.argsort(t, kind="stable")
    i = np.arange(n, dtype=np.int64)
    lo = i // cap
    hi = S - 1 - (n - 1 - i) // cap
    tt = np.clip(np.rint(t[order]).astype(np.int64), lo, hi)
    rows = -(-n // cap)
    pad = rows * cap - n
    k = np.arange(rows, dtype=np.int64)[:, None]
    A = np.concatenate([tt, np.full(pad, tt[-1], dtype=np.int64)]).reshape(rows, cap) - k
    R = np.maximum.accumulate(A, axis=0) + k
    B = np.concatenate([tt, np.full(pad, np.iinfo(np.int64).max // 4, dtype=np.int64)]).reshape(rows, cap) - k
    Lp = np.minimum.accumulate(B[::-1], axis=0)[::-1] + k
    c = ((R + Lp) // 2).reshape(-1)[:n]
    out = np.empty(n, dtype=np.int64)
    out[order] = c
    return out


# ------------------------------------------------------------------------------------------------
# the placer
# ------------------------------------------------------------------------------------------------
class Placer:
    def __init__(self, N, height, S, gmax=3, tau=None, slack=0.8, tiers=(0.5, 0.9, 0.99), cost=None):
        """gmax: edges up to this level gap take part in the sweeps, each with a distance budget from its slack:
        an edge from level a to level b may be (sum of the durations of rounds a+1 .. b-1) / c_dist classes longer than
        a consecutive-level edge without delaying anything. tau[l] = expected duration of round l in cycles
        (default: round_durations()); slack scales the budget (< 1 = conservative)."""
        self.N, self.height, self.S = N, height, int(S)
        self.cost = cost if cost is not None else kernel_costs(S)
        self.K = K = N.shape[0]
        self.L = int(height.max()) + 1
        self.cut = np.searchsorted(height, np.arange(self.L + 1))          # rows of level l = [cut[l], cut[l+1])
        assert (np.diff(height) >= 0).all(), "rows must be sorted by level (use place() for any row order)"
        dst, src = ss.edges(N)
        self.dst, self.src = dst, src
        self.is_src = np.diff(N.indptr) == 0
        self.n_lvl = np.diff(self.cut)
        gap = height[dst] - height[src]
        internal = ~self.is_src[src]
        crit = internal & (gap == 1)
        self.crit = crit
        self.cd, self.cs = dst[crit].astype(np.int64), src[crit].astype(np.int64)     # consecutive levels, by dst
        self.E_lvl = np.bincount(height[self.cd], minlength=self.L)                   # critical edges INTO level l
        self.deg1 = np.bincount(self.cd, minlength=K) + np.bincount(self.cs, minlength=K)
        self.tau = self.round_durations() if tau is None else np.asarray(tau, dtype=float)
        ctau = np.cumsum(self.tau)
        semi = internal & (gap <= gmax)
        self.sd, self.ss_ = dst[semi].astype(np.int64), src[semi].astype(np.int64)    # sorted by dst (CSR order)
        hb, ha = height[self.sd], height[self.ss_]
        self.sl = (slack * (ctau[hb - 1] - ctau[ha]) / self.cost["c_dist"]).astype(np.float32)   # classes, 0 for gap 1
        o = np.argsort(self.ss_, kind="stable")
        self.od, self.os_, self.ol = self.sd[o], self.ss_[o], self.sl[o]              # sorted by src
        self.in_ptr = np.searchsorted(self.sd, np.arange(K + 1))
        self.out_ptr = np.searchsorted(self.os_, np.arange(K + 1))
        self.deg = np.diff(self.in_ptr) + np.diff(self.out_ptr)
        self.h = (np.arange(K, dtype=np.uint64) * np.uint64(2654435761)) >> np.uint64(7)
        self.even_spread = True
        # degree tiers per level: rows are legalized tier by tier, so every class gets its share of the heavy rows
        # (in-edges per PE row decide the table memory and the apply load, not the row count)
        indeg = np.diff(N.indptr)
        self.tier = np.zeros(K, dtype=np.int8)
        for l in range(1, self.L):
            a, b = self.cut[l], self.cut[l + 1]
            if b - a >= 8 * self.S:
                q = np.quantile(indeg[a:b], tiers)
                self.tier[a:b] = np.searchsorted(q, indeg[a:b], side="right")
        self.n_tier = len(tiers) + 1

    def round_durations(self):
        """Duration of round l when every critical hop is local: fixed + the critical piece's stream + the
        distance/apply optimum 2 * c_dist * w (w from widths(1))."""
        c = self.cost
        w = np.minimum(self.widths(1.0, None), self.S // 2)
        rows = np.minimum(np.ceil(self.n_lvl / self.S), c["chunk"])
        return c["L0"] + c["o"] + c["c_row"] * rows + 2 * c["c_dist"] * w

    # ---- step 2 + 3 ----
    def initial(self):
        K, S = self.K, self.S
        G = sp.coo_matrix((np.ones(len(self.cd), dtype=np.int8), (self.cd, self.cs)), shape=(K, K)).tocsr()
        G = (G + G.T).tocsr()
        perm = np.asarray(reverse_cuthill_mckee(G, symmetric_mode=True))
        pos = np.empty(K, dtype=np.int64)
        pos[perm] = np.arange(K)
        base = np.zeros(K, dtype=np.int64)
        for l in range(self.L):
            rows = np.arange(self.cut[l], self.cut[l + 1])
            con = rows[self.deg1[rows] > 0]
            oth = rows[self.deg1[rows] == 0]
            if len(con):
                o = con[np.argsort(pos[con], kind="stable")]
                base[o] = (np.arange(len(o), dtype=np.int64) * S) // len(o)
            if len(oth):
                base[oth] = oth % S
        return base

    def _neighbour_range(self, base, l):
        """Per row of level l: lo = max over its edges of (neighbour class - budget), hi = min of (neighbour class +
        budget). Any class in [lo, hi] keeps every edge inside its budget; if lo > hi the midpoint spreads the
        violation evenly. Rows without edges: lo = -inf, hi = +inf."""
        a, b = self.cut[l], self.cut[l + 1]
        lo = np.full(b - a, -np.inf)
        hi = np.full(b - a, np.inf)
        e0, e1 = self.in_ptr[a], self.in_ptr[b]
        if e1 > e0:
            c = base[self.ss_[e0:e1]].astype(np.float64)
            d = self.sd[e0:e1] - a
            np.maximum.at(lo, d, c - self.sl[e0:e1])
            np.minimum.at(hi, d, c + self.sl[e0:e1])
        e0, e1 = self.out_ptr[a], self.out_ptr[b]
        if e1 > e0:
            c = base[self.od[e0:e1]].astype(np.float64)
            r = self.os_[e0:e1] - a
            np.maximum.at(lo, r, c - self.ol[e0:e1])
            np.minimum.at(hi, r, c + self.ol[e0:e1])
        return lo, hi

    def cap(self, n, beta, cmin):
        return max(int(np.ceil(beta * n / self.S)), cmin, 1)

    # ---- step 4 ----
    def sweep(self, base, beta, cmin, direction):
        levels = range(1, self.L) if direction > 0 else range(self.L - 1, 0, -1)
        for l in levels:
            a, b = self.cut[l], self.cut[l + 1]
            lo, hi = self._neighbour_range(base, l)
            con = np.flatnonzero(np.isfinite(lo))
            if len(con) == 0:
                continue
            cur = base[a + con].astype(np.float64)
            # inside [lo, hi] every edge is within budget: stay as close to the current class as possible;
            # otherwise the midpoint
            t = np.where(lo[con] <= hi[con], np.clip(cur, lo[con], hi[con]), (lo[con] + hi[con]) / 2.0)
            t = np.clip(t, 0, self.S - 1)
            tr = self.tier[a + con]
            for k in range(self.n_tier):
                m = np.flatnonzero(tr == k)
                if len(m):
                    base[a + con[m]] = legalize(t[m], self.cap(len(m), beta, cmin if k == 0 else 1), self.S)
        return base

    def violation(self, pi):
        """Largest and mean amount (classes) by which an edge exceeds its budget, and the count of edges over."""
        v = np.abs(pi[self.sd] - pi[self.ss_]) - self.sl
        over = v > 0
        return float(v.max()), float(v[over].mean()) if over.any() else 0.0, int(over.sum())

    def stretch(self, pi):
        """Class distance of every critical edge: (max, p99, mean) overall and max per destination level."""
        d = np.abs(pi[self.cd] - pi[self.cs])
        hd = self.height[self.cd]
        per = np.zeros(self.L, dtype=np.int64)
        np.maximum.at(per, hd, d)
        return int(d.max()), float(np.percentile(d, 99)), float(d.mean()), per

    # ---- step 5 + 6 ----
    def widths(self, lam, wmax):
        """Jitter window per level: w = lam * sqrt(c_map * E / c_dist), E = critical edges per class into the level
        (for the producers of level l: edges into level l + 1). A row uses the larger of its two sides."""
        E_in = self.E_lvl / self.S
        E_out = np.r_[E_in[1:], 0.0]
        w = lam * np.sqrt(self.cost["c_map"] * np.maximum(E_in, E_out) / self.cost["c_dist"])
        return np.clip(np.rint(w), 1, self.S if wmax is None else min(wmax, self.S)).astype(np.int64)

    def finish(self, base, lam, wmax=None, seed=0, fat=1.0):
        """fat: window multiplier for the levels whose producers are fat (the level below sends more than one piece
        per class): an experiment, off by default (1.0). The idea was that those rounds are bound by streaming, so
        a longer hop costs little while a wider window thins the applies per PE. The model does not bear it out
        (chr21: +0.5 % at 2, +1.6 % at 4)."""
        K, S = self.K, self.S
        w = self.widths(lam, wmax)
        if fat != 1.0:
            per_cls = self.n_lvl / S
            for l in range(2, self.L):
                if per_cls[l - 1] >= self.cost["chunk"]:
                    w[l] = min(S if wmax is None else min(wmax, S), max(1, int(round(w[l] * fat))))
        wr = w[self.height]
        con = self.deg > 0
        hsh = self.h + np.uint64(seed * 7919)
        pi = base.copy()

        def jit(rows, salt):
            hh = (hsh[rows] * np.uint64(2 * salt + 1) + np.uint64(salt * 104729)) >> np.uint64(3)
            j = (hh % wr[rows].astype(np.uint64)).astype(np.int64) - wr[rows] // 2
            p = base[rows] + j
            p = np.where(p < 0, -p - 1, p)
            p = np.where(p >= S, 2 * S - 1 - p, p)
            p = np.clip(p, 0, S - 1)
            # a window as wide as the grid means "apply cost beats distance everywhere": any class will do
            return np.where(wr[rows] >= S, (hh % np.uint64(S)).astype(np.int64), p)

        rows = np.flatnonzero(con)
        if self.even_spread:
            # deal the offsets round-robin inside every (level, base class) group instead of hashing them: each base
            # class then feeds its window evenly, so the rows per (class, level) stay close to the mean (a hash leaves
            # binomial peaks, and the fullest class of a thin round is on the critical path)
            key = self.height[rows].astype(np.int64) * S + base[rows]
            o = np.argsort(key, kind="stable")
            ks = key[o]
            start = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
            size = np.diff(np.r_[start, len(ks)])
            rank = np.arange(len(ks)) - np.repeat(start, size)
            rot = (ks * np.int64(2654435761) >> 11) % np.maximum(wr[rows[o]], 1)
            ww = wr[rows[o]]
            p = base[rows[o]] + (rank + rot) % ww - ww // 2
            p = np.where(p < 0, -p - 1, p)
            p = np.where(p >= S, 2 * S - 1 - p, p)
            pi[rows[o]] = np.clip(p, 0, S - 1)
        else:
            pi[rows] = jit(rows, 0)
        # levels whose window covers the grid: deal the rows round-robin inside each degree tier (what the cyclic map
        # does), so every class gets the same share of rows AND of heavy rows; a hash would not balance the hubs
        for l in range(1, self.L):
            if w[l] < S:
                continue
            a, b = self.cut[l], self.cut[l + 1]
            for k in range(self.n_tier):
                m = a + np.flatnonzero(con[a:b] & (self.tier[a:b] == k))
                pi[m] = (np.arange(len(m)) + 3 * k + l) % S
        # a critical edge inside one class would merge two rounds (local solve on the diagonal): re-draw the consumer
        for salt in range(1, 40):
            bad = pi[self.cd] == pi[self.cs]
            if not bad.any():
                break
            r = np.unique(self.cd[bad])
            if salt < 30:
                pi[r] = jit(r, salt)
            else:
                pi[r] = np.where(pi[r] + 1 < S, pi[r] + 1, pi[r] - 1)
        collisions = int((pi[self.cd] == pi[self.cs]).sum())
        fill = []
        # rows without critical edges: fill every level to an even count per class; sources cyclic (as tail does)
        for l in range(self.L):
            a, b = self.cut[l], self.cut[l + 1]
            free = a + np.flatnonzero(~con[a:b])
            if len(free) == 0:
                continue
            if l == 0:
                pi[free] = free % S
                continue
            cnt = np.bincount(pi[a + np.flatnonzero(con[a:b])], minlength=S)
            need = len(free)
            # water-fill: raise the lowest classes first
            lvl_lo, lvl_hi = int(cnt.min()), int(cnt.max()) + need
            while lvl_lo < lvl_hi:
                mid = (lvl_lo + lvl_hi) // 2
                if np.maximum(mid - cnt, 0).sum() >= need:
                    lvl_hi = mid
                else:
                    lvl_lo = mid + 1
            give = np.maximum(lvl_lo - cnt, 0)
            extra = int(give.sum()) - need
            if extra > 0:                                            # trim the surplus from classes that got some
                idx = np.flatnonzero(give > 0)[:extra]
                give[idx] -= 1
            # Deal the free rows so that rows which follow each other in index order go to different classes, as in
            # the cyclic map (deal(): proportional interleaving, with a bound on any run of consecutive rows). Earlier
            # they were poured in blocks, class 0 first. Neighbouring rows of a GRG are related, so a
            # block put about a piece of related level-1 rows into one class, and a row with thousands of inputs
            # then had hundreds of nonzeros of that one piece on one PE (chr10: 799, the cyclic map 57; CS-3: 146,163
            # cycles with the blocks, 132,302 without).
            pi[free] = deal(give)
            fill.append((l, need, int(give.min()), int(give.max())))
        return pi, dict(widths=w.tolist(), collisions=collisions, fill=fill)


def bandwidth_lower_bound(pl, cap_lvl, samples=48, kmax=40, seed=0):
    """Certified lower bound on the longest consecutive-level edge (in classes) of ANY class map that puts at most
    cap_lvl[l] rows of level l in one class. Density argument: if every critical edge is at most D classes long, the
    rows within k critical edges of a row v sit within k*D classes of v, i.e. in at most 2kD + 1 classes, which hold at
    most (2kD + 1) * cap_lvl[l] rows of level l. So D >= (n_l(v, k) / cap_lvl[l] - 1) / (2k) for every v, k, l, where
    n_l(v, k) = rows of level l within k critical edges of v (breadth-first search from sampled rows v)."""
    K, L = pl.K, pl.L
    G = sp.coo_matrix((np.ones(len(pl.cd), dtype=np.int8), (pl.cd, pl.cs)), shape=(K, K)).tocsr()
    G = (G + G.T).tocsr()
    rng = np.random.default_rng(seed)
    cand = np.flatnonzero(pl.deg1 > 0)
    if len(cand) == 0:
        return 0.0, None
    starts = np.unique(np.r_[rng.choice(cand, size=min(samples, len(cand)), replace=False),
                             cand[np.argsort(pl.deg1[cand])[-8:]]])
    cap = np.maximum(np.asarray(cap_lvl, dtype=float), 1.0)
    best, arg = 0.0, None
    for v in starts:
        depth = np.full(K, -1, dtype=np.int32)
        depth[v] = 0
        frontier = np.array([v])
        cnt = np.zeros(L)
        cnt[pl.height[v]] = 1
        for k in range(1, kmax + 1):
            nb = G[frontier].indices
            nb = np.unique(nb[depth[nb] < 0])
            if len(nb) == 0:
                break
            depth[nb] = k
            cnt += np.bincount(pl.height[nb], minlength=L)
            frontier = nb
            d = (np.max(cnt / cap) - 1.0) / (2 * k)
            if d > best:
                best, arg = float(d), (int(v), k, int(np.argmax(cnt / cap)))
    return best, arg


def level_sorted(N, height):
    """(N', height', perm): the same DAG with rows ordered by level (stable), perm[new] = old. Identity if sorted."""
    if (np.diff(height) >= 0).all():
        return N, height, None
    perm = np.argsort(height, kind="stable")
    Np = N[perm][:, perm].tocsr()
    Np.sort_indices()
    return Np, height[perm], perm


def run_sweeps(pl, base, beta, cmin, max_sweeps, tol=0.01, verbose=None):
    """Up + down sweep pairs until the mean critical-edge distance improves by less than tol twice in a row."""
    last, stall = None, 0
    for it in range(max_sweeps):
        base = pl.sweep(base, beta, cmin, +1)
        base = pl.sweep(base, beta, cmin, -1)
        mx, p99, mean, per = pl.stretch(base)
        if verbose:
            verbose(it + 1, mx, p99, mean, per)
        stall = stall + 1 if last is not None and mean > last * (1 - tol) else 0
        last = mean
        if stall >= 2:
            break
    return base


def place(N, height, S, sweeps=20, beta=1.0, cmin=2, lam=0.5, wmax=None, gmax=3, slack=0.8, cost=None):
    """One placement with fixed knobs (no model): returns (pi, rounds, info). N: binary CSR in any row order."""
    Ns, hs, perm = level_sorted(N, height)
    pl = Placer(Ns, hs, S, gmax, slack=slack, cost=cost)
    base = run_sweeps(pl, pl.initial(), beta, cmin, sweeps)
    pi, info = pl.finish(base, lam, wmax)
    if perm is not None:
        out = np.empty_like(pi)
        out[perm] = pi
        pi = out
    return pi, rounds_for(N, pi, height, "round"), info


def critical_first(N, pi, r):
    """Groups for a critical-first split (experimental, --split): a row keeps its round's group (2 r) if a consumer
    runs in the same or the next round, else it goes to the group right after it (2 r + 1). Nothing in round r + 1
    reads the second group, so round r + 1 waits only for the first pieces of its producers, while the lane streams
    the rest. Legal for any class map: a deferred row's consumers are at least two rounds later (group >= 2 r + 4).
    Rows without inputs stay in group 0 (--b-sources). Returns the group per row (dense-rank it for the planner)."""
    K = N.shape[0]
    dst = np.repeat(np.arange(K), np.diff(N.indptr))
    src = N.indices
    crit = np.zeros(K, dtype=bool)
    crit[src[r[dst] <= r[src] + 1]] = True
    crit[np.diff(N.indptr) == 0] = True
    return 2 * r + (~crit)


def hop_certificate(P, cost):
    """Per producer piece q: its worst consecutive-round hop H_q = max over consumer PEs of (distance cost + apply
    cost), against the floor of Theorem 2d for that piece, F_q = sqrt(c_dist c_map E_q) - c_dist, where E_q counts the
    nonzeros q puts on those consumers (any placement of the consumers of this piece has a hop >= F_q). Returns, per
    consumer round, (pieces, median H/F, 90th percentile H/F, median H in cycles). The dependency list holds, per
    consumer piece and source class, only the last needed piece, so E_q is a lower count and F_q stays a valid floor."""
    n = P.n
    cons = np.repeat(np.arange(n), np.diff(P.dep_ptr))
    sg, cg = P.grp[P.dep_q] // 2, P.grp[cons] // 2
    m = cg == sg + 1
    if not m.any():
        return []
    q, hop, app = P.dep_q[m], (P.dep_lat + ss.C_MAP * P.dep_app)[m], P.dep_app[m]
    H = np.zeros(n)
    np.maximum.at(H, q, hop)
    # dep_app is per (producer piece, consumer LANE): a lane with several consumer pieces lists it once per piece,
    # so count every (piece, lane) pair once
    key = q.astype(np.int64) * (int(P.lane.max()) + 1) + P.lane[cons[m]]
    _, first = np.unique(key, return_index=True)
    E = np.bincount(q[first], weights=app[first], minlength=n)
    F = np.maximum(np.sqrt(cost["c_dist"] * cost["c_map"] * E) - cost["c_dist"], 1.0)
    out = []
    rq = P.grp // 2
    for l in range(int(rq.max()) + 1):
        sel = (rq == l) & (E > 0)
        if sel.any():
            ratio = H[sel] / F[sel]
            out.append((l + 1, int(sel.sum()), float(np.median(ratio)), float(np.percentile(ratio, 90)),
                        float(np.median(H[sel])), float(np.median(F[sel]))))
    return out


def max_apps(P, lay):
    """Largest number of nonzeros one column piece puts on one PE (the serial @map of that piece)."""
    return int(P.dep_app.max()) if len(P.dep_app) else 0


MEM = dict(colbuf=2, packnz=True)          # build options that change the PE's memory (main sets them from the flags)
OCC = dict(on=False)                        # --occ 1: apply work as occupancy in the model (sched_study.occupancy)


def model_time(pl, P, lay, L0, o, c1, cs):
    """The event model's solve time of the pieces P, with the apply occupancy when --occ is on."""
    occ = ss.occupancy(P, lay, pl.dst, pl.src) if OCC["on"] else None
    return ss.simulate(P, lay, L0, o, c1, cs=cs, occ=occ)


def evaluate(pl, pi, lay, chunk, L0, o, c1, cs, memory=True):
    r = rounds_for(pl.N, pi, pl.height, "round")
    P = ss.build_pieces(pl.N, pl.dst, pl.src, pi, 2 * r, lay, chunk)
    T = model_time(pl, P, lay, L0, o, c1, cs)
    res = dict(T=float(T), rounds=int(r.max()) + 1, local=int(P.n_local), max_apps=max_apps(P, lay),
               max_rows=int(np.bincount(pi * (int(r.max()) + 1) + r).max()))
    if memory:
        res.update(ss.memory(pl.N, pl.dst, pl.src, pi, P, lay, chunk, **MEM))
    return res, r, P


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src_g = ap.add_mutually_exclusive_group(required=True)
    src_g.add_argument("--file", help="level-ordered adjacency .npz (grg_to_adj.py / grg_reduce.py output)")
    src_g.add_argument("--grg", help=".grg: converted first (grg_to_adj.py, grg_rhs.py, grg_reduce.py --fill)")
    ap.add_argument("--cutoffs", help="level cutoffs .npy for --file")
    ap.add_argument("--fill", type=int, default=8, help="with --grg: grg_reduce.py --fill F")
    ap.add_argument("--work", default="place_work", help="with --grg: directory for the converted files")
    ap.add_argument("--S", type=int, default=755)
    ap.add_argument("--layout", default=None, help="sched_study layout spec instead of the S x S square (model study "
                    "of other PE arrangements: rect:RxC, rect-unbal:RxC, superpe:K, superpe-unbal:K). The placer then "
                    "works on the layout's slots in root order; the schedule file holds classes of that layout. No "
                    "kernel exists for these yet")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--sweeps", type=int, default=20, help="at most this many up + down sweep pairs (stops when the "
                    "mean critical-edge distance no longer improves by 1 %%)")
    ap.add_argument("--beta", default="1.0", help="capacity slack per (class, level), comma list to try")
    ap.add_argument("--cmin", type=int, default=2, help="minimum rows per (class, level) capacity (thin levels)")
    ap.add_argument("--lam", default="0.5,1.0", help="jitter window scale, comma list to try (the model picks)")
    ap.add_argument("--wmax", type=int, default=None, help="cap on the spread window (default: the grid side)")
    ap.add_argument("--wider-margin", type=float, default=0.0, help="a wider window replaces a narrower one that "
                    "fits only if the model puts it this far below")
    ap.add_argument("--fat", default="1", help="window multipliers to try for the consumers of fat levels (levels "
                    "whose producers send more than one piece per class), comma list; 1 = one window rule for all")
    ap.add_argument("--occ", type=int, default=0, choices=[0, 1], help="1: the model charges apply work as occupancy "
                    "(the busiest class PE of a PE row sets the pace of its row pieces; sched_study.occupancy)")
    ap.add_argument("--gmax", type=int, default=3, help="largest level gap of the edges the sweeps look at")
    ap.add_argument("--slack", type=float, default=0.8, help="scale of an edge's distance budget from its round slack")
    ap.add_argument("--budget", type=int, default=38_000, help="bytes per PE for tables and buffers (CS-3 builds"
                    ": code 8.7 KB + task table 1 KB leave 39.4 KB of the 49,152)")
    ap.add_argument("--colbuf", type=int, default=2, choices=[1, 2], help="column receive buffers of the build "
                    "(compile_dld.py --colbuf); 1 frees 4 x CHUNK bytes per PE")
    ap.add_argument("--rp16", type=int, default=None, choices=[0, 1], help="default: 1 on the square layout (what "
                    "compile_dld.py builds by default), 0 otherwise. 1: the build holds the slot position "
                    "table in 16 bits (compile_dld.py --rp16 1, square kernel): 2 bytes less per accumulator slot")
    ap.add_argument("--keep-windows", default=None, help="dir: also write the schedule of every window that was "
                    "evaluated (place_l<scale>.npz), e.g. to score them with lane_fit.py predict")
    ap.add_argument("--packnz", type=int, default=1, choices=[1], help="always 1: one table word per nonzero in "
                    "byte offsets (compile_dld.py, the only form); kept so older command lines run")
    ap.add_argument("--router", type=float, default=2.07, help="cycles per router transit (CS-3 2.07; simulator ~1.0)")
    ap.add_argument("--hop", type=float, default=12.1, help="cycles per store-and-forward hop (CS-3 12.1; simulator 9.0)")
    ap.add_argument("--consts", default="sdk210", choices=sorted(PLACER_CONSTS), help="the kernel constant set "
                    "(PLACER_CONSTS): sdk210 = SDK 2.10 builds, the only SDK; sdk14 = the "
                    "set of SDK 1.4.0 builds (legacy). --c1 / --L0 / --o / --cs override single values")
    ap.add_argument("--c1", default=None, help="opbench stream rate key (sched_study.C1; default: the set's)")
    # Kernel constants of the event model (the sdk14 set; the sdk210 set: PLACER_CONSTS above). Refit on 14 CS-3 runs of chr21 that vary the piece size (256,
    # 512, 1024), the schedule (tail, center, placement) and the grid (377, 585, 755): mean error 1.0 %. Held out:
    # chr1 tail at CHUNK 512 / 1024 within 0.5 %, chr1 placement 5-7 % too fast. The previous set (848 / 214 / 1.504)
    # was fit on CHUNK 1024 runs only and could not tell the per-piece from the per-row cost: it had CHUNK 512 on
    # chr1 8-11 % too fast.
    # Refit again with a start term in the model (--skew): the per-PE clocks show a slope of
    # 7.2 cycles per PE at the start of a solve (launch + round-0 transit; first read as "7.6 per PE row of launch"),
    # and the earlier constants had spread that over the rounds and pieces (448.7 / 802.3 / 1.2024). Fit on 25 CS-3 runs of chr21, chr10, chr1, chr2 (tail, center,
    # placements; three piece sizes; three grid sizes): mean error 1.5 %, max 4.0 %. Held out: chr11 and chr3, tail
    # and placement, within 3.2 %. The dependency latency L0 comes out at about zero: a thin round costs one piece,
    # 883 cycles (measured: 810-860). model_refit.py, model_refit_runs.json.
    ap.add_argument("--L0", type=float, default=None, help="fixed latency of a dependency (cycles; default: the set's)")
    ap.add_argument("--o", type=float, default=None, help="fixed cost of a piece on its lane (cycles; default: the set's)")
    ap.add_argument("--cs", type=float, default=None, help="lane rate scale (default: the set's; sdk210 1.3897 = 4.31 "
                    "cycles per row with c1 r3_210, sdk14 1.29 = 4.08 with r3_140)")
    ap.add_argument("--stagger", default=None, help="a,b: the launch stagger as measured (LAUNCH_STAGGER line of a "
                    "run): cycles later per PE column to the east, per PE row up. Replaces --skew in the model; "
                    "0,0 = an aligned start")
    ap.add_argument("--skew", type=float, default=7.6, help="start term, first form (the default constants were "
                    "fitted with it): lane l is free from skew * (rows - 1 - l). Valid for a host-launched solve on "
                    "the square and the aux-column layouts; for an aligned start or a turned layout use --stagger")
    ap.add_argument("--refs", default="tail,center:256:128:32", help="reference schedules (sched_study specs), or none")
    ap.add_argument("--noise", type=float, default=0.08, help="a later reference replaces the first reference only if "
                    "the model puts it this far below it (the model's held-out error on the chip)")
    ap.add_argument("--noise-place", type=float, default=None, help="the same margin for the placement. Default: "
                    "0.08 for S >= 128, 0.15 below. Measured overestimates of the placement's gain over tail: "
                    "CS-3 at 755 x 755: 0.5 points (chr21), 6 points (chr1); simulator: 1-2 points at 128 x 128, "
                    "3-6 at 96 x 96, 8-10 at 64 x 64")
    ap.add_argument("--profile", action="store_true", help="print the critical-path and memory profile of the result")
    ap.add_argument("--split", action="store_true", help="experimental: also evaluate the critical-first split of the "
                    "placement (twice the rounds; not confirmed on chip) and write it with --write-all as place_split.npz")
    ap.add_argument("--out", default=None, help="schedule .npz of the CHOICE (placement, or the best reference)")
    ap.add_argument("--write-all", default=None, help="dir: also write the placement and every reference schedule "
                    "(place.npz, <ref>.npz) for device A/B runs")
    args = ap.parse_args()
    for k, v in PLACER_CONSTS[args.consts].items():               # the set's values where no single flag was given
        if k != "c_map" and getattr(args, k) is None:
            setattr(args, k, v)

    if args.grg:
        from dld_autoplan import prepare_grg
        args.file, args.cutoffs = prepare_grg(args.grg, args.fill, args.work)
    assert args.cutoffs, "--cutoffs is required with --file"
    N, height = ss.load(args.file, args.cutoffs)
    ss.H_ROUTER, ss.H_HOP = args.router, args.hop          # the platform's fabric latencies (default: the CS-3's)
    ss.LAUNCH_SKEW = args.skew
    if args.stagger:
        ss.LAUNCH_STAGGER = tuple(float(v) for v in args.stagger.split(","))
    lay = ss.make_layout(args.layout or f"square:{args.S}")
    # the placer's line: the layout's slots in root order (the square: slot = class = PE row = PE column)
    slot_cls = lay.slot_class
    NS = len(slot_cls)
    square = lay.name.startswith("square")
    assert (np.diff(lay.gamma) >= 0).all() and (np.diff(lay.rho) >= 0).all() and (np.diff(slot_cls) >= 0).all(), \
        "the layout's roots must form a staircase in class order"
    ss.C_MAP = 18.08 if args.c1 == "r3_210" else 16.08         # the @map rate of the compiler the rate key belongs to
    c1 = ss.C1[args.c1]
    t0 = time.perf_counter()
    cost = kernel_costs(args.S, ss.C_MAP, args.L0, args.o, c1, args.cs, 1.1, args.chunk, layout=args.layout)
    MEM.update(colbuf=args.colbuf, packnz=bool(args.packnz))
    if args.rp16 is None:
        args.rp16 = int(args.layout is None or str(args.layout).startswith("square"))
    MEM["rp16"] = bool(args.rp16)
    OCC["on"] = bool(args.occ)
    if args.noise_place is None:
        args.noise_place = 0.08 if min(lay.R, lay.C) >= 128 else 0.15
    if not square:
        log(f"layout {lay}; the placer works on {NS} slots")
    pl = Placer(N, height, NS, args.gmax, slack=args.slack, cost=cost)
    log(f"cost table (kernel + grid, not the matrix): {cost}")
    ss.CTX.update(dst=pl.dst, src=pl.src, chunk=args.chunk, L0=args.L0, o=args.o, cs=args.cs, c1=c1)
    log(f"matrix {args.file}: {pl.K:,} rows, {N.nnz:,} edges, {pl.L} levels; critical edges {len(pl.cd):,} "
        f"({100 * len(pl.cd) / N.nnz:.1f}% of all), edges with gap <= {args.gmax} {len(pl.sd):,}, rows with such edges "
        f"{int((pl.deg > 0).sum()):,}; expected round durations " + " ".join(f"{x:.0f}" for x in pl.tau[1:]))
    refs, ref_sched = {}, {}
    if args.refs and args.refs != "none":
        NT = N.T.tocsr()
        for spec in args.refs.split(","):
            pi, g, r, info, fch = ss.schedule(N, NT, height, lay, spec)
            P = ss.build_pieces(N, pl.dst, pl.src, pi, g, lay, args.chunk, fch)
            T = model_time(pl, P, lay, args.L0, args.o, c1, args.cs)
            m = ss.memory(N, pl.dst, pl.src, pi, P, lay, args.chunk, **MEM)
            mx, p99, mean, _ = pl.stretch(pi)
            refs[spec] = T
            if m["bytes"] <= args.budget:
                ref_sched[spec] = (T, pi.astype(np.int32), r)
            log(f"  ref {spec:22s} T {T:9,.0f}  bytes/PE {m['bytes']:,} nnz max {m['max_nnz']}  critical edge distance "
                f"max {mx} p99 {p99:.0f} mean {mean:.0f}  max apps {max_apps(P, lay)}")
            del P
        del NT
    base = pl.initial()
    mx, p99, mean, per = pl.stretch(base)
    log(f"order (RCM) + per-level rank map: critical edge distance max {mx} p99 {p99:.0f} mean {mean:.1f}")
    best = None
    for beta in [float(x) for x in args.beta.split(",")]:
        def show(it, mx, p99, mean, per):
            vmax, vmean, vcnt = pl.violation(b_ref[0])
            log(f"  beta {beta} sweep {it}: consecutive-level edges max {mx} p99 {p99:.0f} mean {mean:.2f}; per level max "
                + " ".join(str(x) for x in per[2:]))
        b_ref = [base.copy()]
        b = run_sweeps(pl, b_ref[0], beta, args.cmin, args.sweeps, verbose=show)
        # Candidates: one per window scale. Memory is part of the search (docs/design/placement.md, §4 step 7):
        #  - a wider window lowers the worst PE's nonzeros (the limit is the default mapping, which fits when tail does);
        #  - a smaller piece frees buffer bytes for tables: each candidate gets the largest CHUNK at which it fits.
        chunks = [c for c in (args.chunk, args.chunk // 2, args.chunk // 4) if c >= 64]

        def bytes_at(res, pi, r, c):
            """Bytes per PE with pieces cut at c: the 4 buffers scale with c, the chunk tables with the pieces per
            lane; the nonzero, slot and local tables do not depend on the piece size."""
            nr = int(r.max()) + 1
            cnt = np.bincount(pi * nr + r, minlength=lay.n_classes * nr).reshape(lay.n_classes, nr)
            per_cls = np.ceil(cnt / c).sum(axis=1)
            mch = int(np.bincount(lay.lane, weights=per_cls, minlength=lay.n_lanes).max())   # pieces of one PE row
            return int(res["bytes"] - 4 * (2 + args.colbuf) * (args.chunk - c) + 28 * (mch - res["MAX_CH"]))

        fats = [float(x) for x in args.fat.split(",")]
        lams0 = [float(x) for x in args.lam.split(",")]
        todo = [(f, list(lams0)) for f in fats]
        cands, k = [], 0
        fat, lams = todo.pop(0)
        while True:
            if k >= len(lams):
                if not todo:
                    break
                # the next multiplier: start from the windows that fit for the previous one
                fat, lams = todo.pop(0)
                fit_l = sorted({c["lam"] for c in cands if c["chunk"] == args.chunk})
                lams = fit_l[:2] if fit_l else lams
                k = 0
                continue
            lam = lams[k]
            k += 1
            pis, info = pl.finish(b, lam, args.wmax, fat=fat)
            pi = pis if square else slot_cls[pis]            # classes of the layout (the square: the slot itself)
            wide = max(info["widths"][1:]) >= NS
            # cheap screen before the full model: nonzeros of the worst PE (tables are at least 8 bytes per nonzero
            # plus about half that again for slots) against the budget at the smallest piece
            nnz_max = int(np.bincount(lay.gamma[pi[pl.src]] * lay.R + lay.rho[pi[pl.dst]], minlength=lay.R * lay.C).max())
            if (8 if args.packnz else 12) * nnz_max + 4 * (2 + args.colbuf) * chunks[-1] + 2000 > args.budget and not wide:
                log(f"  beta {beta} lam {lam}: worst PE {nnz_max} nonzeros cannot fit {args.budget:,} bytes at any "
                    f"piece size: widening the window")
                if k == len(lams):
                    lams.append(2 * lam)
                continue
            res, r, P = evaluate(pl, pi, lay, args.chunk, args.L0, args.o, c1, args.cs)
            del P
            mx, p99, mean, _ = pl.stretch(pis)
            fit = next((c for c in chunks if bytes_at(res, pi, r, c) <= args.budget), None)
            log(f"  beta {beta} lam {lam}{'' if fat == 1.0 else f' fat x{fat:g}'}: T {res['T']:9,.0f}  rounds {res['rounds']} local {res['local']} bytes/PE "
                f"{res['bytes']:,} nnz max {res['max_nnz']} slots {res['max_slots']} max rows/(class,round) "
                f"{res['max_rows']} max apps {res['max_apps']} distance max {mx} p99 {p99:.0f}  windows "
                f"{info['widths'][1:8]} collisions {info['collisions']}  " +
                (f"fits at CHUNK {fit}" if fit else f"OVER BUDGET at every piece size ({bytes_at(res, pi, r, chunks[-1]):,} at {chunks[-1]})"))
            prev_fit = cands[-1]["chunk"] if cands else None
            if fit:
                cands.append(dict(res=res, pi=pi, pis=pis, r=r, beta=beta, lam=lam, fat=fat, info=info, chunk=fit))
            if args.keep_windows:
                os.makedirs(args.keep_windows, exist_ok=True)
                _, rr_k = np.unique(r, return_inverse=True)
                # the same fields as --out, plus fit_chunk: the largest piece size at which this window fits the
                # budget (0: none), so that dld_autofill.py --lane-model can choose among the windows that fit
                np.savez(os.path.join(args.keep_windows, f"place_l{lam:g}{'' if fat == 1.0 else f'_fat{fat:g}'}.npz"),
                         pi=np.asarray(pi).astype(np.int32),
                         rnd=rr_k.astype(np.int32), spec=f"place:b{beta}:l{lam}", layout=lay.name, K=pl.K,
                         matrix=args.file, contract=False, chunk=args.chunk, colbuf=args.colbuf, packnz=args.packnz,
                         model_T=res["T"], bytes_pe=res["bytes"], fit_chunk=fit or 0, lam=lam, fat=fat)
            # widen while nothing fits; once something fits only with smaller pieces, widen as long as that buys a
            # larger piece size; once a window fits at the full piece size, try the next wider one and stop when it
            # is not faster in the model; stop when the window covers the grid.
            # (Earlier, the search stopped at the first window that fit at the full piece size. On chr10 with
            # the packed table that was scale 1, model 124,592; scale 2 has 123,365 and ran in 132,302 on the CS-3
            # against 133,871 for scale 1.)
            full = [c["res"]["T"] for c in cands if c["chunk"] == args.chunk and c["fat"] == fat]
            improving = fit == args.chunk and (len(full) < 2 or full[-1] < min(full[:-1]))
            more = fit is None or (fit != args.chunk and fit != prev_fit) or improving
            if k == len(lams) and not wide and more and len(lams) < 8 and fat == fats[0]:
                lams.append(2 * lam)
        # a candidate that only fits with smaller pieces is timed at that piece size (only those that can still win)
        t_min = min((c["res"]["T"] for c in cands), default=0.0)
        for c in cands:
            if c["chunk"] != args.chunk and c["res"]["T"] > 1.05 * t_min:
                continue
            if c["chunk"] != args.chunk:
                res2, _, P = evaluate(pl, c["pi"], lay, c["chunk"], args.L0, args.o, c1, args.cs)
                del P
                log(f"  beta {beta} lam {c['lam']} at CHUNK {c['chunk']}: T {res2['T']:9,.0f}  bytes/PE {res2['bytes']:,}")
                c["res"] = res2
            # candidates come in order of growing window; the lowest model time wins (--wider-margin 0, the
            # default). Windows whose models are within about 0.5 % are a coin flip worth 1-2 % on the chip, with no
            # consistent sign: chr21 fill 64, scale 0.5 against 2 (models 0.2 % apart): 56,163 against 56,896, the
            # narrow one faster; chr3, scale 1 against 2 (0.19 % apart): 165,520 against 161,792, the wide one
            # faster. A margin of 0.5 % was the default for a few hours on the first of these and was wrong on the
            # second. (The worst PE's nonzeros fall by 17 % with the wider window in the first case and by 36 % in
            # the second; two cases do not make a rule.)
            wider = c["lam"] > best["lam"] or c["fat"] > best["fat"] if best is not None else False
            if best is None or c["res"]["T"] < best["res"]["T"] * (1 - (args.wider_margin if wider else 0.0)):
                best = c
    if best is None:
        log("no feasible placement")
        return 1
    use_chunk = best["chunk"]
    if use_chunk != args.chunk:
        log(f"the placement needs CHUNK {use_chunk} to fit {args.budget:,} bytes per PE (compile_dld.py --chunk {use_chunk})")
        args.chunk = use_chunk
    res, pi, r, beta, lam, info = (best[x] for x in ("res", "pi", "r", "beta", "lam", "info"))
    pis = best["pis"]
    fat = best["fat"]
    ftag = "" if fat == 1.0 else f":f{fat:g}"
    line = "  ".join(f"vs {k} {100 * (res['T'] / v - 1):+.1f}%" for k, v in refs.items())
    log(f"BEST beta {beta} lam {lam}{'' if fat == 1.0 else f' fat x{fat:g}'}: model T {res['T']:,.0f}  {line}  ({time.perf_counter() - t0:.0f}s)")
    if info.get("fill"):
        log("free rows dealt per level (level: rows, share of a class min-max): "
            + "  ".join(f"{l}: {n:,}, {a}-{b}" for l, n, a, b in info["fill"][:8]))
    if args.profile:
        dp.report(f"place beta {beta} lam {lam}", N, pl.dst, pl.src, pi, 2 * r, lay, args.chunk, args.L0, args.o, c1, args.cs)
    # Never hand back a predicted loss. The anchor is the first reference (tail by default: the schedule every chip run
    # has used). Another reference replaces it only if the model puts it more than --noise (8 %) below the anchor, the
    # placement only if more than --noise-place (8 %, 15 % on grids below 128) below; among those, the fastest wins.
    # (simulator at
    # 64 x 64: the model ranked center 3 % and the placement 5.5 % below tail, the simulator measured them 7 % and
    # 6 % ABOVE tail. Differences inside the model's error must not move the choice away from the default.)
    chosen, spec = (pi, r), f"place:b{beta}:l{lam}{ftag}"
    if ref_sched:
        anchor = next(iter(ref_sched))
        Ta = ref_sched[anchor][0]
        cand = {k: v[0] for k, v in ref_sched.items() if k != anchor and v[0] < Ta * (1 - args.noise)}
        if res["T"] < Ta * (1 - args.noise_place):
            cand["placement"] = res["T"]
        if not cand:
            log(f"CHOICE: {anchor} (placement {res['T']:,.0f} is not {args.noise_place:.0%} below {anchor}'s {Ta:,.0f}, no "
                f"other reference is {args.noise:.0%} below it"
                + "".join(f", {k} {v[0]:,.0f}" for k, v in ref_sched.items() if k != anchor) + ")")
            chosen, spec = (ref_sched[anchor][1].astype(np.int64), ref_sched[anchor][2]), anchor
        else:
            win = min(cand, key=cand.get)
            log(f"CHOICE: {win} ({100 * (cand[win] / Ta - 1):+.1f}% vs {anchor})")
            if win != "placement":
                chosen, spec = (ref_sched[win][1].astype(np.int64), ref_sched[win][2]), win
    def save(path, cpi, cr, sp_):
        _, rr = np.unique(cr, return_inverse=True)
        rr = rr.astype(np.int32)
        assert (rr[pl.dst] >= rr[pl.src] + (cpi[pl.dst] != cpi[pl.src])).all(), "illegal schedule"
        assert (rr[pl.is_src] == 0).all(), "a source row is not in round 0"
        np.savez(path, pi=np.asarray(cpi).astype(np.int32), rnd=rr, spec=sp_, layout=lay.name, K=pl.K,
                 matrix=args.file, contract=False, chunk=args.chunk, colbuf=args.colbuf, packnz=args.packnz)
    if args.split:
        gs = critical_first(pl.N, pi, r)
        Ps = ss.build_pieces(pl.N, pl.dst, pl.src, pi, gs, lay, args.chunk)
        Ts = ss.simulate(Ps, lay, args.L0, args.o, c1, cs=args.cs)
        ms = ss.memory(pl.N, pl.dst, pl.src, pi, Ps, lay, args.chunk, **MEM)
        log(f"split (experimental): critical-first groups {len(np.unique(gs))}, model T {Ts:,.0f} "
            f"({100 * (Ts / res['T'] - 1):+.1f}% vs the placement), bytes/PE {ms['bytes']:,}")
        del Ps
    if args.write_all:
        os.makedirs(args.write_all, exist_ok=True)
        save(os.path.join(args.write_all, "place.npz"), pi, r, f"place:b{beta}:l{lam}")
        if args.split:
            save(os.path.join(args.write_all, "place_split.npz"), pi, gs, f"place:b{beta}:l{lam}+split")
        for k, (_, rpi, rr_) in ref_sched.items():
            save(os.path.join(args.write_all, k.replace(":", "_") + ".npz"), rpi, rr_, k)
        log(f"wrote {args.write_all}/place.npz and {len(ref_sched)} reference schedules")
    if args.out:
        cpi, cr = chosen
        _, rr = np.unique(cr, return_inverse=True)
        rr = rr.astype(np.int32)
        assert (rr[pl.dst] >= rr[pl.src] + (cpi[pl.dst] != cpi[pl.src])).all(), "illegal schedule"
        assert (rr[pl.is_src] == 0).all(), "a source row is not in round 0"
        np.savez(args.out, pi=cpi.astype(np.int32), rnd=rr, spec=spec, layout=lay.name, K=pl.K,
                 matrix=args.file, contract=False, model_T=res["T"], bytes_pe=res["bytes"], chunk=args.chunk,
                 colbuf=args.colbuf, packnz=args.packnz)
        log(f"wrote {args.out} ({int(rr.max()) + 1} rounds, spec {spec}; build with --chunk {args.chunk} "
            f"--colbuf {args.colbuf} --packnz {args.packnz})")
    # bounds: what any schedule needs, what this regime needs, and how short the critical edges could possibly be
    c_lane = c1 * lay.load * args.cs
    # Theorem 6 plus the staggered start of Theorem 6': the average lane cannot start before the mean of sigma_l.
    # The bound always uses the start as measured on the CS-3 (or --stagger), also when the model runs in its
    # row-only form (--skew): that form fits host-launched runs but overstates what no schedule can avoid.
    # sigma_l as in sched_study.simulate (launch + round-0 transit, wall time from the first launch); the
    # reported time is the wall time minus at most a * (columns - 1) (each PE's clock starts at its own launch)
    sa, sb = ss.LAUNCH_STAGGER if ss.LAUNCH_STAGGER is not None else ss.CS3_STAGGER
    tr = lay.h_red if ss.ROUND0_TRANSIT else 0.0
    gl = np.zeros(lay.n_lanes)
    gl[lay.lane] = lay.gamma
    ln_i = np.arange(lay.n_lanes, dtype=np.float64)
    if getattr(lay, "turned", False):
        sig = sa * ln_i + np.maximum(sb * (lay.C - 1) + tr * gl, tr * (lay.C - 1 - gl)) - sb * (lay.C - 1)
    else:
        sig = sb * (lay.R - 1 - ln_i) + np.maximum(sa * (lay.C - 1) + tr * (lay.C - 1 - gl), tr * gl) - sa * (lay.C - 1)
    start_lb = float(sig.mean())
    lb_work = (c_lane * pl.K + args.o * np.ceil(pl.K / args.chunk)) / lay.n_lanes + start_lb
    P = ss.build_pieces(pl.N, pl.dst, pl.src, pi, 2 * r, lay, args.chunk)
    floor = dp.oracle(P, lay, args.L0, args.o, c1, args.cs, ("distance", "apply"))
    cert = hop_certificate(P, cost)
    del P
    cap_lvl = np.array([np.bincount(pis[pl.cut[l]:pl.cut[l + 1]], minlength=NS).max() if pl.n_lvl[l] else 1
                        for l in range(pl.L)])
    dlb, arg = bandwidth_lower_bound(pl, cap_lvl)
    mx, p99, mean, _ = pl.stretch(pis)
    log(f"bounds: any schedule needs >= {lb_work:,.0f} cycles (row-reduce work per lane + the start); with these rounds and loads "
        f"the floor is {floor:,.0f} (distance and apply zeroed): this placement is {100 * (res['T'] / floor - 1):.1f}% "
        f"above it")
    log(f"bounds: any class map with these rows per class and level has a consecutive-level edge >= {dlb:.1f} classes "
        f"long (density bound at row {arg[0] if arg else '-'}, radius {arg[1] if arg else '-'}); this placement: "
        f"max {mx}, p99 {p99:.0f}, mean {mean:.1f} (after the spread)")
    log("hop certificate (worst hop of each producer piece / the floor any placement of its consumers must pay, "
        "Theorem 2d), per consumer round: median ratio (90th percentile) [median hop / floor in cycles]")
    log("  " + "  ".join(f"r{l}: {med:.1f} ({p90:.1f}) [{h:.0f}/{f:.0f}]" for l, npc, med, p90, h, f in cert))
    return 0


if __name__ == "__main__":
    sys.exit(main())
