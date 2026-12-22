#!/usr/bin/env python3
"""
bound_study.py — latency lower bounds of the DLD kernel's solve, of the fused operator stored once (UP then DOWN), and
of a power-iteration / Lanczos step, for OUR placement and over ALL placements, from the graph (depth, cones), the
mesh (travel distance) and constants measured on the chip. Host only (numpy / scipy). Derivations and the scope of every
bound: docs/design/latency_bounds.md.

Constants (every one a FLOOR: no event on the chip was faster; see FLOORS and --log):
    h     cycles per PE a wavelet passes (router to router)
    w     cycles per word of a stream on a link (one wavelet per cycle)
    e     cycles per element of a DSD op on its PE: a PE moves ONE op-word per cycle, whatever the number of ops
          in flight (opbench: N concurrent ops take N cycles per word each)
    a, p, loc      UP: per nonzero of the apply, per slot of the pack, per edge of the diagonal's local solve
    g, u, loct     DOWN (mirror): per nonzero of the gather, per slot of the unpack, per edge of the local solve
    pk0, is0, lc0, bc0, ap0, rt0 (d... for DOWN): what a task costs before its loop: a pack, pack end -> reduce
          issue, the diagonal's reduce done -> local end -> multicast issue, an apply, the diagonal's apply
    The main thread (tasks: pack, apply, local solve) and the stream ops of a PE are two resources: a @map and
    stream ops overlap (each slows the other by 10 - 60 %, opbench), so their work is NOT added.

OUR PLACEMENT (class map pi; x_i is produced on the diagonal PE (pi(i), pi(i)), N[i, j] sits on PE (pi(j), pi(i))):
    P1 path    longest path of the DAG, 2 h |pi(i) - pi(j)| + min(a, loc) per edge j -> i: x_j travels the Manhattan
               distance between the two diagonals, and every edge is one update. Any rounds, any piece size.
    P2 engine  the busiest PE: the op-words its stream ops must move (one per cycle), or the work of its main
               thread (every nonzero it applies, every slot it packs, one task at a time), whichever is larger.
    P3 events  longest path of the kernel's own event graph for OUR SCHEDULE (class map, rounds, pieces): only waits
               the kernel has (stage_solve lists them), every duration at its floor, no contention for an engine or a
               link. With --log every logged event of the chip is checked against its time here.
ALL PLACEMENTS (any class map, rounds and piece size; this kernel on this grid):
    U_stream   mean op-words per PE (the same for every class map);  U_main: mean main-thread work per PE
    U_diag     the fullest class's diagonal moves each of its rows three times (two reduce ops, the multicast)
    U_depth    the longest chain: one update after the other
    U_dist     a class holds at most T / (2 e) rows, so a cone of A rows spreads over 2 e A / T classes
MACHINE (any algorithm with one scalar update per edge on S x S engines): nnz / S^2 and the longest chain, at one
cycle each.

Stages compose per PE (a PE starts the next stage when it is done with the one before, as the kernel does):
    solve          UP
    mirror         UP, DOWN                                   (the fused operator stored once)
    pca:NF         UP, DOWN, pass(NF + 4) x 2                 (one power-iteration step; the projection is local)
    lz:J           UP, DOWN, pass(min(J, 2) + 4) x 2, pass(J + 4) x 2     (one Lanczos step on a basis of J)

    python3 bound_study.py --file A.npz --cutoffs c.npy --schedule schedule.npz --chunk 1024 \\
        [--modes solve,mirror,pca:30,lz:64] [--measured solve=46914,pca:30=111636] \\
        [--log solve=prof_events.npz,mirror=prof_mirror.npz,pca:30=prof_pca_30.npz] [--floors cs3,physical]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
import sched_study as ss                                            # noqa: E402
from dld_plan import ragged_arange                                  # noqa: E402

# "physical": one cycle per hop, word, element and update: what no kernel on this machine could beat.
# "cs3": the smallest value the CS-3 showed for each loop (whole-grid event logs: --calibrate takes them from the
# logs given, BOUND_CALIB lines; the values here are the chr21 square build's, rounded down). h, w, e
# stay at one cycle: the logs show 1.07 cycles per PE for a multicast and 1.26 per word for a one-op reduce at best.
# docs/design/latency_bounds.md has the table and the sources.
FIX_UP = ("pk0", "is0", "lc0", "bc0", "ap0", "rt0")
FIX_DN = tuple("d" + k for k in FIX_UP)
FLOORS = {
    "physical": dict(h=1.0, w=1.0, e=1.0, a=1.0, p=1.0, loc=1.0, g=1.0, u=1.0, loct=1.0),
    # what physics and the loops timed alone give (opbench): no fixed task costs, no pass costs, DOWN's
    # loops (not timed alone) at one cycle per unit. Nothing in it comes from a log of a solve.
    "isolated": dict(h=1.0, w=1.0, e=1.0, a=17.0, p=7.0, loc=1.0, g=1.0, u=1.0, loct=1.0),
    "cs3": dict(h=1.0, w=1.0, e=1.0, a=17.0, p=7.0, loc=1.0, g=17.0, u=7.0, loct=1.0,
                pk0=49.0, is0=0.0, lc0=46.0, bc0=0.0, ap0=44.0, rt0=34.0),
}
KEYS = ("h", "w", "e", "a", "p", "loc", "g", "u", "loct") + FIX_UP + FIX_DN
ISOLATED = dict(a=17.0, p=7.0)       # opbench: cycles per nonzero applied, per slot packed
EV_COST = 40.0            # cycles: more than one ev() call costs (31 - 32: opbench and the kernel log)
EV1 = 32.0                # one ev() call
EV_MARGIN = 5.0           # ... and what a fixed floor gives away on top
NONE = -(1 << 30)
T0 = time.perf_counter()


def log(msg):
    print(f"[{time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


class F:
    def __init__(self, d):
        for k in KEYS:
            setattr(self, k, float(d.get(k, 0.0)))
        # an all-reduce pass of B words: begin -> pack end and receive done -> take end, as the logs of that B show
        self.arp = {int(k): float(v) for k, v in d.get("arp", {}).items()}
        self.art = {int(k): float(v) for k, v in d.get("art", {}).items()}

    INTERP = False            # --pass-interp: a pass of B words no log has takes the line between the two nearest

    @staticmethod
    def _tab(tab, B):
        B = int(B)
        if B in tab:
            return tab[B]
        if not F.INTERP or len(tab) < 2:
            return 0.0
        ks = sorted(tab)
        i = min(max(int(np.searchsorted(ks, B)), 1), len(ks) - 1)
        k0, k1 = ks[i - 1], ks[i]
        return max(0.0, tab[k0] + (tab[k1] - tab[k0]) * (B - k0) / float(k1 - k0))

    def pass_pack(self, B):
        return max(B * self.e, F._tab(self.arp, B))

    def pass_take(self, B):
        return max(B * self.e, F._tab(self.art, B))

    def d(self):
        r_ = {k: getattr(self, k) for k in KEYS}
        r_["arp"] = {str(k): v for k, v in self.arp.items()}
        r_["art"] = {str(k): v for k, v in self.art.items()}
        return r_

    def fixed(self, down):
        return tuple(getattr(self, k) for k in (FIX_DN if down else FIX_UP))

    def __str__(self):
        s_ = "  ".join(f"{k} {getattr(self, k):g}" for k in KEYS if k in ("h", "w", "e") or getattr(self, k) != 0.0)
        if self.arp or self.art:
            s_ += "  pass pack/take by words: " + ", ".join(
                f"{B}: {self.arp.get(B, 0):g}/{self.art.get(B, 0):g}" for B in sorted(set(self.arp) | set(self.art)))
        return s_


# ------------------------------------------------------------------------------------------------
# the graph
# ------------------------------------------------------------------------------------------------
def cone_sizes(N, rows):
    """|ancestors of v| (v not counted) for each v in rows"""
    indptr, indices = N.indptr, N.indices
    K = N.shape[0]
    out = []
    seen = np.zeros(K, dtype=bool)
    for v in rows:
        seen[:] = False
        front = np.array([int(v)], dtype=np.int64)
        tot = 0
        while len(front):
            cnt = (indptr[front + 1] - indptr[front]).astype(np.int64)
            if cnt.sum() == 0:
                break
            idx = np.repeat(indptr[front], cnt) + ragged_arange(cnt)
            s = np.unique(indices[idx])
            s = s[~seen[s]]
            seen[s] = True
            tot += len(s)
            front = s.astype(np.int64)
        out.append(tot)
    return np.array(out, dtype=np.int64)


def _levels(height):
    lv = np.bincount(height)
    b = np.cumsum(lv)
    assert (np.diff(height) >= 0).all(), "rows are expected in level order"
    return lv, b - lv, b


def path_bound(N, height, pi, h, a, want_path=False):
    """f(i) = max over edges j -> i of f(j) + 2 h |pi(i) - pi(j)| + a (0 on rows without inputs). Rows are in level
    order (edges go up the levels), so one pass over the levels. Returns (L, f, info)."""
    K = N.shape[0]
    indptr, indices = N.indptr, N.indices
    f = np.zeros(K, dtype=np.float64)
    pred = np.full(K, -1, dtype=np.int64) if want_path else None
    lv, a0, b = _levels(height)
    pi64 = pi.astype(np.int64)
    BLK = 2_000_000
    for l in range(1, len(lv)):
        r0, r1 = int(a0[l]), int(b[l])
        for s0 in range(r0, r1, BLK):
            s1 = min(r1, s0 + BLK)
            e0, e1 = int(indptr[s0]), int(indptr[s1])
            if e1 == e0:
                continue
            src = indices[e0:e1]
            assert int(src.max()) < r0, "an edge inside a level"
            cnt = np.diff(indptr[s0:s1 + 1]).astype(np.int64)
            dst = np.repeat(np.arange(s0, s1, dtype=np.int64), cnt)
            val = f[src] + (2.0 * h) * np.abs(pi64[dst] - pi64[src]) + a
            st = (indptr[s0:s1] - e0).astype(np.int64)
            ne = cnt > 0
            red = np.maximum.reduceat(val, st[ne])
            rows = np.arange(s0, s1, dtype=np.int64)[ne]
            f[rows] = red
            if want_path:
                hit = val == np.repeat(red, cnt[ne])
                pos = np.flatnonzero(hit)
                rid = np.repeat(np.arange(len(rows)), cnt[ne])[pos]
                first = np.r_[True, rid[1:] != rid[:-1]]
                pred[rows[rid[first]]] = src[pos[first]]
    L = float(f.max())
    info = {}
    if want_path:
        v = int(np.argmax(f))
        edges, dist = 0, 0
        while pred[v] >= 0:
            u = int(pred[v])
            edges += 1
            dist += abs(int(pi64[v]) - int(pi64[u]))
            v = u
        info = dict(edges=edges, class_distance=dist)
    return L, f, info


def path_bound_down(N, height, pi, h, g, f_up):
    """the transposed solve after the forward one: d(j) = max(f_up(j), max over edges j -> i of d(i) + 2 h |pi(i) -
    pi(j)| + g): w_j needs y_j (the coupling) and the w_i of every row i that takes x_j. Levels downwards."""
    indptr, indices = N.indptr, N.indices
    d = f_up.copy()
    lv, a0, b = _levels(height)
    pi64 = pi.astype(np.int64)
    BLK = 2_000_000
    for l in range(len(lv) - 1, 0, -1):
        r0, r1 = int(a0[l]), int(b[l])
        for s0 in range(r0, r1, BLK):
            s1 = min(r1, s0 + BLK)
            e0, e1 = int(indptr[s0]), int(indptr[s1])
            if e1 == e0:
                continue
            src = indices[e0:e1]
            cnt = np.diff(indptr[s0:s1 + 1]).astype(np.int64)
            dst = np.repeat(np.arange(s0, s1, dtype=np.int64), cnt)
            np.maximum.at(d, src, d[dst] + (2.0 * h) * np.abs(pi64[dst] - pi64[src]) + g)
    return float(d.max())


def edge_distance(N, pi):
    """class distance |pi(i) - pi(j)| over the edges: mean, largest, edges inside a class"""
    indptr, indices = N.indptr, N.indices
    K = N.shape[0]
    pi64 = pi.astype(np.int64)
    tot, mx, same = 0.0, 0, 0
    BR = 400_000
    for r0 in range(0, K, BR):
        r1 = min(K, r0 + BR)
        cnt = np.diff(indptr[r0:r1 + 1]).astype(np.int64)
        if cnt.sum() == 0:
            continue
        dd = np.abs(np.repeat(pi64[r0:r1], cnt) - pi64[indices[indptr[r0]:indptr[r1]]])
        tot += float(dd.sum())
        mx = max(mx, int(dd.max()))
        same += int((dd == 0).sum())
    return dict(mean=tot / max(N.nnz, 1), max=mx, same_class=same)


# ------------------------------------------------------------------------------------------------
# the kernel's tables of a schedule, per piece
# ------------------------------------------------------------------------------------------------
class Tables:
    pass


def piece_tables(N, pi, P, S):
    """Per piece (a class's rows of one round, cut at CHUNK: the kernel's chunk kidx[p] of class cls[p]):
    APP[q, y]  nonzeros of source piece q applied on PE (class(q), y)   (y = class(q): the diagonal's root apply)
    SL[p, x]   slots of consumer piece p on PE (x, class(p)): its rows with a nonzero from class x in another piece
    ND[p, x]   the last piece of class x that p needs (-1: none): the kernel's need - 1 on PE (x, class(p))
    MD[q, y]   the first piece of class y that takes a nonzero from q (-1: none): the mirror's need_d on PE (class(q), y)
    """
    nP = P.n
    cls = P.cls.astype(np.int64)
    tb = Tables()
    order = np.lexsort((np.arange(nP), cls))
    co = cls[order]
    first = np.r_[True, co[1:] != co[:-1]]
    start = np.maximum.accumulate(np.where(first, np.arange(nP), 0))
    kidx = np.empty(nP, dtype=np.int64)
    kidx[order] = np.arange(nP) - start
    prev = np.full(nP, -1, dtype=np.int64)
    prev[order[1:][~first[1:]]] = order[:-1][~first[1:]]
    nxt = np.full(nP, -1, dtype=np.int64)
    nxt[order[:-1][~first[1:]]] = order[1:][~first[1:]]
    tb.kidx, tb.prev, tb.nxt, tb.npc = kidx, prev, nxt, np.bincount(cls, minlength=S)
    tb.last = np.full(S, -1, dtype=np.int64)
    tb.first = np.full(S, -1, dtype=np.int64)
    tb.last[cls[nxt < 0]] = np.flatnonzero(nxt < 0)
    tb.first[cls[prev < 0]] = np.flatnonzero(prev < 0)
    piece = P.piece_of_row
    APP = np.zeros(nP * S, dtype=np.int64)
    SL = np.zeros(nP * S, dtype=np.int64)
    MD = np.full(nP * S, nP, dtype=np.int64)
    indptr, indices = N.indptr, N.indices
    pi64 = pi.astype(np.int64)
    K = N.shape[0]
    BLK = 40_000_000
    r0 = 0
    while r0 < K:                                                # blocks of whole rows (the slot count needs them)
        r1 = int(np.searchsorted(indptr, indptr[r0] + BLK, side="right")) - 1
        r1 = min(K, max(r1, r0 + 1))
        a, b = int(indptr[r0]), int(indptr[r1])
        cnt = np.diff(indptr[r0:r1 + 1]).astype(np.int64)
        d = np.repeat(np.arange(r0, r1, dtype=np.int64), cnt)
        s_ = indices[a:b].astype(np.int64)
        pd, ps = piece[d].astype(np.int64), piece[s_].astype(np.int64)
        nl = pd != ps
        pd, ps, d, s_ = pd[nl], ps[nl], d[nl], s_[nl]
        kq = ps * S + cls[pd]
        APP += np.bincount(kq, minlength=nP * S)
        np.minimum.at(MD, kq, pd)
        key = np.unique(d * S + pi64[s_])
        SL += np.bincount(piece[key // S].astype(np.int64) * S + key % S, minlength=nP * S)
        del d, s_, pd, ps, nl, key, kq
        r0 = r1
    tb.APP = APP.reshape(nP, S).astype(np.float32)
    tb.SL = SL.reshape(nP, S).astype(np.float32)
    MD[MD == nP] = -1
    tb.MD = MD.reshape(nP, S).astype(np.int32)
    del APP, SL, MD
    ND = np.full((nP, S), -1, dtype=np.int32)
    dep_p = np.repeat(np.arange(nP), np.diff(P.dep_ptr))
    ND[dep_p, cls[P.dep_q]] = P.dep_q
    tb.ND = ND
    tb.local = P.loc.astype(np.float64)
    tb.rows = P.rows.astype(np.float64)
    tb.cls = cls
    tb.order = np.asarray(P.order, dtype=np.int64)
    tb.n = nP
    return tb


def ops_grid(S, G):
    """nops[u, c]: DSD ops per piece on the PE at coordinate u of class c's reduce lane (pe_program.csl select_role /
    select_role_down). A member: one (out = buf + upstream in). A leader with a segment behind it and a leader
    upstream of it: two (COMBINE: fifo = buf + segment in || out = leader in + fifo). The diagonal: two when it has
    both halves, else one. The diagonal's multicast (one more op) and a PE's column receive are counted apart."""
    u = np.arange(S)[:, None]
    c = np.arange(S)[None, :]
    d = np.abs(u - c)
    dmax = np.where(u < c, c, S - 1 - c)
    lead = (d > 0) & ((d - 1) % G == 0)
    seg_rx = (d < dmax) & ((d % G) != 0)
    has_in = (d + G) <= dmax
    two = lead & seg_rx & has_in
    nops = np.ones((S, S), dtype=np.float64) + two
    ix = np.arange(S)
    nops[ix, ix] = 1.0 + ((ix > 0) & (ix + 1 < S))
    return nops


# ------------------------------------------------------------------------------------------------
# P3: the kernel's event graph at its floors, one stage at a time
# ------------------------------------------------------------------------------------------------
def stage_solve(tb, S, nops, fl, down=False, rel=None, want=False):
    """One solve (UP, or the mirror's DOWN half) with every duration at its floor. Coordinates: piece p of class c is
    reduced over the PEs A(u, c), u = 0 .. S-1, into the diagonal A(c, c), and multicast to the PEs B(c, j);
    UP: A(u, c) = PE (x = u, y = c), B(c, j) = PE (c, j); DOWN: both transposed. Events and waits, all of them in
    pe_program.csl (schedule, issue_stages, s2_done, bc_done, col_done, pack_ready), L = the piece's rows:
      pack_end[p, u]   >= the stage's start on that PE (rel)
                       >= apply_end[need[p, u], c]      pack_ready: its inputs are applied on this PE
                       >= pack_end[prev p, u]           packs in order
                       >= done[prev prev p, u]          two row buffers: piece p - 2 is sent (diagonal: and multicast)
                       +  pk0 + pack cost
      issue[p, u]      >= pack_end[p, u] + is0, >= done[prev p, u]          one reduce op (pair) at a time
      done[p, u]       >= issue[p, u] + (nops L - 1) e                      its engine handles nops L elements
                       diagonal: = its root apply's end (the same task)
      red[p]           >= issue[p, u] + h |u - c| + (L - 1) w   for every u (the last word of PE u's partial sums)
                       >= issue[p, c] + (nops L - 1) e
      loc[p]           =  red[p] + lc0 + local solve
      bc[p]            >= loc[p] + bc0, >= bc[prev p] + (L_prev - 1) w      one multicast at a time
      col[p, j]        >= bc[p] + h |j - c| + (L - 1) w                     the last word reaches PE B(c, j)
                       >= col[prev p, j] + (L - 1) w                        its receive is issued in col_done of prev
                       >= apply_end[prev p, j]                              col_done tasks in order (the apply is in it)
      apply_end[p, j]  =  col[p, j] + ap0 + apply cost;   diagonal: loc[p] + rt0 + root apply cost
    A PE is done with the stage when its last reduce op, its last apply and (diagonal) its last multicast are done.
    Not in the graph, so a relaxation: a PE runs one task at a time, its ops share one op-word per cycle with its
    receive and its multicast, a @map slows the streams through its PE; links carry one stream at a time; task
    switches; the logged build's log.
    rel[x, y]: when PE (x, y) starts this stage (None: 0). Returns (fin[x, y], T, events with want)."""
    nP = tb.n
    cls, L = tb.cls, tb.rows
    if not down:
        order, prev = tb.order, tb.prev
        need = tb.ND
        packc, applyc, locc = tb.SL, tb.APP, tb.local * fl.loc
        cp, ca = fl.p, fl.a
    else:
        order, prev = tb.order[::-1], tb.nxt
        need = tb.MD
        packc, applyc, locc = tb.APP, tb.SL, tb.local * fl.loct
        cp, ca = fl.g, fl.u
        rel = None if rel is None else rel.T
    h, w, e = fl.h, fl.w, fl.e
    pk0, is0, lc0, bc0, ap0, rt0 = fl.fixed(down)
    xs = np.arange(S)
    hx = h * np.abs(xs[:, None] - xs[None, :])
    apply_end = np.zeros((nP, S))
    pack_end = np.zeros((nP, S))
    issue = np.zeros((nP, S))
    done = np.zeros((nP, S))
    col = np.zeros((nP, S))
    red = np.zeros(nP)
    loc = np.zeros(nP)
    bc = np.zeros(nP)
    bcd = np.zeros(nP)
    Lw = np.maximum(L - 1.0, 0.0) * w
    for p in order:
        c = int(cls[p])
        pv = int(prev[p])
        ppv = int(prev[pv]) if pv >= 0 else -1
        nd = need[p]
        ready = np.where(nd >= 0, apply_end[np.maximum(nd, 0), c], 0.0)
        if rel is not None:
            ready = np.maximum(ready, rel[:, c])
        if pv >= 0:
            ready = np.maximum(ready, pack_end[pv])
        if ppv >= 0:
            ready = np.maximum(ready, done[ppv])
            ready[c] = max(ready[c], bcd[ppv])
        pe_ = ready + pk0 + cp * packc[p]
        pack_end[p] = pe_
        is_ = np.maximum(pe_ + is0, done[pv]) if pv >= 0 else pe_ + is0
        issue[p] = is_
        dn_ = is_ + np.maximum(nops[:, c] * L[p] - 1.0, 0.0) * e
        r = max(float((is_ + hx[:, c]).max()) + Lw[p], float(dn_[c]))
        red[p] = r
        lo = r + lc0 + locc[p]
        loc[p] = lo
        b = max(lo + bc0, bcd[pv]) if pv >= 0 else lo + bc0
        bc[p] = b
        bcd[p] = b + Lw[p]
        arr = b + hx[c] + Lw[p]
        if rel is not None:
            arr = np.maximum(arr, rel[c] + Lw[p])
        if pv >= 0:
            arr = np.maximum(arr, col[pv] + Lw[p])
            arr = np.maximum(arr, apply_end[pv])
        arr[c] = lo
        col[p] = arr
        ae = arr + ap0 + ca * applyc[p]
        ae[c] = lo + rt0 + ca * applyc[p][c]
        apply_end[p] = ae
        dn_[c] = ae[c]
        done[p] = dn_
    last = tb.last
    has = last >= 0
    fin = np.zeros((S, S)) if rel is None else rel.copy()
    lp = last[has] if not down else tb.first[has]               # the stage's last piece of each class
    fa = np.zeros((S, S))
    fa[:, has] = done[lp].T                                     # [u, c]: the last reduce op of class c on A(u, c)
    fb = np.zeros((S, S))
    fb[has, :] = apply_end[lp]                                  # [c, j]: the last apply of class c on B(c, j)
    fin = np.maximum(fin, np.maximum(fa, fb))
    ix = xs[has]
    fin[ix, ix] = np.maximum(fin[ix, ix], bcd[lp])
    T = float(fin.max())
    if down:
        fin = fin.T
    evs = dict(apply_end=apply_end, pack_end=pack_end, issue=issue, done=done, col=col, red=red, loc=loc, bc=bc,
               bcd=bcd) if want else None
    return fin, T, evs


def stage_pass(S, nops, fl, B, rel=None, want=False):
    """One all-reduce pass (pe_program.csl ar_begin): a one-piece solve of B words on the UP routes. Every PE packs B
    words, the PE rows reduce into their diagonals, every diagonal multicasts down its PE column, every PE takes
    the B words. The same waits as stage_solve with one piece per class and nothing to solve."""
    h, w, e = fl.h, fl.w, fl.e
    xs = np.arange(S)
    hx = h * np.abs(xs[:, None] - xs[None, :])
    rel = np.zeros((S, S)) if rel is None else rel
    Lw = max(B - 1.0, 0.0) * w
    is_ = rel + fl.pass_pack(B)                                 # [u, c]: the pack (B partial sums, B words)
    dn_ = is_ + np.maximum(nops * B - 1.0, 0.0) * e
    red = np.maximum((is_ + hx).max(axis=0) + Lw, dn_[xs, xs])  # [c]
    bcd = red + Lw
    arr = np.maximum(red[:, None] + hx + Lw, rel + Lw)          # [c, j]
    arr[xs, xs] = red
    take = arr + fl.pass_take(B)                                # ar_take: B words
    take[xs, xs] = arr[xs, xs] + B * e                          # (the diagonal's own path: not measured)
    fin = np.maximum(np.maximum(rel, dn_), take)
    fin[xs, xs] = np.maximum(fin[xs, xs], bcd)
    evs = dict(issue=is_, done=dn_, red=red, col=arr, take=take) if want else None
    return fin, float(fin.max()), evs


def stages_of(mode):
    """(name, kind, argument) per stage of a mode"""
    kind, _, val = mode.partition(":")
    if kind == "solve":
        return [("up", "up", 0)]
    if kind == "mirror":
        return [("up", "up", 0), ("down", "down", 0)]
    if kind == "pca":
        B = int(val) + 4
        return [("up", "up", 0), ("down", "down", 0), ("pass1", "pass", B), ("pass2", "pass", B)]
    if kind == "lz":
        j = int(val)
        A = min(j, 2) + 4
        return [("up", "up", 0), ("down", "down", 0), ("passA1", "pass", A), ("passA2", "pass", A),
                ("passB1", "pass", j + 4), ("passB2", "pass", j + 4)]
    raise ValueError(mode)


def composite(tb, S, nops, fl, mode, want=False, fin_out=None):
    """the stages of a mode one after the other, each PE starting a stage when it is done with the one before.
    Returns (T, [(stage name, T at its end, events)]); fin_out (a list) gets the last stage's ends per PE [x, y]."""
    rel = None
    out = []
    T = 0.0
    for name, kind, arg in stages_of(mode):
        rel_in = rel
        if kind == "pass":
            rel, T, evs = stage_pass(S, nops, fl, arg, rel, want)
        else:
            rel, T, evs = stage_solve(tb, S, nops, fl, down=(kind == "down"), rel=rel, want=want)
        if evs is not None:
            evs["rel_in"] = np.zeros((S, S)) if rel_in is None else rel_in      # [x, y]
        out.append((name, T, evs))
    if fin_out is not None:
        fin_out.append(rel)
    return T, out


# The start. The kernel's aligned start makes PE (x, y) wait (ALIGNX (S - 1 - x) + ALIGN y) / 16 cycles after its
# launch (the launch runs along the PE rows from the west and reaches the last PE row first), re-reading its clock
# about every POLL cycles. A PE whose launch handler takes longer than that wait starts when the handler ends: the
# PEs of the corner (x large, y small) start up to (handler - wait) cycles after the others. The cycles a driver
# reports are max over PEs of (end - the PE's own start). With every PE's start at or after the first one's, the
# bounds here hold for (last end - first start); on a PE's own clock its end is at least (its floor - how late it
# started), so   measured >= max over PEs of (floor[x, y] - late[x, y])   with late = max(0, handler - wait) + POLL.
# That holds IF the wait makes up for the launch wave exactly (a waiting PE then starts within POLL of the first).
# It does not have to: the wait is a fixed number of cycles per PE column and per PE row, the wave is what it is.
# Without that assumption, with D >= (latest start - earliest start):   measured >= floor - D   on every PE.
POLL = 30.0


def start_late(S, start):
    """late[x, y] (cycles a PE may start after the first one, at most) and wait[x, y], for start = (ALIGN / 16,
    ALIGNX / 16, the launch handler's longest time)."""
    a16, ax16, t1 = start
    xs = np.arange(S, dtype=np.float64)
    wait = ((S - 1 - xs)[:, None] * ax16 + xs[None, :] * a16) / 16.0
    return np.maximum(0.0, t1 - wait) + POLL, wait


def run_bound(tb, S, nops, fl, kind, j0, j1, per):
    """A run: the steps j0 .. j1 of a kind (lz, pca), `per` steps per launch, every launch from the aligned start,
    the steps of a launch chained on every PE (a PE begins step j + 1 when it has ended step j).
    The recurrences only take maxima and add constants, so a step whose PEs begin at or after s ends, on every PE,
    no earlier than s + (that PE's end when all begin at 0). With m_j = the earliest PE's end of step j begun at 0
    and T_j = the last PE's: the first PE begins step j + 1 no earlier than m_0 + .. + m_j, and
        T_launch >= m_first + .. + m_(last - 1) + T_last.
    The applies and the store between two steps are left out (a lower bound still)."""
    rel, _, _ = stage_solve(tb, S, nops, fl, down=False)
    rel, T_op, _ = stage_solve(tb, S, nops, fl, down=True, rel=rel)
    Ts, ms = [], []
    for j in range(j0, j1 + 1):
        r, T = rel, T_op
        for (_, _, B) in stages_of(f"{kind}:{j}")[2:]:
            r, T, _ = stage_pass(S, nops, fl, B, r)
        Ts.append(float(T))
        ms.append(float(r.min()))
    tot = 0.0
    for a in range(0, len(Ts), per):
        b = min(a + per, len(Ts))
        tot += sum(ms[a:b - 1]) + Ts[b - 1]
    return dict(total=tot, steps=len(Ts), launches=(len(Ts) + per - 1) // per, sum_last_pe=float(sum(Ts)),
                sum_first_pe=float(sum(ms)), step_first=Ts[0], step_last=Ts[-1])


# ------------------------------------------------------------------------------------------------
# P2: the busiest compute engine
# ------------------------------------------------------------------------------------------------
def engine_work(tb, S, nops, fl, mode):
    """what every PE [x, y] must do over the stages of a mode, as two resources that are NOT added: "stream" = the
    op-words its DSD ops move (one per cycle), "main" = the cycles of its tasks (updates + packs + their fixed parts).
    Returns (stream, main, parts, totals)."""
    cls = tb.cls
    R = np.bincount(cls, weights=tb.rows, minlength=S)
    ix = np.arange(S)
    nnz = np.zeros((S, S))
    np.add.at(nnz, cls, tb.APP.astype(np.float64))               # APP[q, y] -> PE (class(q), y)
    slots = np.zeros((S, S))
    np.add.at(slots.T, cls, tb.SL.astype(np.float64))            # SL[p, x] -> PE (x, class(p))
    locd = np.zeros(S)
    np.add.at(locd, cls, tb.local)
    elem_up = nops * R[None, :] + R[:, None]                     # reduce of class y's rows + receive of class x's
    elem_up[ix, ix] = (nops[ix, ix] + 1.0) * R                   # the diagonal: its reduce ops + the multicast
    elem_dn = nops.T * R[:, None] + R[None, :]                   # DOWN: reduce of class x's rows over the column
    elem_dn[ix, ix] = (nops[ix, ix] + 1.0) * R
    npc = tb.npc.astype(np.float64)
    parts = dict(elements=np.zeros((S, S)), update=np.zeros((S, S)), pack=np.zeros((S, S)), fixed=np.zeros((S, S)))
    for name, kind, arg in stages_of(mode):
        if kind == "up":
            pk0, is0, lc0, bc0, ap0, rt0 = fl.fixed(False)
            parts["elements"] += fl.e * elem_up
            parts["update"] += fl.a * nnz
            parts["pack"] += fl.p * slots
            parts["update"][ix, ix] += fl.loc * locd
            # the fixed parts that are one task's own work (pack end -> issue and local end -> multicast issue can
            # span two tasks: not counted): its row class's packs, its column class's applies
            fx = pk0 * npc[None, :] + ap0 * npc[:, None]
            fx[ix, ix] = (pk0 + lc0 + rt0) * npc
            parts["fixed"] += fx
        elif kind == "down":
            pk0, is0, lc0, bc0, ap0, rt0 = fl.fixed(True)
            parts["elements"] += fl.e * elem_dn
            parts["update"] += fl.g * nnz
            parts["pack"] += fl.u * slots
            parts["update"][ix, ix] += fl.loct * locd
            fx = pk0 * npc[:, None] + ap0 * npc[None, :]
            fx[ix, ix] = (pk0 + lc0 + rt0) * npc
            parts["fixed"] += fx
        else:
            parts["elements"] += fl.e * (nops + 1.0) * arg       # its reduce op(s) + the receive / the multicast
            pt = np.full((S, S), fl.pass_pack(arg) + fl.pass_take(arg))    # the pass's pack and its take
            pt[ix, ix] = fl.pass_pack(arg) + arg * fl.e
            parts["pack"] += pt
    stream = parts["elements"]
    main = parts["update"] + parts["pack"] + parts["fixed"]
    return stream, main, parts, dict(R=R, nnz=nnz, slots=slots, local=locd)


# ------------------------------------------------------------------------------------------------
# all placements
# ------------------------------------------------------------------------------------------------
def universal(K, nnz, chain, cone_max, S, nops, fl, mode):
    """bounds that hold for every class map (and every rounds / piece size) with this kernel on this grid"""
    # stream elements per row of class c over the whole grid: its reduce lane (nops), the column receive of the S - 1
    # other PEs, the diagonal's multicast. The class's position changes it by a few leaders: take the smallest.
    per_row = nops.sum(axis=0) + (S - 1.0) + 1.0
    c_min = float(per_row.min())
    st = stages_of(mode)
    n_up = sum(1 for s in st if s[1] == "up")
    n_dn = sum(1 for s in st if s[1] == "down")
    upd = n_up * min(fl.a, fl.loc) + n_dn * min(fl.g, fl.loct)
    n_solve = n_up + n_dn
    passes = [s[2] for s in st if s[1] == "pass"]
    # two resources per PE (op-words, main thread): each has a mean over the PEs, and they are not added
    u_stream = fl.e * n_solve * c_min * K / float(S * S)
    u_main = upd * nnz / float(S * S)
    # the fullest class's diagonal moves 3 op-words per row (2 on the two edge classes), per solve stage
    u_diag = n_solve * fl.e * 3.0 * K / (S + 1.0)
    u_depth = chain * upd
    # a class holds at most T / (2 e n_solve) rows; a row with A ancestors has one at least (2 e n A / T - 1) / 2
    # classes away, and that value travels 2 h per class: T >= h (2 e n A / T - 1)
    cc = 2.0 * fl.e * n_solve * cone_max * fl.h
    u_dist = float((-fl.h + np.sqrt(fl.h * fl.h + 4.0 * cc)) / 2.0)
    # an all-reduce (two passes) carries a value of the PE that ends its solve last to every PE. Our scheme, along
    # the solve's routes: (a, b) -> (b, b) -> (b, c) -> (c, c) -> (c, d), |a - b| + 2 |c - b| + |d - c| PEs: take c at
    # the end of the grid farther from b and d at the other end: at least 2 (S - 1) whatever (a, b). Each pass adds
    # its B - 1 words. Any reduce on the mesh: the farthest PE is at least S - 1 away.
    # On that path each pass adds its pack, the reduce's and the multicast's B - 1 words, and its take.
    n_ar = len(passes) // 2
    travel_ours = n_ar * 2.0 * (S - 1.0) * fl.h + sum(
        2.0 * max(B - 1.0, 0.0) * fl.w + fl.pass_pack(B) + fl.pass_take(B) for B in passes)
    travel_any = n_ar * (S - 1.0) * fl.h
    U_solve = max(u_stream, u_main, u_diag, u_depth, u_dist)
    return dict(U_stream=u_stream, U_main=u_main, U_diag=u_diag, U_depth=u_depth, U_dist=u_dist, U_solve=U_solve,
                U_allreduce_ours=travel_ours, U_allreduce_any=travel_any, U=U_solve + travel_ours,
                elements_per_row=c_min, update_floor=upd,
                M_work=n_solve * nnz / float(S * S), M_depth=float(chain * n_solve))


# ------------------------------------------------------------------------------------------------
# the chip's event log: every event against its floor, and the constants the chip shows
# ------------------------------------------------------------------------------------------------
def load_phases(z):
    """ids, pcs, t (cycles from the PE's aligned start), lab (the phase of every entry: marker code * 8 + how many
    times that marker was seen before on the PE; -2 a marker, -1 empty), end, n_ev. A log without markers (an older
    build) is one phase: lab = 0 (solve_begin, first)."""
    import prof_cp
    pb, ts = np.asarray(z["pb"], dtype=np.uint32), np.asarray(z["ts"], dtype=np.uint32)
    idw, tt = pb[0::2], pb[1::2]
    t00 = (ts[0] & 0xFFFF) | ((ts[1] & 0xFFFF) << 16)
    t01 = (ts[2] & 0xFFFF) | ((ts[3] & 0xFFFF) << 16)
    valid = (idw | tt) != 0
    ids = (idw >> 12).astype(np.int16)
    pcs = (idw & 0xFFF).astype(np.int16)
    t = (tt - t00[None, :]).astype(np.int32)
    ids[~valid] = -1
    end = ((t01 - t00) & 0xFFFFFFFF).astype(np.int64)
    mark = valid & (ids == prof_cp.PHASE)
    lab = np.full(ids.shape, -1, dtype=np.int16)
    if not mark.any():
        lab[valid] = 0
    else:
        cur = np.full(ids.shape[1], -1, dtype=np.int16)
        seen = np.zeros((16, ids.shape[1]), dtype=np.int16)
        cols = np.arange(ids.shape[1])
        for i in range(ids.shape[0]):
            m = mark[i]
            if m.any():
                code = pcs[i][m].astype(np.int64)
                cm = cols[m]
                cur[m] = (code * 8 + np.minimum(seen[code, cm], 7)).astype(np.int16)
                seen[code, cm] += 1
            lab[i] = cur
        lab[~valid] = -1
        lab[mark] = -2
    return ids, pcs, t, lab, end, valid.sum(axis=0)


def marker_times(ids, pcs, t, code, occ):
    """per PE: the time of its occ-th phase marker `code` (NONE: it has none), and its position in the PE's log"""
    import prof_cp
    n = ids.shape[1]
    got = np.full(n, NONE, dtype=np.int64)
    pos = np.zeros(n, dtype=np.int64)
    cnt = np.zeros(n, dtype=np.int64)
    for i in range(ids.shape[0]):
        m = (ids[i] == prof_cp.PHASE) & (pcs[i] == code)
        if m.any():
            hit = m & (cnt == occ)
            got[hit] = t[i][hit]
            pos[hit] = i
            cnt[m] += 1
    return got, pos


def stage_labels(mode):
    """per stage of a mode: the labels of its entries. UP: after solve_begin (0) or the aligned start (8); DOWN:
    after down_begin (1); passes: pass1_begin (3) / pass2_begin (4), first and second time."""
    out = []
    seen = {3: 0, 4: 0}
    for name, kind, arg in stages_of(mode):
        if kind == "up":
            out.append([0 * 8, 8 * 8])
        elif kind == "down":
            out.append([1 * 8])
        else:
            code = 3 if name.endswith("1") else 4
            out.append([code * 8 + seen[code]])
            seen[code] += 1
    return out


def stage_event_table(ids, pcs, t, lab, labels, MAXK, want_pos=False):
    """E[e, k, pe]: time of the first event e with piece field k among the stage's entries (NONE: none); with
    want_pos also I[e, k, pe]: that entry's position in its PE's log (the entries between two events of a PE are the
    ev() calls the logged build paid between them)"""
    n = ids.shape[1]
    E = np.full((13, MAXK, n), NONE, dtype=np.int32)
    I = np.zeros((13, MAXK, n), dtype=np.int16) if want_pos else None
    sel = np.isin(lab, labels)
    taken = 0
    for i in range(ids.shape[0] - 1, -1, -1):                    # backwards: the first occurrence wins
        s = sel[i]
        if not s.any():
            continue
        idr, pr = ids[i], pcs[i]
        cols = np.flatnonzero(s & (idr >= 0) & (idr < 13) & (pr >= 0) & (pr < MAXK))
        if cols.size:
            E[idr[cols], pr[cols], cols] = t[i, cols]
            taken += int(cols.size)
            if want_pos:
                I[idr[cols], pr[cols], cols] = i
    stage_event_table.taken = taken                              # entries read (more than the table's: repeats)
    return (E, I) if want_pos else E


def unit_floor(dt, units, unit, out, label, lo=256, own=EV_COST):
    """the smallest cycles per unit over intervals of at least lo units, less the log's own cost in the interval;
    and the intervals without units"""
    dt = np.asarray(dt, dtype=np.float64)
    units = np.asarray(units, dtype=np.float64)
    r = dict(n=0)
    z0 = units == 0
    if z0.any():
        r["fixed_min"] = float(dt[z0].min())
        r["fixed_median"] = float(np.median(dt[z0]))
    for lo_ in (lo, 64, 16):
        big = units >= lo_
        if big.sum() >= 30:
            q = (dt[big] - own) / units[big]
            i = int(np.argmin(q))
            r.update(floor=float(q.min()), p01=float(np.percentile(q, 0.1)), p1=float(np.percentile(q, 1)),
                     median=float(np.median(q)), mean=float((dt[big] - own).sum() / units[big].sum()),
                     n=int(big.sum()), units_from=lo_, at_units=float(units[big][i]), units_max=float(units.max()))
            # the loop's own rate: against the shortest interval WITHOUT units (the same task, the same log entries,
            # no loop), so what is fixed per interval drops out. This is the constant a floor may use for any count.
            base = r.get("fixed_min", own)
            any_ = units >= 1
            qa = (dt[any_] - base) / units[any_]
            ia = int(np.argmin(qa))
            r["slope"] = float(qa.min())
            r["slope_at_units"] = float(units[any_][ia])
            r["slope_big"] = float(((dt[big] - base) / units[big]).min())
            r["calib"] = float(np.floor(0.99 * r["slope"] * 10.0) / 10.0)
            break
    if units.sum() > 0:
        r["total_cycles"] = float(dt[units > 0].sum())
        r["total_units"] = float(units[np.isfinite(dt)].sum())
    f = (lambda k, s="{:.3f}": s.format(r[k]) if k in r else "-")
    out(f"BOUND_CONST,{label},slope_min={f('slope')},at_units={f('slope_at_units', '{:.0f}')},"
        f"slope_min_big={f('slope_big')},floor_used={f('calib', '{:.1f}')},"
        f"per_{unit}_min={f('floor')},p0.1={f('p01')},p1={f('p1')},median={f('median')},"
        f"weighted_mean={f('mean')},intervals={r['n']},units_from={r.get('units_from', 0)},"
        f"min_at_units={f('at_units', '{:.0f}')},units_max={f('units_max', '{:.0f}')},"
        f"no_units_min={f('fixed_min', '{:.0f}')},no_units_median={f('fixed_median', '{:.0f}')}")
    return r


def check(name, meas, bound, out, tols=(0.0, 8.0, 32.0), expect=None):
    ok = (meas > NONE) & np.isfinite(bound)
    d = meas[ok].astype(np.float64) - bound[ok]
    ex = "" if expect is None else f",not_in_the_log={int(expect) - int(d.size)}"
    if not d.size:
        out(f"BOUND_EVENT,{name},events=0{ex}")
        return dict(name=name, events=0)
    r = dict(name=name, events=int(d.size), slack_min=float(d.min()), slack_p1=float(np.percentile(d, 1)),
             slack_median=float(np.median(d)), below=[int((d < -t_).sum()) for t_ in tols])
    if expect is not None:
        r["missing"] = int(expect) - int(d.size)
    out(f"BOUND_EVENT,{name},events={r['events']}{ex},below_floor={r['below'][0]},below_by_8={r['below'][1]},"
        f"below_by_32={r['below'][2]},slack_min={r['slack_min']:.0f},slack_p1={r['slack_p1']:.0f},"
        f"slack_median={r['slack_median']:.0f}")
    return r


def log_stage_solve(E, tb, S, nops, fl, evs, down, out, tag, I=None, consts=True, W=0, win=None):
    """one solve stage of a log against the floor model's events, and the constants the stage shows.
    E: stage_event_table. PE index = x * S + y."""
    nP, cls, kidx, L = tb.n, tb.cls, tb.kidx, tb.rows
    xs = np.arange(S)
    kf = (tb.npc[cls] - 1 - kidx) if down else kidx              # the log's piece field (DOWN counts backwards)
    if not down:
        peA = xs[None, :] * S + cls[:, None]                      # A(u, c) = PE (x = u, y = c)
        peB = cls[:, None] * S + xs[None, :]                      # B(c, j) = PE (x = c, y = j)
    else:
        peA = cls[:, None] * S + xs[None, :]                      # A(u, c) = PE (x = c, y = u)
        peB = xs[None, :] * S + cls[:, None]                      # B(c, j) = PE (x = j, y = c)
    peD = cls * S + cls
    K2 = kf[:, None]
    A = (lambda e: E[e][K2, peA].astype(np.int64))
    B = (lambda e: E[e][K2, peB].astype(np.int64))
    D = (lambda e: E[e][kf, peD].astype(np.int64))
    if win is not None:                                          # the events of one window (one launch) only
        kw_, Wn_ = win
        A = (lambda e: np.where(I[e][K2, peA] // Wn_ == kw_, E[e][K2, peA], NONE).astype(np.int64))
        B = (lambda e: np.where(I[e][K2, peB] // Wn_ == kw_, E[e][K2, peB], NONE).astype(np.int64))
        D = (lambda e: np.where(I[e][kf, peD] // Wn_ == kw_, E[e][kf, peD], NONE).astype(np.int64))
    diag = (xs[None, :] == cls[:, None])
    res = dict(checks=[], consts={})
    xp = (lambda v: None if win is not None else v)              # events expected: every piece on every PE
    pk_s, pk_e = A(3), A(4)
    i5, i7, d8 = A(5), A(7), A(8)
    iss = np.where(i5 > NONE, i5, i7)
    c0, c1, a2 = B(0), B(1), B(2)
    r8, l9, b10, b11, r12 = D(8), D(9), D(10), D(11), D(12)
    ae = a2.copy()
    ae[diag] = r12
    colm = c1.copy()
    colm[diag] = l9
    # ---- every event against its floor (two clocks: they agree to about a cycle per PE row)
    ck = res["checks"]
    if evs is not None:
        ck.append(check(f"{tag}:pack_end", pk_e, evs["pack_end"], out, expect=xp(nP * S)))
        ck.append(check(f"{tag}:reduce_issue", iss, evs["issue"], out, expect=xp(nP * S)))
        dm = d8.copy()
        dm[diag] = NONE
        ck.append(check(f"{tag}:reduce_done", dm, evs["done"], out, expect=xp(nP * (S - 1))))
        ck.append(check(f"{tag}:diag_reduce_done", r8, evs["red"], out, expect=xp(nP)))
        ck.append(check(f"{tag}:diag_local_end", l9, evs["loc"], out, expect=xp(nP)))
        ck.append(check(f"{tag}:diag_multicast_issue", b10, evs["bc"], out, expect=xp(nP)))
        ck.append(check(f"{tag}:diag_multicast_done", b11, evs["bcd"], out, expect=xp(nP)))
        ck.append(check(f"{tag}:receive_done", colm, evs["col"], out, expect=xp(nP * S)))
        ck.append(check(f"{tag}:apply_end", ae, evs["apply_end"], out, expect=xp(nP * S)))
    if not consts:
        return res
    # A log put together from windows (W entries each, one launch per window): an event outside a launch's window
    # costs a few cycles less than one inside, so the launches do not run exactly alike and an interval whose two
    # events lie in different windows mixes two launches. Such intervals are taken out of everything below: every
    # time is moved by its window's number times a large constant, so they come out far too long for any minimum.
    WBIG = 1 << 26
    if W > 0 and I is not None:
        def sh(tarr, parr):
            return np.where(tarr > NONE, tarr + (parr // W) * WBIG, tarr)
        Ai = (lambda e: I[e][K2, peA].astype(np.int64))
        Bi = (lambda e: I[e][K2, peB].astype(np.int64))
        Di = (lambda e: I[e][kf, peD].astype(np.int64))
        pk_s, pk_e = sh(pk_s, Ai(3)), sh(pk_e, Ai(4))
        i5, i7, d8 = sh(i5, Ai(5)), sh(i7, Ai(7)), sh(d8, Ai(8))
        iss = np.where(i5 > NONE, i5, i7)
        c0, c1, a2 = sh(c0, Bi(0)), sh(c1, Bi(1)), sh(a2, Bi(2))
        r8, l9, b10, b11, r12 = sh(r8, Di(8)), sh(l9, Di(9)), sh(b10, Di(10)), sh(b11, Di(11)), sh(r12, Di(12))
        acr = (lambda b_, a_: int(((b_ > NONE) & (a_ > NONE) & (np.abs(b_ - a_) > WBIG // 2)).sum()))
        out(f"BOUND_WINDOW,{tag}: intervals with their two events in different windows (left out of the constants "
            f"and of the op checks): pack {acr(pk_e, pk_s)}, reduce {acr(d8, iss)}, receive {acr(c1, c0)}, "
            f"apply {acr(a2, c1)}, multicast {acr(b11, b10)}, local {acr(l9, r8)}")
    # ---- one clock: an op (pair) of nops L elements, a multicast and a receive of L words
    Lb = np.broadcast_to(L[:, None], (nP, S))
    nb = nops.T[cls]                                              # nops[u, c] for (p, u)
    ok = (d8 > NONE) & (iss > NONE)
    dur = (d8 - iss).astype(np.float64)
    need_ = np.maximum(nb * Lb - 1.0, 0.0) * fl.e
    bad = int((dur[ok] < need_[ok]).sum())
    out(f"BOUND_OP,{tag}:reduce op (issue -> done),ops={int(ok.sum())},shorter_than_(nops L - 1) e={bad}")
    res["op_bad"] = bad
    for k_, nm in ((1.0, "one op"), (2.0, "two ops")):
        m = ok & (nb == k_) & (Lb >= 256) & ~diag
        if m.sum() >= 30:
            q = (dur[m] - EV_COST) / Lb[m]
            res["consts"][f"reduce_{int(k_)}"] = dict(floor=float(q.min()), p1=float(np.percentile(q, 1)),
                                                      median=float(np.median(q)), n=int(m.sum()))
            out(f"BOUND_CONST,{tag}:reduce {nm} (issue -> done; includes the wait for the stream),per_word_min="
                f"{q.min():.3f},p1={np.percentile(q, 1):.3f},median={np.median(q):.3f},intervals={int(m.sum())}")
    m = ok & diag & (Lb >= 256)
    if m.sum() >= 30:
        q = (dur[m] - EV_COST) / Lb[m]
        res["consts"]["reduce_diag"] = dict(floor=float(q.min()), median=float(np.median(q)), n=int(m.sum()))
        out(f"BOUND_CONST,{tag}:reduce on the diagonal (issue -> done),per_word_min={q.min():.3f},"
            f"p1={np.percentile(q, 1):.3f},median={np.median(q):.3f},intervals={int(m.sum())}")
    okb = (b11 > NONE) & (b10 > NONE)
    if okb.any():
        q = (b11 - b10)[okb].astype(np.float64)
        Lq = L[okb]
        out(f"BOUND_OP,{tag}:multicast (issue -> done, diagonal),ops={int(okb.sum())},shorter_than_(L - 1) w="
            f"{int((q < (Lq - 1.0) * fl.w).sum())}")
        m = Lq >= 256
        if m.sum() >= 30:
            qq = (q[m] - EV_COST) / Lq[m]
            res["consts"]["multicast"] = dict(floor=float(qq.min()), median=float(np.median(qq)), n=int(m.sum()))
            out(f"BOUND_CONST,{tag}:multicast (issue -> done; all receivers of the lane),per_word_min={qq.min():.3f},"
                f"p1={np.percentile(qq, 1):.3f},median={np.median(qq):.3f},intervals={int(m.sum())}")
    okc = (c1 > NONE) & (c0 > NONE) & ~diag
    if okc.any():
        q = (c1 - c0)[okc].astype(np.float64)
        Lq = Lb[okc]
        out(f"BOUND_OP,{tag}:receive (issue -> done),ops={int(okc.sum())},shorter_than_(L - 1) w="
            f"{int((q < (Lq - 1.0) * fl.w).sum())}")
    # ---- constants: cycles per unit of the engine's own loops (one clock, one task)
    units_app = (tb.SL if down else tb.APP).astype(np.float64)
    units_pack = (tb.APP if down else tb.SL).astype(np.float64)
    un_a, un_p = ("slot", "nonzero") if down else ("nonzero", "slot")
    na, npk = ("unpack", "gather") if down else ("apply", "pack")
    m = (a2 > NONE) & (c1 > NONE) & ~diag
    res["consts"]["apply"] = unit_floor((a2 - c1)[m], units_app[m], un_a, out,
                                        f"{tag}:{na} (receive done -> end)", own=2 * EV_COST)
    m = (r12 > NONE) & (l9 > NONE)
    res["consts"]["root_apply"] = unit_floor((r12 - l9)[m], units_app[np.arange(nP), cls][m], un_a, out,
                                             f"{tag}:diagonal {na} (local end -> end)", lo=64, own=2 * EV_COST)
    m = (pk_e > NONE) & (pk_s > NONE)
    res["consts"]["pack"] = unit_floor((pk_e - pk_s)[m], units_pack[m], un_p, out, f"{tag}:{npk} (start -> end)")
    m = (l9 > NONE) & (r8 > NONE)
    res["consts"]["local"] = unit_floor((l9 - r8)[m], tb.local[m], "edge", out,
                                        f"{tag}:local solve (reduce done -> end)", lo=64)
    # ---- the fixed part of every task: the shortest interval between two of the model's events on one PE, less
    # the ev() calls inside it (the first one's remainder, and one more where another event can fall between)
    # one ev() call in this build: s1 issue -> s2 issue of a combined issue are consecutive calls
    ok57 = (i5 > NONE) & (i7 > NONE) & (np.abs(i7 - i5) < WBIG // 2)      # both in one window (one launch)
    ev1 = EV1
    if ok57.sum() >= 30:
        d57 = (i7 - i5)[ok57].astype(np.float64)
        ev1 = max(EV1, float(np.percentile(d57, 99)))
        res["consts"]["ev"] = dict(min=float(d57.min()), median=float(np.median(d57)), p99=float(np.percentile(d57, 99)),
                                   max=float(d57.max()), n=int(ok57.sum()))
        out(f"BOUND_CONST,{tag}:one ev() call (s1 issue -> s2 issue of a combined issue),min={d57.min():.0f},median="
            f"{np.median(d57):.0f},p99={np.percentile(d57, 99):.0f},max={d57.max():.0f},n={int(ok57.sum())},"
            f"taken_off_per_call={ev1:.0f}")

    # A fixed floor = the shortest interval between two events of one PE, less every ev() call the logged build
    # paid inside it (the entries of the PE's log between the two), less a margin. Where the interval holds a loop
    # only the intervals without units count. An interval that ends in a later task than it starts in ran at least
    # the same code (pack end -> issue, local end -> multicast issue), so one floor serves both paths; the
    # diagonal's apply is the exception (see rt0).
    AI = (lambda e: I[e][K2, peA].astype(np.int64)) if I is not None else None
    BI = (lambda e: I[e][K2, peB].astype(np.int64)) if I is not None else None
    DI = (lambda e: I[e][kf, peD].astype(np.int64)) if I is not None else None

    def fixed(name, tb_, ta_, ib_, ia_, m=None, n_ev=1, report=True):
        ok_ = (tb_ > NONE) & (ta_ > NONE) & (np.abs(tb_ - ta_) < WBIG // 2)
        if m is not None:
            ok_ = ok_ & m
        if not ok_.any():
            return None
        d_ = (tb_ - ta_)[ok_].astype(np.float64)
        calls = (ib_ - ia_)[ok_].astype(np.float64) if ib_ is not None else np.full(d_.shape, float(n_ev))
        net = d_ - calls * ev1
        k_ = int(np.argmin(net))
        v = np.floor(max(0.0, float(net.min()) - EV_MARGIN))
        r_ = dict(min=float(d_.min()), median=float(np.median(d_)), n=int(d_.size), net_min=float(net.min()),
                  calls_at_min=float(calls[k_]), calls_max=float(calls.max()), calib=float(v))
        res["consts"][name] = r_
        if report:
            out(f"BOUND_FIXED,{tag}:{name},shortest={d_.min():.0f},median={np.median(d_):.0f},n={d_.size},"
                f"shortest_less_its_ev_calls={net.min():.0f},ev_calls_there={calls[k_]:.0f},floor_used={v:.0f}")
        return r_

    if I is not None:
        i_pks, i_pke, i_c1, i_a2 = AI(3), AI(4), BI(1), BI(2)
        i_iss = np.where(i5 > NONE, AI(5), AI(7))
        i_r8, i_l9, i_b10, i_r12 = DI(8), DI(9), DI(10), DI(12)
    else:
        i_pks = i_pke = i_c1 = i_a2 = i_iss = i_r8 = i_l9 = i_b10 = i_r12 = None
    fixed("pk0", pk_e, pk_s, i_pke, i_pks, units_pack == 0, 1)
    fixed("is0", iss, pk_e, i_iss, i_pke, None, 1)
    fixed("lc0", l9, r8, i_l9, i_r8, tb.local == 0, 1)
    fixed("bc0", b10, l9, i_b10, i_l9, None, 1)
    fixed("ap0", a2, c1, i_a2, i_c1, ~diag & (units_app == 0), 2)
    # rt0, the diagonal's apply (local end -> apply end), has two paths: the multicast is issued inside, or it waits
    # for the multicast before and a later task issues it, and then the apply pays for no issue. A floor for both
    # needs an apply without nonzeros on both paths in the log; without that it is 0.
    inl = (b10 > l9) & (b10 < r12)
    un_root = units_app[np.arange(nP), cls] == 0
    ra = fixed("rt0_issue_inside", r12, l9, i_r12, i_l9, inl & un_root, 2)
    rb = fixed("rt0_issue_later", r12, l9, i_r12, i_l9, ~inl & (b10 > NONE) & un_root, 1)
    res["consts"]["rt0"] = dict(calib=min(ra["calib"], rb["calib"]) if (ra and rb) else 0.0)
    out(f"BOUND_FIXED,{tag}:rt0,floor_used={res['consts']['rt0']['calib']:.0f},paths_without_nonzeros_in_the_log="
        f"{int(bool(ra)) + int(bool(rb))},multicasts_issued_later={int((~inl & (b10 > NONE) & (r12 > NONE)).sum())}")
    # ---- travel: multicast issue on the diagonal -> receive done at the PEs d away on either side (two clocks
    # each). The sum over the two sides drops a clock skew that is linear over the lane; the difference between two
    # distances drops what does not depend on the distance (the stream's words, the receiver's task). First piece of
    # every class only: no receive before it to wait for.
    first_ = np.flatnonzero((tb.nxt if down else tb.prev) < 0)
    lat = (c1[first_] - b10[first_][:, None]).astype(np.float64)       # [first piece, PE along the lane]
    okl = (c1[first_] > NONE) & (b10[first_][:, None] > NONE) & (np.abs(lat) < WBIG / 2)
    cf = cls[first_]
    D1 = 50
    qs = []
    m1 = (cf - D1 >= 0) & (cf + D1 < S)
    # (UP only: in the DOWN half a receiver is still busy with its own UP half, and its receive is late for that)
    for d in (range(D1 + 100, S // 2) if not down else ()):
        m = m1 & (cf - d >= 0) & (cf + d < S)
        if not m.any():
            continue
        r_ = np.flatnonzero(m)
        ok_ = okl[r_, cf[r_] - d] & okl[r_, cf[r_] + d] & okl[r_, cf[r_] - D1] & okl[r_, cf[r_] + D1]
        if ok_.any():
            far = lat[r_, cf[r_] - d] + lat[r_, cf[r_] + d]
            near = lat[r_, cf[r_] - D1] + lat[r_, cf[r_] + D1]
            qs.append(((far - near) / (2.0 * (d - D1)))[ok_])
    if qs:
        q = np.concatenate(qs)
        res["consts"]["hop_multicast"] = dict(min=float(q.min()), p1=float(np.percentile(q, 1)),
                                              median=float(np.median(q)), p99=float(np.percentile(q, 99)), n=int(q.size))
        out(f"BOUND_CONST,{tag}:multicast travel per PE = ((issue -> receive done at c - d and c + d) - (the same at "
            f"c - {D1} and c + {D1})) / 2 (d - {D1}) (first piece of every class, d >= {D1 + 100}; a linear clock skew "
            f"and the fixed latency drop out),min={q.min():.3f},p1={np.percentile(q, 1):.3f},median={np.median(q):.3f},"
            f"p99={np.percentile(q, 99):.3f},samples={q.size}")
    return res


def pass_consts(E, I, mt, mpos, S, B, ev1, out, tag, W=0):
    """what a pass's own tasks cost at least in this log: its begin marker -> pack end (B partial sums) and receive
    done -> take end, each less the ev() calls inside it, the smallest over the PEs (off the diagonal for the take)"""
    xs = np.arange(S)
    g = (lambda e: E[e][0].reshape(S, S).astype(np.int64))
    gi = (lambda e: I[e][0].reshape(S, S).astype(np.int64))
    rel, rp = mt.reshape(S, S), mpos.reshape(S, S)
    r = {}

    def one(name, tb_, ta_, ib_, ia_, m):
        ok = (tb_ > NONE) & (ta_ > NONE) & m
        if W > 0:                                                # both events in one window (one launch)
            ok = ok & ((ib_ // W) == (ia_ // W))
        if not ok.any():
            return
        d_ = (tb_ - ta_)[ok].astype(np.float64)
        calls = (ib_ - ia_)[ok].astype(np.float64)
        net = d_ - calls * ev1
        v = float(np.floor(max(0.0, float(net.min()) - EV_MARGIN)))
        r[name] = dict(B=int(B), min=float(d_.min()), median=float(np.median(d_)), net_min=float(net.min()),
                       calls_max=float(calls.max()), calib=v, n=int(ok.sum()))
        out(f"BOUND_FIXED,{tag}:{name},words={int(B)},shortest={d_.min():.0f},median={np.median(d_):.0f},"
            f"n={int(ok.sum())},shortest_less_its_ev_calls={net.min():.0f},floor_used={v:.0f}")

    one("ar_pack", g(4), rel, gi(4), rp, np.ones((S, S), dtype=bool))
    one("ar_take", g(2), g(1), gi(2), gi(1), xs[:, None] != xs[None, :])
    return r


def log_stage_pass(E, S, nops, fl, evs, out, tag, I=None, win=None):
    xs = np.arange(S)
    g = (lambda e: E[e][0].reshape(S, S).astype(np.int64))       # [x, y]
    if win is not None:                                          # the events of one window (one launch) only
        kw_, Wn_ = win
        g = (lambda e: np.where(I[e][0] // Wn_ == kw_, E[e][0], NONE).reshape(S, S).astype(np.int64))
    xp = (lambda v: None if win is not None else v)
    i5, i7, d8, c1, a2, r12, pk_e = g(5), g(7), g(8), g(1), g(2), g(12), g(4)
    iss = np.where(i5 > NONE, i5, i7)
    res = dict(checks=[])
    res["checks"].append(check(f"{tag}:pack_end", pk_e, evs["issue"], out, expect=xp(S * S)))
    res["checks"].append(check(f"{tag}:reduce_issue", iss, evs["issue"], out, expect=xp(S * S)))
    res["checks"].append(check(f"{tag}:diag_reduce_done", d8[xs, xs], evs["red"], out, expect=xp(S)))
    cm = c1.copy()
    cm[xs, xs] = NONE
    res["checks"].append(check(f"{tag}:receive_done", cm, evs["col"], out, expect=xp(S * S - S)))
    tk = a2.copy()
    tk[xs, xs] = r12[xs, xs]
    res["checks"].append(check(f"{tag}:take_end", tk, evs["take"], out, expect=xp(S * S)))
    return res


def log_compare(z, tb, S, nops, fl, mode, stages, out):
    """a saved whole-grid log of one launch of `mode` against the composite floor model's events"""
    ids, pcs, t, lab, end, n_ev = load_phases(z)
    MAXK = int(tb.npc.max())
    res = dict(end_max=int(end.max()), end_median=float(np.median(end)), entries_max=int(n_ev.max()), stages={})
    # a log put together from windows: the window's entries (the build's PROF)
    W = int(z["PROF"]) if ("window_totals" in z.files and len(z["window_totals"]) > 1) else 0
    if W:
        out(f"--- the log is {len(z['window_totals'])} windows of {W} entries (one launch each: "
            f"{', '.join(str(int(v_)) for v_ in z['window_totals'])} cycles); intervals across a window's edge are left out")
    if stages is None:
        stages = [(None, None, None)] * len(stages_of(mode))
    ev1_log = EV1
    for (name, kind, arg), labels, (_, Ts, evs) in zip(stages_of(mode), stage_labels(mode), stages):
        E, I = stage_event_table(ids, pcs, t, lab, labels, MAXK if kind != "pass" else 1, want_pos=True)
        got = int((E > NONE).sum())
        out(f"--- log stage {name}: {got:,} events ({stage_event_table.taken - got:,} more entries repeat an event "
            f"of the stage)")
        res.setdefault("repeats", {})[name] = int(stage_event_table.taken - got)
        if got == 0:
            continue
        if kind == "pass":
            res["stages"][name] = log_stage_pass(E, S, nops, fl, evs, out, name) if evs is not None else {}
            mt, mpos = marker_times(ids, pcs, t, labels[0] // 8, labels[0] % 8)
            if (mt > NONE).all():
                res["stages"][name]["consts"] = pass_consts(E, I, mt, mpos, S, arg, ev1_log, out, name, W=W)
        else:
            res["stages"][name] = log_stage_solve(E, tb, S, nops, fl, evs, kind == "down", out, name, I=I, W=W)
            ev1_log = max(ev1_log, res["stages"][name].get("consts", {}).get("ev", {}).get("p99", EV1))
        # The composite's floor for a later stage starts from the floor of the stages before, far below when the
        # stage really began, so the check above cannot see a wrong wait inside the stage. The sharp check: the
        # stage's model alone, started on every PE at the instant its own log marks the stage's begin.
        if kind != "up" and evs is not None:
            mt, mpos = marker_times(ids, pcs, t, labels[0] // 8, labels[0] % 8)
            relc = np.asarray(evs["rel_in"], dtype=np.float64)   # the composite's floor of the stage's begin, [x, y]
            res["stages"][name]["begin"] = check(f"{name}:begin_marker", mt, relc.reshape(-1), out, expect=S * S)
            if W == 0 and (mt > NONE).all():
                relm = mt.reshape(S, S).astype(np.float64)
                if kind == "pass":
                    _, _, ev2 = stage_pass(S, nops, fl, arg, relm, True)
                    res["stages"][name + "@begin"] = log_stage_pass(E, S, nops, fl, ev2, out, name + "@begin")
                else:
                    _, _, ev2 = stage_solve(tb, S, nops, fl, down=True, rel=relm, want=True)
                    res["stages"][name + "@begin"] = log_stage_solve(E, tb, S, nops, fl, ev2, True, out,
                                                                    name + "@begin", consts=False)
                del ev2
            elif W > 0:
                # A log of several windows is several launches, and two launches of one step differ (by up to 1 % of
                # the step on the CS-3). Window k's events are checked against the stage's model started, on a PE
                # whose begin marker lies in window k, at that marker (the same launch), and on every other PE at
                # the composite's floor of the stage's begin (a floor in every launch, checked on the line above).
                wm = np.where(mt > NONE, mpos // W, -1)
                for kw in range(int(len(z["window_totals"]))):
                    inw = ((I // W) == kw) & (E > NONE)
                    n_in = int(inw.sum())
                    del inw
                    if n_in == 0:
                        continue
                    relk = np.where((wm == kw).reshape(S, S), mt.reshape(S, S).astype(np.float64), relc)
                    tg = f"{name}@begin[window {kw}: {n_in} events, {int((wm == kw).sum())} PEs begin in it]"
                    if kind == "pass":
                        _, _, ev2 = stage_pass(S, nops, fl, arg, relk, True)
                        res["stages"][f"{name}@begin{kw}"] = log_stage_pass(E, S, nops, fl, ev2, out, tg, I=I,
                                                                            win=(kw, W))
                    else:
                        _, _, ev2 = stage_solve(tb, S, nops, fl, down=True, rel=relk, want=True)
                        res["stages"][f"{name}@begin{kw}"] = log_stage_solve(E, tb, S, nops, fl, ev2, True, out, tg,
                                                                             I=I, consts=False, win=(kw, W))
                    del ev2
            else:
                out(f"--- log stage {name}: {int((mt <= NONE).sum())} PEs without the stage's begin marker: no sharp check")
        del E, I
    return res, end


# ------------------------------------------------------------------------------------------------
def parse_kv(s):
    out = {}
    for t_ in (s or "").split(","):
        if t_:
            k, _, v = t_.partition("=")
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", required=True)
    ap.add_argument("--cutoffs", required=True)
    ap.add_argument("--schedule", required=True, help="(pi, rnd) npz of the build (schedule.npz)")
    ap.add_argument("--S", type=int, default=755)
    ap.add_argument("--G", type=int, default=27)
    ap.add_argument("--chunk", type=int, required=True, help="the build's CHUNK")
    ap.add_argument("--modes", default="solve")
    ap.add_argument("--floors", default="cs3,physical", help="constant sets (FLOORS); 'cs3:a=15.2:p=9' overrides")
    ap.add_argument("--measured", default="", help="mode=cycles,... (the build without the log, aligned start)")
    ap.add_argument("--log", default="", help="mode=file.npz,... whole-grid event logs of the same schedule")
    ap.add_argument("--calibrate", action="store_true", help="take a, p, loc (UP stages) and g, u, loct (DOWN stages) "
                    "of the set 'cs3' from the logs given: the smallest rate each loop showed (BOUND_CALIB)")
    ap.add_argument("--run", default="", help="whole runs: kind:j0-j1:steps_per_launch[=measured cycles],... "
                    "(e.g. lz:0-95:32=12167970): the chained steps' bound (run_bound)")
    ap.add_argument("--pass-interp", action="store_true", help="pass floors for a number of words no log has: the "
                    "line between the two nearest that were logged (without it: one cycle per word)")
    ap.add_argument("--start", default="", help="ALIGN,ALIGNX,T[,D] : the build's two align parameters (1/16 "
                    "cycles), the launch handler's longest time in cycles, and (optional) D >= latest - earliest "
                    "start of a PE: the bounds on every PE's own clock")
    ap.add_argument("--floors-json", default="", help="take the floor sets of an earlier run's --json (its "
                    "calibrated constants and pass floors) instead of reading logs")
    ap.add_argument("--cones", type=int, default=48, help="rows whose cone is counted")
    ap.add_argument("--tag", default="")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    F.INTERP = bool(args.pass_interp)
    N, height = ss.load(args.file, args.cutoffs)
    sch = np.load(args.schedule, allow_pickle=True)
    pi = sch["pi"].astype(np.int64)
    rnd = sch["rnd"].astype(np.int64)
    S, G, CH = args.S, args.G, args.chunk
    K, nnz = int(N.shape[0]), int(N.nnz)
    modes = [m for m in args.modes.split(",") if m]
    measured = {k: float(v) for k, v in parse_kv(args.measured).items()}
    logs = parse_kv(args.log)
    chain, _, _ = path_bound(N, height, pi, 0.0, 1.0)
    chain = int(round(chain))
    indeg = np.diff(N.indptr)
    lvn = np.bincount(height)
    log(f"{args.tag} matrix {os.path.basename(args.file)}: {K:,} rows, {nnz:,} edges, {len(lvn)} levels, longest chain "
        f"{chain} edges, {int((indeg == 0).sum()):,} rows without inputs, widest level {int(lvn.max()):,}; schedule "
        f"{os.path.basename(args.schedule)}: {int(rnd.max()) + 1} rounds, CHUNK {CH}, S {S}, G {G}")
    out = dict(tag=args.tag, K=K, nnz=nnz, levels=int(len(lvn)), chain=chain, S=S, G=G, chunk=CH,
               rounds=int(rnd.max()) + 1, measured=measured, sets={})
    # cones: the rows with the most ancestors are near the top; a sample of the top levels and the largest found
    rng = np.random.default_rng(1)
    top = np.flatnonzero(height >= max(0, len(lvn) - 3))
    pick = top if len(top) <= args.cones else rng.choice(top, args.cones, replace=False)
    cz = cone_sizes(N, pick)
    cone_max = int(cz.max()) if len(cz) else 0
    out["cone_max"] = cone_max
    log(f"cones of {len(pick)} rows of the top levels: largest {cone_max:,} rows ({100.0 * cone_max / K:.1f}% of all), "
        f"median {int(np.median(cz)):,}")
    ed = edge_distance(N, pi)
    out["edge_class_distance"] = ed
    log(f"mesh travel of the placement: an edge spans {ed['mean']:.1f} classes on average (largest {ed['max']}; "
        f"{ed['same_class']:,} edges inside a class): {2 * ed['mean']:.1f} PEs between the two diagonals")
    lay = ss.make_layout(f"square:{S}")
    dst, src = ss.edges(N)
    P = ss.build_pieces(N, dst, src, pi, 2 * rnd, lay, CH)
    del dst, src
    tb = piece_tables(N, pi, P, S)
    nops = ops_grid(S, G)
    Rc = np.bincount(tb.cls, weights=tb.rows, minlength=S)
    log(f"pieces {tb.n:,} (at most {int(tb.npc.max())} per class), rows per class {int(Rc.min()):,} .. {int(Rc.max()):,} "
        f"(mean {K / S:,.0f}), nonzeros applied {int(tb.APP.sum()):,}, local edges {int(tb.local.sum()):,}, slots "
        f"{int(tb.SL.sum()):,}, PEs with two reduce ops {int((nops == 2).sum()):,}")
    # ledger of one solve (what moves and what is computed, from the tables)
    _, _, parts1, tot1 = engine_work(tb, S, nops, F(FLOORS["physical"]), "solve")
    el_total = float(parts1["elements"].sum())
    out["ledger"] = dict(stream_elements=el_total, link_words_multicast=float(K) * (S - 1),
                         nonzeros=float(tot1["nnz"].sum()), slots=float(tot1["slots"].sum()),
                         local_edges=float(tot1["local"].sum()), nnz_pe_max=float(tot1["nnz"].max()),
                         slots_pe_max=float(tot1["slots"].max()), rows_class_max=float(Rc.max()))
    log(f"ledger of one solve: {el_total:,.0f} stream elements handled by engines ({el_total / K:,.0f} per row), "
        f"{K * (S - 1):,} word-links of multicast, {int(tot1['nnz'].sum()):,} nonzeros applied (busiest PE "
        f"{int(tot1['nnz'].max()):,}), {int(tot1['slots'].sum()):,} slots packed (busiest PE {int(tot1['slots'].max()):,})")
    if args.calibrate and logs:
        cal, arp, art = {}, {}, {}
        f0 = F(FLOORS["cs3"])
        for mode, path in logs.items():
            log(f"--- constants from {path} ({mode})")
            res, _ = log_compare(np.load(path, allow_pickle=True), tb, S, nops, f0, mode, None, log)
            for (name, kind, arg) in stages_of(mode):
                c = res["stages"].get(name, {}).get("consts", {})
                if kind == "pass":
                    for ck_, tab in (("ar_pack", arp), ("ar_take", art)):
                        if ck_ in c:
                            tab[int(arg)] = min(tab.get(int(arg), 1e18), float(c[ck_]["calib"]))
                    continue
                keys = dict(apply="a", pack="p", local="loc") if kind == "up" else dict(apply="u", pack="g", local="loct")
                keys.update({k_: (k_ if kind == "up" else "d" + k_) for k_ in FIX_UP})
                for ck_, fk in keys.items():
                    if "calib" in c.get(ck_, {}):
                        cal[fk] = min(cal.get(fk, 1e9), float(c[ck_]["calib"]))
        # A lower envelope taken inside a solve can sit above the loop's own cost (streams of the same PE overlap
        # the main thread). Where the loop was timed alone (opbench: the apply 17.000 per
        # nonzero, the pack 7.000 per slot) the floor is at most that; DOWN's two loops were not timed alone and
        # take 5 % off the envelope (UP's envelopes sit 1.1 % and 3.2 % above the isolated costs).
        capped = []
        for k_, top in ISOLATED.items():
            if k_ in cal and cal[k_] > top:
                capped.append(f"{k_} {cal[k_]:g} -> {top:g}")
                cal[k_] = top
        for k_ in ("g", "u"):
            if k_ in cal:
                v_ = float(np.floor(cal[k_] / 0.99 * 0.95 * 10.0) / 10.0)
                capped.append(f"{k_} {cal[k_]:g} -> {v_:g} (not timed alone: 5 % off)")
                cal[k_] = v_
        if capped:
            log("BOUND_CALIB_CAP," + "; ".join(capped))
        for k_, v_ in cal.items():
            FLOORS["cs3"][k_] = v_
        if "loc" not in cal:
            FLOORS["cs3"]["loc"] = 1.0                # no local edges in the log: not measured, the physical floor
        if "loct" not in cal:
            FLOORS["cs3"]["loct"] = 1.0
        FLOORS["cs3"]["arp"], FLOORS["cs3"]["art"] = arp, art
        out["calibrated"] = dict(cal, pass_pack={str(k_): v_ for k_, v_ in arp.items()},
                                 pass_take={str(k_): v_ for k_, v_ in art.items()})
        log("BOUND_CALIB," + ",".join(f"{k_}={v_:g}" for k_, v_ in sorted(cal.items()))
            + " -> cs3: " + str(F(FLOORS["cs3"])))
    if args.floors_json:
        for name_, st_ in json.load(open(args.floors_json))["sets"].items():
            if ":" not in name_:
                FLOORS[name_] = dict(st_["floors"])
        log(f"floor sets from {args.floors_json}")
    start = tuple(float(v) for v in args.start.split(",")) if args.start else None
    spread = None
    if start:
        spread = start[3] if len(start) > 3 else None
        start = start[:3]
        late, wait = start_late(S, start)
        out["start"] = dict(ALIGN16=start[0], ALIGNX16=start[1], handler=start[2], poll=POLL,
                            late_pes=int((late > POLL).sum()), late_max=float(late.max()), spread=spread)
    sets = []
    for spec in args.floors.split(","):
        name, *ov = spec.split(":")
        d = dict(FLOORS[name])
        for o in ov:
            k, v = o.split("=")
            d[k] = float(v)
        sets.append((spec, F(d)))
    first = True
    for sname, fl in sets:
        log(f"=== floors {sname}: {fl}")
        rs = dict(floors=fl.d(), modes={})
        L1, f_up, info = path_bound(N, height, pi, fl.h, min(fl.a, fl.loc), want_path=True)
        L1h, _, infoh = path_bound(N, height, pi, fl.h, 0.0, want_path=True)
        L1d = None
        for mode in modes:
            m = measured.get(mode)
            rat = (lambda v: f" ({m / v:.2f}x)" if m and v > 0 else "")
            st = stages_of(mode)
            r = {}
            if any(s[1] == "down" for s in st):
                if L1d is None:
                    L1d = path_bound_down(N, height, pi, fl.h, min(fl.g, fl.loct), f_up)
                r["P1"] = L1d
            else:
                r["P1"] = L1
            r.update(P1_up=L1, P1_travel_only=L1h, P1_edges=info["edges"], P1_class_distance=info["class_distance"],
                     P1_travel_only_class_distance=infoh["class_distance"])
            stream, mainw, parts, _ = engine_work(tb, S, nops, fl, mode)
            work = np.maximum(stream, mainw)
            sx, sy = np.unravel_index(int(np.argmax(stream)), stream.shape)
            mx_, my_ = np.unravel_index(int(np.argmax(mainw)), mainw.shape)
            r.update(P2=float(work.max()), P2_stream=float(stream.max()), P2_stream_pe=[int(sx), int(sy)],
                     P2_main=float(mainw.max()), P2_main_pe=[int(mx_), int(my_)],
                     P2_stream_mean=float(stream.mean()), P2_main_mean=float(mainw.mean()),
                     P2_main_parts={k: float(v[mx_, my_]) for k, v in parts.items() if k != "elements"},
                     P2_sum_max=float((stream + mainw).max()))
            fins = []
            T3, stg = composite(tb, S, nops, fl, mode, want=(first and mode in logs), fin_out=fins)
            r["P3"] = T3
            r["P3_stages"] = [(nm, Ts) for nm, Ts, _ in stg]
            for key in ("h", "w", "e", "a", "p"):
                d = fl.d()
                d[key] = 0.0
                if key == "a":
                    d["g"] = d["loc"] = d["loct"] = 0.0
                if key == "p":
                    d["u"] = 0.0
                r[f"P3_without_{key}"] = composite(tb, S, nops, F(d), mode)[0]
            ub = universal(K, nnz, chain, cone_max, S, nops, fl, mode)
            r.update(ub)
            r["P"] = max(r["P1"], r["P2"], r["P3"], r["U"])       # U holds for every class map, ours too
            r["measured"] = m
            rs["modes"][mode] = r
            log(f"--- {mode}{'' if not m else f': measured {m:,.0f} cycles'}")
            log(f"  OUR PLACEMENT   P1 path {r['P1']:,.0f}{rat(r['P1'])}  [UP: {L1:,.0f} over {info['edges']} edges and "
                f"{info['class_distance']} classes; travel alone {L1h:,.0f} over {infoh['class_distance']} classes]")
            log(f"                  P2 busiest PE {r['P2']:,.0f}{rat(r['P2'])}: op-words {r['P2_stream']:,.0f} at PE "
                f"({sx}, {sy}) (mean PE {r['P2_stream_mean']:,.0f}); main thread {r['P2_main']:,.0f} at PE ({mx_}, {my_}) "
                f"(" + ", ".join(f"{k} {v:,.0f}" for k, v in r["P2_main_parts"].items())
                + f"; mean PE {r['P2_main_mean']:,.0f}); [both on one resource would be {r['P2_sum_max']:,.0f}]")
            log(f"                  P3 kernel events {r['P3']:,.0f}{rat(r['P3'])}  [after each stage: "
                + ", ".join(f"{nm} {Ts:,.0f}" for nm, Ts in r["P3_stages"]) + "]")
            log(f"                     without hops {r['P3_without_h']:,.0f}, stream words {r['P3_without_w']:,.0f}, "
                f"engine elements {r['P3_without_e']:,.0f}, updates {r['P3_without_a']:,.0f}, packs "
                f"{r['P3_without_p']:,.0f}")
            log(f"                  => P = {r['P']:,.0f}{rat(r['P'])}")
            log(f"  ALL PLACEMENTS  U_diag {ub['U_diag']:,.0f}  U_stream {ub['U_stream']:,.0f}  U_main {ub['U_main']:,.0f}  "
                f"U_depth {ub['U_depth']:,.0f}  U_dist {ub['U_dist']:,.0f}"
                + (f"  + all-reduce travel {ub['U_allreduce_ours']:,.0f} (any reduce on the mesh: "
                   f"{ub['U_allreduce_any']:,.0f})" if ub["U_allreduce_ours"] else "")
                + f"  => U = {ub['U']:,.0f}{rat(ub['U'])}")
            log(f"  MACHINE         one cycle per update: work {ub['M_work']:,.0f}, chain {ub['M_depth']:,.0f}")
            if start:
                fin = fins[0]
                lx, ly = np.unravel_index(int(np.argmax(fin)), fin.shape)
                own = fin - late
                ox, oy = np.unravel_index(int(np.argmax(own)), own.shape)
                p3o = float(own.max())
                # P2 and the solve halves of U are one PE's own work (after its own start); a pass's travel is a path
                u_own = ub["U"] if not any(s_[1] == "pass" for s_ in st) else ub["U"] - float(late.max())
                r.update(P3_own=p3o, P_own=max(r["P2"], p3o), U_own=u_own, P3_last_pe=[int(lx), int(ly)],
                         P3_last_pe_wait=float(wait[lx, ly]), P3_last_pe_late=float(late[lx, ly]))
                if spread is not None:
                    has_pass = any(s_[1] == "pass" for s_ in st)
                    u_any = (ub["U"] - spread) if has_pass else max(ub["U_diag"], ub["U_stream"], ub["U_main"],
                                                                    ub["U"] - spread)
                    p_any = max(r["P2"], r["P3"] - spread, u_any)
                    r.update(P_any=p_any, U_any=u_any, spread=spread)
                    log(f"  ANY START       starts at most {spread:,.0f} cycles apart: every PE's (end - own start) "
                        f">= its floor - {spread:,.0f}; one PE's own work (P2, the diagonal's op-words) needs no "
                        f"correction  => P {p_any:,.0f}{rat(p_any)}, U {u_any:,.0f}{rat(u_any)}")
                log(f"  WAIT FORMULA    (if the wait makes up for the launch wave exactly) "
                    f"{out['start']['late_pes']:,} PEs wait less than the handler's {start[2]:,.0f} "
                    f"cycles and start up to {late.max() - POLL:,.0f} after the others (+ {POLL:.0f} everywhere: the "
                    f"wait's poll); P3's last PE ({lx}, {ly}) waits {wait[lx, ly]:,.0f}: "
                    f"{'it starts with the others' if late[lx, ly] <= POLL else 'it is one of them'}; max over PEs of "
                    f"(P3's end - late) = {p3o:,.0f} at PE ({ox}, {oy})  => P {r['P_own']:,.0f}"
                    f"{rat(r['P_own'])}, U {u_own:,.0f}{rat(u_own)}")
            if first and mode in logs:
                z = np.load(logs[mode], allow_pickle=True)
                log(f"--- the chip's log {logs[mode]} against P3's events (floors {sname})")
                res, end = log_compare(z, tb, S, nops, fl, mode, stg, log)
                r["log"] = dict(end_max=res["end_max"], entries_max=res["entries_max"],
                                stages={k: dict(checks=v.get("checks"), consts=v.get("consts"), op_bad=v.get("op_bad"))
                                        for k, v in res["stages"].items()})
                endg = end.reshape(S, S).astype(np.float64)       # P2 on every PE: no PE ended before its work
                short = int((endg < work).sum())
                us, um = stream / np.maximum(endg, 1.0), mainw / np.maximum(endg, 1.0)
                ua = (stream + mainw) / np.maximum(endg, 1.0)
                r["log"].update(P2_pes_below=short, P2_stream_share_max=float(us.max()),
                                P2_main_share_max=float(um.max()), P2_sum_share_max=float(ua.max()))
                log(f"  P2 on every PE: {short} of {S * S:,} PEs ended before their floor; share of the PE's own time: "
                    f"op-words median {np.median(us):.3f} max {us.max():.3f}, main thread median {np.median(um):.3f} max "
                    f"{um.max():.3f}, both added median {np.median(ua):.3f} max {ua.max():.3f}; the log's end "
                    f"{res['end_max']:,} cycles (with the log's own cost)")
            del stg
        for spec in [v for v in args.run.split(",") if v]:
            spec, _, mrun = spec.partition("=")
            kind, rng, per = spec.split(":")
            j0, j1 = (int(v) for v in rng.split("-"))
            rb = run_bound(tb, S, nops, fl, kind, j0, j1, int(per))
            if F.INTERP:                                         # ... and with only the pass floors a log showed
                F.INTERP = False
                rb["total_no_interp"] = run_bound(tb, S, nops, fl, kind, j0, j1, int(per))["total"]
                F.INTERP = True
            if start:                                            # every launch has its own start
                rb["total_own"] = rb["total"] - rb["launches"] * float(late.max())
                if spread is not None:
                    rb["total_any"] = rb["total"] - rb["launches"] * spread
            ub1 = universal(K, nnz, chain, cone_max, S, nops, fl, "mirror")
            rb["U_work"] = rb["steps"] * ub1["U_diag"]       # the fullest diagonal's op-words add up over the steps
            rb["measured"] = float(mrun) if mrun else None
            rs.setdefault("runs", {})[spec] = rb
            rr = (lambda v: f" ({float(mrun) / v:.2f}x)" if mrun and v > 0 else "")
            log(f"--- run {spec}: {rb['steps']} steps in {rb['launches']} launches"
                + (f", measured {float(mrun):,.0f} cycles" if mrun else ""))
            log(f"  OUR PLACEMENT   chained steps (P3 of every step, the next from the first PE's end) "
                f"{rb['total']:,.0f}{rr(rb['total'])}  [steps alone, added: {rb['sum_last_pe']:,.0f}; first step "
                f"{rb['step_first']:,.0f}, last {rb['step_last']:,.0f}]"
                + (f"  [pass floors only for the numbers of words a log has, one cycle per word for the others: "
                   f"{rb['total_no_interp']:,.0f}{rr(rb['total_no_interp'])}]" if "total_no_interp" in rb else "")
                + (f"  [any start, less the starts' spread for every launch: {rb['total_any']:,.0f}"
                   f"{rr(rb['total_any'])}]" if "total_any" in rb else "")
                + (f"  [wait formula, less the latest start of every launch: {rb['total_own']:,.0f}"
                   f"{rr(rb['total_own'])}]" if "total_own" in rb else ""))
            log(f"  ALL PLACEMENTS  the fullest diagonal's op-words, every step: {rb['U_work']:,.0f}{rr(rb['U_work'])}")
        out["sets"][sname] = rs
        first = False
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fo:
            json.dump(out, fo, indent=1, default=float)
    print("BOUND_JSON," + json.dumps(out, default=float))


if __name__ == "__main__":
    main()
