#!/usr/bin/env python3
"""
dld_profile.py — host-only time and memory profile of a DLD schedule (no SDK), from the sched_study event model.

Time: walks the critical path back from the last piece and splits T into the model's cost terms
    hop_fixed   L0 per dependency hop (pack, task switches, segment fill)
    distance    column multicast + row reduce transit, proportional to the class distance |π(i) - π(j)|
    apply       @map of the critical column piece on the PE that holds its nonzeros (C_MAP per nonzero)
    stream      the critical piece's own row reduce (c_lane per row)
    piece_fixed o per piece
    local       diagonal local solve (c_loc per same-piece edge)
    out         multicast stream of the finished piece (c_out per row)
    lane_wait   a critical piece waited for its lane (the previous piece of its class): that piece's stream + o
and prints the same per round. "Oracle" runs zero one term at a time on the SAME schedule: an estimate of the headroom
in that term (not a bound: a different placement also changes rounds and piece sizes).

Memory: bytes per PE by component (dld_plan.bytes_per_pe formula as in sched_study.memory) and how far the mean PE is
below the padded maximum (every PE allocates the grid-wide maxima).

  python3 dld_profile.py --file ../../chr21_red8_A.npz --cutoffs ../../chr21_red8_cutoffs.npy --scheds tail,center:256:128:32
  python3 dld_profile.py ... --schedule sched.npz            # a (pi, rnd) file (sched_study / dld_autoplan / dld_place)
"""
import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import sched_study as ss                                            # noqa: E402

TERMS = ("hop_fixed", "distance", "apply", "stream", "piece_fixed", "local", "out", "lane_wait")


def critical_profile(P, lay, L0, o, c1, cs, c_loc=20.0, c_out=1.1):
    """Returns (T, totals by term, per-step list). A step is one piece on the critical path, last piece first."""
    c_lane = c1 * lay.load * cs
    n = P.n
    avail = np.zeros(n)
    done_t = np.zeros(n)
    lane_free = np.zeros(lay.n_lanes)
    prev_lane = np.full(lay.n_lanes, -1, dtype=np.int64)
    why = np.full(n, -1, dtype=np.int64)          # dependency index (into dep arrays) that bound, or -1
    lane_prev = np.full(n, -1, dtype=np.int64)    # lane predecessor if the lane bound, else -1
    ptr, dq = P.dep_ptr, P.dep_q
    dlat = P.dep_lat + ss.C_MAP * P.dep_app
    for p in P.order:
        a, b = ptr[p], ptr[p + 1]
        ready, arg = 0.0, -1
        if b > a:
            v = avail[dq[a:b]] + dlat[a:b]
            k = int(np.argmax(v))
            ready, arg = v[k] + L0, a + k
        ln = P.lane[p]
        if lane_free[ln] > ready:
            lane_prev[p] = prev_lane[ln]
            st = lane_free[ln]
        else:
            why[p] = arg
            st = ready
        d = st + c_lane * P.rows[p] + o
        lane_free[ln] = d
        prev_lane[ln] = p
        done_t[p] = d
        avail[p] = d + c_loc * P.loc[p] + c_out * P.rows[p]
    T = float(avail.max())
    tot = dict.fromkeys(TERMS, 0.0)
    steps = []
    p = int(np.argmax(avail))
    via_lane = False                               # reached p as the lane predecessor of a critical piece
    while p >= 0:
        s = dict(piece=p, cls=int(P.cls[p]), grp=int(P.grp[p]), rows=int(P.rows[p]), loc=int(P.loc[p]),
                 stream=c_lane * P.rows[p], piece_fixed=o, local=0.0, out=0.0, hop_fixed=0.0, distance=0.0, apply=0.0,
                 lane_wait=0.0, bound="start", dist_classes=0, apps=0, src_cls=-1)
        if via_lane:                               # the waiting piece saw done(p), not avail(p)
            s["lane_wait"] = s["stream"] + s["piece_fixed"]
            s["stream"] = s["piece_fixed"] = 0.0
        else:
            s["local"] = c_loc * P.loc[p]
            s["out"] = c_out * P.rows[p]
        if lane_prev[p] >= 0:
            s["bound"] = "lane"
            nxt, via_lane = int(lane_prev[p]), True
        elif why[p] >= 0:
            k = int(why[p])
            s["bound"] = "dep"
            s["hop_fixed"] = L0
            s["distance"] = float(P.dep_lat[k])
            s["apply"] = float(ss.C_MAP * P.dep_app[k])
            s["apps"] = int(P.dep_app[k])
            s["src_cls"] = int(P.cls[dq[k]])
            s["dist_classes"] = abs(s["src_cls"] - s["cls"])
            nxt, via_lane = int(dq[k]), False
        else:
            nxt = -1
        for t in TERMS:
            tot[t] += s[t]
        steps.append(s)
        p = nxt
    return T, tot, steps


def pack_check(N, pi, P, lay, steps):
    """The kernel packs piece p on every PE of its row with an @map over that PE's slots of p (pe_program.csl
    pack_chunk); the model folds this into L0. For every dependency step of the critical path: slots of the piece on the
    critical PE (column = the class of the binding input) against the median PE of the same row. Returns
    (extra slots summed over the path, list of (slots on the critical PE, median))."""
    indptr, indices = N.indptr, N.indices
    out, extra = [], 0
    for s in steps:
        if s["bound"] != "dep":
            continue
        rows = np.flatnonzero(P.piece_of_row == s["piece"])
        lens = indptr[rows + 1] - indptr[rows]
        idx = np.concatenate([indices[indptr[r]:indptr[r + 1]] for r in rows]) if len(rows) else np.zeros(0, np.int64)
        rid = np.repeat(np.arange(len(rows)), lens)
        same = P.piece_of_row[idx] == s["piece"]                  # same-piece edges are local, not slots
        key = np.unique(rid[~same].astype(np.int64) * lay.n_classes + pi[idx[~same]])
        per_cls = np.bincount(key % lay.n_classes, minlength=lay.n_classes)
        crit, med = int(per_cls[s["src_cls"]]), float(np.median(per_cls))
        out.append((crit, med))
        extra += crit - med
    return extra, out


def oracle(P, lay, L0, o, c1, cs, zero):
    """T with some terms zeroed on the same pieces. zero: subset of {distance, apply, hop_fixed, piece_fixed}."""
    lat, app = P.dep_lat, P.dep_app
    try:
        if "distance" in zero:
            P.dep_lat = np.zeros_like(lat)
        if "apply" in zero:
            P.dep_app = np.zeros_like(app)
        return ss.simulate(P, lay, 0.0 if "hop_fixed" in zero else L0, 0.0 if "piece_fixed" in zero else o, c1, cs=cs)
    finally:
        P.dep_lat, P.dep_app = lat, app


def memory_profile(N, dst, src, pi, P, lay, CHUNK, colbuf=2, valued=False):
    """Bytes per PE by component (same formula as sched_study.memory) + the per-PE distribution behind the maxima."""
    K = N.shape[0]
    pd, ps = P.piece_of_row[dst], P.piece_of_row[src]
    nl = pd != ps
    pe = lay.gamma[pi[src[nl]]] * lay.R + lay.rho[pi[dst[nl]]]
    nnz = np.bincount(pe, minlength=lay.pes)
    slots = np.unique(pe * np.int64(K) + dst[nl]) // K
    ns = np.bincount(slots, minlength=lay.pes)
    ch_lane = np.bincount(P.lane, minlength=lay.n_lanes)
    ch_col = np.bincount(lay.gamma[P.cls], minlength=lay.C)
    MAX_CH = int(max(ch_lane.max(), ch_col.max()))
    NR = len(np.unique(P.grp))
    root_pe = lay.gamma[P.cls] * lay.R + lay.rho[P.cls]
    locpe = np.bincount(root_pe, weights=P.loc, minlength=lay.pes)
    MAX_LOC = int(locpe.max())
    mx_nnz, mx_slot = int(nnz.max()), int(ns.max())
    comp = dict(
        row_buffers=2 * CHUNK * 4,
        col_buffers=colbuf * CHUNK * 4,
        fifo=128,
        nnz_tables=2 * mx_nnz * 4 + (mx_nnz * 4 if valued else 0),
        slots=2 * mx_slot * 4,
        chunk_tables=3 * (MAX_CH + 1) * 4 + 3 * MAX_CH * 4 + (1 + 2 * 4 + MAX_CH + 1) * 4,
        rounds=2 * NR * 4,
        local=MAX_LOC * 4 * (2 if valued else 1),
        misc=3 * (2 + 64) * 4,
    )
    total = sum(comp.values())
    q = lambda a: [int(x) for x in np.percentile(a, [50, 90, 99, 100])]            # noqa: E731
    dist = dict(nnz_mean=float(nnz.mean()), nnz_p50_90_99_max=q(nnz), slots_mean=float(ns.mean()),
                slots_p50_90_99_max=q(ns), MAX_CH=MAX_CH, ch_lane_mean=float(ch_lane.mean()), NR=NR, MAX_LOC=MAX_LOC,
                loc_diag_mean=float(locpe[np.unique(root_pe)].mean()))
    # what a PE at the mean would need: the padding every PE pays for the worst one
    mean_tables = 2 * nnz.mean() * 4 + 2 * ns.mean() * 4
    dist["padding_bytes"] = float(comp["nnz_tables"] + comp["slots"] - mean_tables)
    return total, comp, dist


def report(name, N, dst, src, pi, g, lay, chunk, L0, o, c1, cs, colbuf=2, fch=None, rounds_table=True):
    P = ss.build_pieces(N, dst, src, pi, g, lay, chunk, fch)
    T, tot, steps = critical_profile(P, lay, L0, o, c1, cs)
    hops = sum(1 for s in steps if s["bound"] == "dep")
    lanes = sum(1 for s in steps if s["bound"] == "lane")
    print(f"\n=== {name}: model T {T:,.0f} cycles, CHUNK {chunk}, {P.n:,} pieces, critical path {hops} hops + {lanes} lane waits")
    print("  time by term: " + "  ".join(f"{t} {tot[t]:,.0f} ({100 * tot[t] / T:.1f}%)" for t in TERMS if tot[t]))
    comm = tot["hop_fixed"] + tot["distance"] + tot["apply"]
    print(f"  grouped: between pieces (fixed + distance + apply) {100 * comm / T:.1f}%   row reduce of critical pieces "
          f"(stream + per piece) {100 * (tot['stream'] + tot['piece_fixed'] + tot['lane_wait']) / T:.1f}%   "
          f"diagonal (local + out) {100 * (tot['local'] + tot['out']) / T:.1f}%")
    for zero in (("distance",), ("apply",), ("distance", "apply"), ("distance", "apply", "hop_fixed", "piece_fixed")):
        To = oracle(P, lay, L0, o, c1, cs, zero)
        print(f"  oracle, zero {'+'.join(zero):40s} T {To:10,.0f} ({100 * (To / T - 1):+.1f}%)")
    if rounds_table:
        print("  critical path, first piece first:")
        print("    grp  class   rows  bound  from  dist  fixed distance  apply stream+o  local+out   cum")
        cum = 0.0
        for s in reversed(steps):
            cum += sum(s[t] for t in TERMS)
            print(f"    {s['grp']:3d}  {s['cls']:5d}  {s['rows']:5d}  {s['bound']:5s} {s['src_cls']:5d} {s['dist_classes']:5d} "
                  f"{s['hop_fixed']:6.0f} {s['distance']:8.0f} {s['apply']:6.0f} "
                  f"{s['stream'] + s['piece_fixed'] + s['lane_wait']:8.0f} {s['local'] + s['out']:10.0f} {cum:9,.0f}")
    extra, pk = pack_check(N, pi, P, lay, steps)
    print(f"  pack check (not in the model): slots of the critical piece on the critical PE vs the median PE of its row, "
          f"per hop: " + " ".join(f"{a}/{b:.0f}" for a, b in reversed(pk)))
    print(f"    extra slots over the path {extra:+.0f} -> about {16.08 * extra:+,.0f} cycles at 16 cycles per slot "
          f"({100 * 16.08 * extra / T:+.1f}% of T)")
    total, comp, dist = memory_profile(N, dst, src, pi, P, lay, chunk, colbuf)
    print(f"  memory: {total:,} bytes per PE (every PE allocates the grid-wide maxima), colbuf {colbuf}")
    print("    " + "  ".join(f"{k} {v:,} ({100 * v / total:.0f}%)" for k, v in comp.items()))
    print(f"    nnz per PE mean {dist['nnz_mean']:.0f}, p50/p90/p99/max {dist['nnz_p50_90_99_max']}; slots mean "
          f"{dist['slots_mean']:.0f}, p50/p90/p99/max {dist['slots_p50_90_99_max']}; chunks per lane max {dist['MAX_CH']} "
          f"(mean {dist['ch_lane_mean']:.1f}); rounds {dist['NR']}; local edges per diagonal max {dist['MAX_LOC']} "
          f"(mean {dist['loc_diag_mean']:.1f})")
    print(f"    padding to the worst PE: {dist['padding_bytes']:,.0f} bytes of the nnz + slot tables "
          f"({100 * dist['padding_bytes'] / total:.0f}% of the PE)")
    return T, tot, total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", required=True)
    ap.add_argument("--cutoffs", required=True)
    ap.add_argument("--layout", default="square:755")
    ap.add_argument("--scheds", default="tail,center:256:128:32")
    ap.add_argument("--schedule", default=None, help="comma list of (pi, rnd) npz files to profile as well")
    ap.add_argument("--chunks", default="1024")
    ap.add_argument("--colbuf", type=int, default=2)
    _pc = ss.PLACER_CONSTS["sdk210"]                          # the placer's default set (dld_place.py --consts)
    ap.add_argument("--c1", default=_pc["c1"])
    ap.add_argument("--L0", type=float, default=_pc["L0"])
    ap.add_argument("--o", type=float, default=_pc["o"])
    ap.add_argument("--cs", type=float, default=_pc["cs"])
    ap.add_argument("--skew", type=float, default=7.6)
    ap.add_argument("--no-rounds", action="store_true")
    args = ap.parse_args()
    N, height = ss.load(args.file, args.cutoffs)
    dst, src = ss.edges(N)
    NT = N.T.tocsr()
    ss.C_MAP = 18.08 if args.c1 == "r3_210" else 16.08
    c1 = ss.C1[args.c1]
    lay = ss.make_layout(args.layout)
    ss.LAUNCH_SKEW = args.skew
    ss.CTX.update(dst=dst, src=src, chunk=1024, L0=args.L0, o=args.o, cs=args.cs, c1=c1)
    ss.log(f"matrix {args.file}: {N.shape[0]:,} rows, {N.nnz:,} edges, {int(height.max()) + 1} levels; {lay}")
    todo = []
    for spec in [s for s in args.scheds.split(",") if s]:
        pi, g, r, info, fch = ss.schedule(N, NT, height, lay, spec)
        todo.append((spec, pi, g, fch))
    for fn in [f for f in (args.schedule or "").split(",") if f]:
        d = np.load(fn)
        todo.append((os.path.basename(fn), d["pi"].astype(np.int64), 2 * d["rnd"].astype(np.int64), None))
    for name, pi, g, fch in todo:
        for ch in [int(x) for x in args.chunks.split(",")]:
            report(name, N, dst, src, pi, g, lay, ch, args.L0, args.o, c1, args.cs, args.colbuf, fch, not args.no_rounds)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
