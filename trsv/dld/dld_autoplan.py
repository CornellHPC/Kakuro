#!/usr/bin/env python3
"""
dld_autoplan.py — choose a DLD schedule (class map π + round per row) automatically with the calibrated model of
sched_study.py, so the user never toggles placement options by hand. Host only; writes a file compile_dld.py
--schedule can read.

Pipeline:
  1. matrix: --file A.npz --cutoffs c.npy [--contract]   (or --grg x.grg [--fill F]: grg_to_adj.py, grg_rhs.py and
     grg_reduce.py are run first, outputs cached next to --work)
  2. candidates (square S x S DLD layout):
       tail                today's default (tail packing), always evaluated, the fallback answer
       levels              Mikado's wavefront (every edge advances a round)
       center:T:TGT:WMIN   heights with < T rows per class in a centred class window (rows/TGT wide, >= WMIN)
       growcap:R[:CAPL]    tail packing from the first height with < R rows per class, with a cap of CAPL local edges per
                           diagonal (local solve = 20 cycles/edge, serial on one PE) and per (class, round)
       cluster:T:MAXR[:MODE]  the thin-cluster map: rows of heights with < T rows per class are grouped by size-capped
                           union-find over thin -> thin edges (merge while 20 * internal edges <= 0.5 * 4.3k * level span
                           and rows <= MAXR); each group goes to one class (MODE spread = least-loaded class, center =
                           least-loaded class of a centred window), so its internal edges are solved on one diagonal
                           inside a round instead of costing rounds
       X@Y                 X on top of the class map of Y (growcap / cluster on center)
       place:LAM[:BETA[:SWEEPS]]  dld_place.py: every row placed near its consecutive-level neighbours (bandwidth-style
                           ordering + slack-budgeted sweeps + apply spread), rounds = levels, no local edges. Not in the
                           default list (docs/design/placement.md)
       fill:...@Y          sched_study's model-guided filler packing (experimental, only with --allow-fill)
  3. every candidate is built into pieces exactly like dld_plan (rows of one (class, round) in index order, cut at
     CHUNK) and timed by sched_study.simulate (constants r3_140 by default: L0 848, o 214, cs 1.504, @map 16.08,
     fitted on CS-3 chr21 fill 8, held out within 1-8 %); bytes per PE as dld_plan.bytes_per_pe + colbuf 2 + FIFO
  4. constraints: rows without inputs in round 0 (--b-sources), legality r(i) >= r(j) + [π(j) != π(i)], bytes per PE
     <= --budget, local edges per diagonal <= --cap-loc
  5. selection: the fastest feasible candidate if it beats tail by more than --noise (default 8 %, the model's held-out
     error on schedule changes), else tail
  6. output: --out schedule.npz (pi, rnd int32 per row in the planner's row order, + spec, model numbers, constants);
     --placement p.npz: per-nonzero placement from dld_plan.plan_dld on the chosen schedule

  python3 dld_autoplan.py --file ../../chr21_red8_A.npz --cutoffs ../../chr21_red8_cutoffs.npy --out sched_chr21.npz
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
import sched_study as ss                                            # noqa: E402
from dld_plan import rounds_for, plan_dld, bytes_per_pe              # noqa: E402

T0 = time.perf_counter()
CONSTANTS = {
    # fitted on CS-3 r3 k3 chr21 fill 8, SDK 1.4.0 (114,823 cycles); held out: chr21 aliases -1.1 %, chr1 aliases +8.3 %
    "r3_140": dict(L0=848.0, o=214.0, cs=1.504, c1=3.16 / 3, c_map=16.08),
    # refit on 14 CS-3 runs of chr21 that vary piece size, schedule and grid (mean error 1.0 %); held out:
    # chr1 tail at CHUNK 512 / 1024 within 0.5 %, chr1 placement 5-7 % too fast. Use this set when CHUNK varies.
    "r3_1125": dict(L0=448.7, o=802.3, cs=1.2024, c1=3.16 / 3, c_map=16.08),
    # with sched_study.LAUNCH_SKEW = 7.6 (set it before simulate): the joint refit, dld_place.py default
    "r3_1125s": dict(L0=1.1, o=883.4, cs=1.2900, c1=3.16 / 3, c_map=16.08),
}
ROUND_COST = 4300.0          # cycles of one wide thin round on 755^2 (HW r3 chr21: ~4.2-4.5 k)
C_LOC = 20.0                 # local solve cycles per edge


def log(msg):
    print(f"[{time.perf_counter() - T0:6.1f}s] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------
# input
# ------------------------------------------------------------------------------------------------
def prepare_grg(grg, fill, work):
    """.grg -> level-ordered adjacency (grg_to_adj.py), b and pygrgl reference (grg_rhs.py), optional exact reduction
    (grg_reduce.py --fill F). Returns (A.npz, cutoffs.npy). Existing outputs are reused."""
    os.makedirs(work, exist_ok=True)
    base = os.path.join(work, os.path.splitext(os.path.basename(grg))[0])
    tdir = os.path.dirname(_HERE)
    if not os.path.exists(base + "_A.npz"):
        subprocess.run([sys.executable, os.path.join(tdir, "grg_to_adj.py"), grg, "--out", base], check=True)
    if fill is None:
        return base + "_A.npz", base + "_cutoffs.npy"
    if not os.path.exists(base + "_rhs.npz"):
        subprocess.run([sys.executable, os.path.join(tdir, "grg_rhs.py"), grg, "--prefix", base], check=True)
    out = base + "_red"
    if not os.path.exists(f"{out}{fill}_A.npz"):
        subprocess.run([sys.executable, os.path.join(tdir, "grg_reduce.py"), "--prefix", base, "--out", out,
                        "--fill", str(fill)], check=True)
    return f"{out}{fill}_A.npz", f"{out}{fill}_cutoffs.npy"


# ------------------------------------------------------------------------------------------------
# class maps added here (the others come from sched_study.schedule)
# ------------------------------------------------------------------------------------------------
def growcap_classes(N, height, lay, rows_pc, cap_loc, pi0=None):
    """Tail packing (dld_plan.classes_for 'tail') from the first height with < rows_pc rows per class, with three caps:
    tail rows per class (2x mean, as tail), local edges per diagonal (cap_loc, memory: loc tables pad to the max) and
    local edges per (class, round) (cap_loc / 4, time: the diagonal solves them serially before the multicast).
    A row whose best class would break a cap goes to its next-best class, else to the least-loaded class."""
    K = N.shape[0]
    S = lay.n_classes
    pi = ss.cyclic_classes(K, lay) if pi0 is None else pi0.copy()
    tail_level = ss.grow_level(height, lay, rows_pc)
    tail = np.flatnonzero(height >= tail_level)
    if len(tail) == 0:
        return pi, dict(tail_level=tail_level, tail_rows=0)
    tail_cap = max(1, int(np.ceil(2.0 * len(tail) / S)))
    r = rounds_for(N, pi, height, "round")
    load = np.zeros(S, dtype=np.int64)
    loc_c = np.zeros(S, dtype=np.int64)
    H = int(height.max()) + 2
    loc_cr = np.zeros((S, H), dtype=np.int64)
    cap_round = max(1, cap_loc // 4)
    indptr, indices = N.indptr, N.indices
    refused = 0
    for i in tail:
        src = indices[indptr[i]:indptr[i + 1]]
        if len(src) == 0:
            c = int(np.argmin(load))
            pi[i], r[i] = c, 0
            load[c] += 1
            continue
        rs, ps = r[src], pi[src]
        best, best_key, best_loc = -1, None, 0
        for c in np.unique(ps):
            if load[c] >= tail_cap:
                continue
            rc = int(np.max(rs + (ps != c)))
            nloc = int(np.sum((ps == c) & (rs == rc)))
            if nloc and (loc_c[c] + nloc > cap_loc or loc_cr[c, min(rc, H - 1)] + nloc > cap_round):
                refused += 1
                continue
            key = (rc, -int(np.sum(ps == c)), int(load[c]))
            if best_key is None or key < best_key:
                best, best_key, best_loc = int(c), key, nloc
        if best < 0:
            best = int(np.argmin(load))
            best_loc = 0
            rb = int(np.max(rs + (ps != best)))
            if np.any((ps == best) & (rs == rb)):          # least-loaded class happens to hold a same-round source
                best_loc = int(np.sum((ps == best) & (rs == rb)))
        pi[i] = best
        r[i] = int(np.max(rs + (ps != best)))
        load[best] += 1
        loc_c[best] += best_loc
        loc_cr[best, min(r[i], H - 1)] += best_loc
    return pi, dict(tail_level=tail_level, tail_rows=int(len(tail)), tail_cap=tail_cap, cap_loc=cap_loc,
                    max_loc_class=int(loc_c.max()), refused=refused)


def cluster_classes(N, height, lay, thin_rows, max_rows, mode="spread", target=128, wmin=32, pi0=None):
    """Thin-cluster map: rows of thin heights (< thin_rows rows per class) that are
    connected by thin -> thin edges are merged (union-find, edges in topological order) while the group stays small:
    rows <= max_rows and C_LOC * internal edges <= 0.5 * ROUND_COST * (levels spanned). Each group goes to one class,
    so its internal edges never cost a round: the diagonal solves them in sequence inside the round. Groups are placed
    largest first on the least-loaded class (mode spread) or the least-loaded class of a centred window (mode center)."""
    K = N.shape[0]
    S = lay.n_classes
    pi = ss.cyclic_classes(K, lay) if pi0 is None else pi0.copy()
    sizes = np.bincount(height)
    has_in = np.diff(N.indptr) > 0
    thin = (sizes < thin_rows * S)[height] & has_in
    rows = np.flatnonzero(thin)
    if len(rows) == 0:
        return pi, dict(thin_rows=0)
    # thin -> thin edges, consumer-major (consumers in index order = topological)
    cnt = (N.indptr[rows + 1] - N.indptr[rows]).astype(np.int64)
    srcs = N.indices[np.repeat(N.indptr[rows], cnt) + ss.ragged_arange(cnt)]
    dsts = np.repeat(rows, cnt)
    m = thin[srcs]
    srcs, dsts = srcs[m].astype(np.int64), dsts[m]
    parent = np.arange(K, dtype=np.int64)
    gsize = np.ones(K, dtype=np.int64)
    gedge = np.zeros(K, dtype=np.int64)
    hmin = height.astype(np.int64).copy()
    hmax = height.astype(np.int64).copy()

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    merged = 0
    budget = 0.5 * ROUND_COST / C_LOC
    for a, b in zip(dsts.tolist(), srcs.tolist()):
        ra, rb = find(a), find(b)
        if ra == rb:
            gedge[ra] += 1
            continue
        nr = gsize[ra] + gsize[rb]
        ne = gedge[ra] + gedge[rb] + 1
        span = max(hmax[ra], hmax[rb]) - min(hmin[ra], hmin[rb])
        if nr <= max_rows and ne <= budget * max(1, span):
            if gsize[ra] < gsize[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            gsize[ra], gedge[ra] = nr, ne
            hmin[ra], hmax[ra] = min(hmin[ra], hmin[rb]), max(hmax[ra], hmax[rb])
            merged += 1
    roots = np.array([find(int(x)) for x in rows], dtype=np.int64)
    uroots, ginv, gcnt = np.unique(roots, return_inverse=True, return_counts=True)
    # place groups: largest first, least-loaded class (rows already there from the cyclic head count as load)
    if mode == "center":
        dist = lay.h_mc * np.abs(lay.rho - (lay.R - 1) / 2) + lay.h_red * np.abs(lay.gamma - (lay.C - 1) / 2)
        W = int(min(S, max(wmin, int(np.ceil(len(rows) / target)))))
        allowed = np.argsort(dist, kind="stable")[:W]
    else:
        allowed = np.arange(S)
    # place groups: most internal edges first, on the class with the least local-solve work so far (ties: fewest rows).
    # Balancing rows alone piled 910 internal edges onto one diagonal on the 200k subset.
    gloc = gedge[uroots]
    gclass = np.empty(len(uroots), dtype=np.int64)
    order = np.lexsort((-gcnt, -gloc))
    import heapq
    heap = [(0, 0, int(c)) for c in allowed]
    heapq.heapify(heap)
    for gidx in order:
        lc, lr, c = heapq.heappop(heap)
        gclass[gidx] = c
        heapq.heappush(heap, (lc + int(gloc[gidx]), lr + int(gcnt[gidx]), c))
    pi[rows] = gclass[ginv]
    load = np.bincount(pi[rows], minlength=S)
    loc_load = np.bincount(gclass, weights=gloc, minlength=S)
    return pi, dict(thin_rows=int(len(rows)), thin_edges=int(len(srcs)), merges=merged, groups=int(len(uroots)),
                    max_group=int(gcnt.max()), groups_gt1=int((gcnt > 1).sum()), internal_edges=int(gloc.sum()),
                    max_internal_per_class=int(loc_load.max()), mode=mode, window=int(len(allowed)),
                    max_thin_rows_per_class=int(load.max()))


def make_schedule(N, NT, height, lay, spec):
    """(pi, groups) for one candidate spec; groups are dense-ranked into rounds by the caller."""
    head, _, base = spec.partition("@")
    kind, _, arg = head.partition(":")
    parts = arg.split(":") if arg else []
    pi0 = None
    if base and kind in ("growcap", "cluster"):
        pi0 = make_schedule(N, NT, height, lay, base)[0]
    if kind == "growcap":
        pi, info = growcap_classes(N, height, lay, float(parts[0]) if parts else 64,
                                   int(parts[1]) if len(parts) > 1 else 128, pi0)
        r = rounds_for(N, pi, height, "round")
        return pi, r, info
    if kind == "cluster":
        pi, info = cluster_classes(N, height, lay, float(parts[0]) if parts else 256,
                                   int(parts[1]) if len(parts) > 1 else 256,
                                   parts[2] if len(parts) > 2 else "spread", pi0=pi0)
        r = rounds_for(N, pi, height, "round")
        return pi, r, info
    if kind == "place":                       # dld_place.py: place:LAM[:BETA[:SWEEPS]] (communication-aware class map)
        import dld_place
        pi, r, info = dld_place.place(N, height, lay.n_classes, lam=float(parts[0]) if parts else 0.5,
                                      beta=float(parts[1]) if len(parts) > 1 else 1.0,
                                      sweeps=int(parts[2]) if len(parts) > 2 else 10)
        return pi, r, dict(windows=info["widths"][1:8], collisions=info["collisions"])
    pi, g, r, info, _fch = ss.schedule(N, NT, height, lay, spec)
    return pi, g, dict(info)


# ------------------------------------------------------------------------------------------------
# evaluation
# ------------------------------------------------------------------------------------------------
def dense_rounds(g):
    _, rr = np.unique(g, return_inverse=True)
    return rr.astype(np.int32)


def evaluate(N, dst, src, pi, rnd, lay, chunk, cst):
    P = ss.build_pieces(N, dst, src, pi, rnd, lay, chunk, None)
    T = ss.simulate(P, lay, cst["L0"], cst["o"], cst["c1"], cs=cst["cs"])
    m = ss.memory(N, dst, src, pi, P, lay, chunk)
    NR = int(rnd.max()) + 1
    m["bytes"] = m["bytes"] - 3 * (2 + 64) * 4 + 3 * (2 + min(64, NR)) * 4      # time_buf = 3 (2 + min(64, NR)) words
    cp = ss.critical_path_share(P, lay, cst["L0"], cst["o"], cst["c1"], cs=cst["cs"])
    return T, m, cp, P.n


def check_legal(pi, rnd, dst, src, sources):
    legal = bool((rnd[dst] >= rnd[src] + (pi[dst] != pi[src])).all())
    src0 = bool((rnd[sources] == 0).all())
    return legal, src0


DEFAULT_CANDIDATES = ("tail,levels,center:256:32:64,center:256:128:32,center:1024:256:32,growcap:16,growcap:64,"
                      "growcap:16@center:256:128:32,growcap:64@center:256:128:32,cluster:256:256:spread,"
                      "cluster:256:256:center,cluster:64:128:spread")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src_g = ap.add_mutually_exclusive_group(required=True)
    src_g.add_argument("--file", help="level-ordered adjacency .npz (grg_to_adj.py / grg_reduce.py output)")
    src_g.add_argument("--grg", help=".grg: run grg_to_adj.py (+ grg_rhs.py, grg_reduce.py with --fill) first")
    ap.add_argument("--cutoffs", help="level cutoffs .npy for --file")
    ap.add_argument("--contract", action="store_true", help="remove one-input rows first (compile_dld.py --contract)")
    ap.add_argument("--fill", type=int, default=None, help="with --grg: grg_reduce.py --fill F")
    ap.add_argument("--work", default="autoplan_work", help="with --grg: directory for the converted files")
    ap.add_argument("--S", type=int, default=755)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--constants", default="r3_140", choices=sorted(CONSTANTS))
    ap.add_argument("--L0", type=float, default=None)
    ap.add_argument("--o", type=float, default=None)
    ap.add_argument("--cs", type=float, default=None)
    ap.add_argument("--budget", type=int, default=38000, help="bytes per PE (tables + 4 piece buffers + FIFO)")
    ap.add_argument("--cap-loc", type=int, default=256, help="local edges per diagonal PE")
    ap.add_argument("--noise", type=float, default=0.08, help="required predicted gain over tail")
    ap.add_argument("--tie", type=float, default=0.03, help="candidates within this of the fastest count as tied")
    ap.add_argument("--candidates", default=DEFAULT_CANDIDATES)
    ap.add_argument("--allow-fill", action="store_true", help="let fill:* candidates be selected (experimental)")
    ap.add_argument("--out", default=None, help="schedule .npz for compile_dld.py --schedule")
    ap.add_argument("--write-all", default=None, help="dir: also write every feasible candidate's schedule")
    ap.add_argument("--placement", default=None, help="per-nonzero placement .npz of the chosen schedule (plan_dld)")
    args = ap.parse_args()

    if args.grg:
        file, cutoffs = prepare_grg(args.grg, args.fill, args.work)
    else:
        assert args.cutoffs, "--cutoffs is required with --file"
        file, cutoffs = args.file, args.cutoffs
    cst = dict(CONSTANTS[args.constants])
    for k in ("L0", "o", "cs"):
        if getattr(args, k) is not None:
            cst[k] = getattr(args, k)
    ss.C_MAP = cst["c_map"]

    N, height = ss.load(file, cutoffs, args.contract)
    dst, src = ss.edges(N)
    needs_nt = any(c.split("@")[0].split(":")[0] in ("fill", "flat", "split") for c in args.candidates.split(","))
    NT = N.T.tocsr() if needs_nt else None          # only the slack-based schedules need consumers (saves ~0.5 GB)
    K = N.shape[0]
    sources = np.flatnonzero(np.diff(N.indptr) == 0)
    ss.CTX.update(dst=dst, src=src, chunk=args.chunk, L0=cst["L0"], o=cst["o"], cs=cst["cs"], c1=cst["c1"])
    lay = ss.make_layout(f"square:{args.S}")
    log(f"matrix {file}{' (contracted)' if args.contract else ''}: {K:,} rows, {N.nnz:,} edges, "
        f"{int(height.max()) + 1} levels, {len(sources):,} rows without inputs; {lay}")
    log(f"constants {args.constants}: {cst}; budget {args.budget:,} B/PE, cap {args.cap_loc} local edges/diagonal")

    rows = []
    best = None
    for spec in args.candidates.split(","):
        t1 = time.perf_counter()
        try:
            pi, g, info = make_schedule(N, NT, height, lay, spec)
        except AssertionError as e:
            log(f"  {spec}: schedule failed ({e})")
            continue
        rnd = dense_rounds(g)
        if spec.startswith("fill"):
            rnd[sources] = 0                                       # b-sources: rows without inputs in round 0
            rnd = dense_rounds(rnd)
        legal, src0 = check_legal(pi, rnd, dst, src, sources)
        T, m, cp, npieces = evaluate(N, dst, src, pi, rnd, lay, args.chunk, cst)
        feas = legal and src0 and m["bytes"] <= args.budget and m["MAX_LOC"] <= args.cap_loc
        why = [] if feas else [w for w, bad in (("illegal", not legal), ("sources not in round 0", not src0),
                                                 (f"bytes {m['bytes']:,} > budget", m["bytes"] > args.budget),
                                                 (f"local {m['MAX_LOC']} > cap", m["MAX_LOC"] > args.cap_loc)) if bad]
        if spec.startswith("fill") and not args.allow_fill:
            feas, why = False, why + ["fill not allowed (experimental)"]
        row = dict(spec=spec, T=T, rounds=int(rnd.max()) + 1, pieces=npieces, bytes=m["bytes"], tables=m["table_bytes"],
                   max_nnz=m["max_nnz"], max_loc=m["MAX_LOC"], max_ch=m["MAX_CH"], hops=cp["dep_hops"],
                   lanes=cp["lane_steps"], feasible=feas, why="; ".join(why), info=info)
        rows.append(row)
        log(f"  {spec:34s} rounds {row['rounds']:3d}  model T {T:10,.0f}  bytes/PE {m['bytes']:,}  "
            f"nnz/PE {m['max_nnz']}  local/diag {m['MAX_LOC']}  path {cp['dep_hops']} hops + {cp['lane_steps']} lane "
            f"({time.perf_counter() - t1:.0f}s){'' if feas else '  INFEASIBLE: ' + row['why']}")
        if info:
            print(f"      {info}", flush=True)
        if args.write_all and legal and src0:
            os.makedirs(args.write_all, exist_ok=True)
            np.savez(os.path.join(args.write_all, spec.replace(":", "_").replace("@", "-at-") + ".npz"),
                     pi=pi.astype(np.int32), rnd=rnd, spec=spec, model_T=T, bytes=m["bytes"], K=K, matrix=file,
                     contract=args.contract, S=args.S, chunk=args.chunk, **{f"const_{k}": v for k, v in cst.items()})
        if feas and (best is None or T < best[0]):
            best = (T, spec, pi.astype(np.int32), rnd)
        del pi, g, rnd

    tail = next((r for r in rows if r["spec"] == "tail"), None)
    assert tail is not None, "tail must be a candidate"
    print("\n  candidate                              rounds  model T   vs tail  bytes/PE  tables  nnz/PE  "
          "local/diag  critical path       feasible")
    for r in rows:
        print(f"  {r['spec']:38s} {r['rounds']:5d} {r['T']:9,.0f} {r['T'] / tail['T'] - 1:+8.1%} {r['bytes']:9,} "
              f"{r['tables']:7,} {r['max_nnz']:7} {r['max_loc']:10}  {r['hops']:3d} hops {r['lanes']:3d} lane  "
              f"{'yes' if r['feasible'] else 'no: ' + r['why']}")
    choice = "tail"
    if best is not None and best[0] < tail["T"] * (1 - args.noise):
        # within --tie of the fastest the model cannot tell candidates apart: take the one with the fewest serial local
        # edges per diagonal (least exposed to the local-solve term the model may misjudge), then the fastest
        near = [r for r in rows if r["feasible"] and r["T"] <= best[0] * (1 + args.tie)]
        choice = min(near, key=lambda r: (r["max_loc"], r["T"]))["spec"]
    print(f"\n  CHOICE: {choice}  (model {next(r['T'] for r in rows if r['spec'] == choice):,.0f} cycles, tail "
          f"{tail['T']:,.0f}, fastest {best[1] if best else '-'}; a candidate must beat tail by > {args.noise:.0%}, the "
          f"model's held-out error; within {args.tie:.0%} of the fastest, fewest local edges per diagonal wins)")

    if args.out or args.placement:
        pi, rnd, _ = make_schedule(N, NT, height, lay, choice)
        rnd = dense_rounds(rnd)
        if choice.startswith("fill"):
            rnd[sources] = 0
            rnd = dense_rounds(rnd)
        legal, src0 = check_legal(pi, rnd, dst, src, sources)
        assert legal and src0, "chosen schedule fails the legality checks"
        chosen = next(r for r in rows if r["spec"] == choice)
        if args.out:
            np.savez(args.out, pi=pi.astype(np.int32), rnd=rnd, spec=choice, model_T=chosen["T"],
                     model_T_tail=tail["T"], bytes=chosen["bytes"], K=K, matrix=file, cutoffs=cutoffs,
                     contract=args.contract, S=args.S, chunk=args.chunk,
                     **{f"const_{k}": v for k, v in cst.items()})
            log(f"wrote {args.out}: {choice}, {int(rnd.max()) + 1} rounds, K {K:,}")
        if args.placement:
            write_placement(N, pi, rnd, args.S, args.chunk, args.placement)


def write_placement(N, pi, rnd, S, chunk, path):
    """Per-nonzero placement from dld_plan.plan_dld (no second planner): nonzero N[i, j] lives on PE(px = π(j),
    py = π(i)); row i is position cpos[i] of row chunk cidx[i] of class π(i); local = solved on the diagonal."""
    import scipy.sparse as sp
    Nf = sp.csr_matrix((np.ones(N.nnz, dtype=np.float32), N.indices, N.indptr), shape=N.shape)
    log(f"plan_dld for the placement (S={S}, CHUNK={chunk}) ...")
    pl = plan_dld(Nf, pi.astype(np.int64), rnd.astype(np.int64), S, chunk, valued=False)
    b = bytes_per_pe(pl) + chunk * 4 + 128
    dst, src = ss.edges(N)
    cidx, cpos = pl.node_cidx, pl.node_cpos
    loc = (pi[dst] == pi[src]) & (cidx[dst] == cidx[src])
    np.savez(path, row=dst, col=src, pe_x=pi[src].astype(np.int16), pe_y=pi[dst].astype(np.int16),
             chunk=cidx[dst].astype(np.int32), pos=cpos[dst].astype(np.int16), local=loc,
             row_class=pi.astype(np.int16), row_round=rnd, row_chunk=cidx.astype(np.int32), row_pos=cpos.astype(np.int16),
             bytes_per_pe=b, MAX_NNZ=pl.MAX_NNZ, MAX_SLOTS=pl.MAX_SLOTS, MAX_CH=pl.MAX_CH, MAX_LOC=pl.MAX_LOC)
    log(f"wrote {path}: {len(dst):,} nonzeros, {int(loc.sum()):,} local; planner bytes/PE {b:,} (incl. colbuf 2 + FIFO), "
        f"MAX_NNZ {pl.MAX_NNZ}, MAX_SLOTS {pl.MAX_SLOTS}, MAX_CH {pl.MAX_CH}, MAX_LOC {pl.MAX_LOC}")


if __name__ == "__main__":
    main()
    # everything is written by now: skip the teardown of the multi-GB arrays
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
