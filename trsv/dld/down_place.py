#!/usr/bin/env python3
"""down_place.py — a class placement for the DOWN half of the fused system (host only, no SDK, no kernel change).

The fused operator (dld_matrix.fused_system) is the 2K system [[N, 0], [C, N_dn]]. Its UP half takes the class map of
the UP build (dld_place.py). Its DOWN half had the tail classes, the map without a placement, and the fused kernel
ran 153 k cycles on chr21 where UP alone runs 49 k (docs/io_optimization.md §6). N_dn is Aᵀ with the row order
reversed: a lower-triangular GRG adjacency like any other, so the placer applies to it once its rows are sorted by
level:

  1. the DOWN system of the build's matrix (dld_matrix.down_system) and its heights
  2. rows sorted by height (stable): a level-ordered adjacency + cutoffs   -> <work>/down_A.npz, down_cutoffs.npy
  3. dld_place.py on that file                                             -> <work>/down_place.npz (level order)
  4. the class and round of every DOWN row in the DOWN system's own order   -> <work>/down_schedule.npz

`fused_gate.py --down-schedule <work>/down_schedule.npz` then builds the schedule of the 2K system from the UP
build's map and this one, and checks where the weights of the mutation nodes land (gate 3).

Why not mirror the UP map (class of DOWN row K-1-i = class of UP row i): it keeps every edge's distance, but the
weight of mutation node i sits on PE (π_up(i), π_dn(K-1-i)), which would be the diagonal PE of the class: all of a
class's mutation nodes (2,192 on chr21, 12,196 on chr1) on one PE.

  python3 down_place.py --S 755 --build <UP build dir> --work <dir> [--place-args "--lam 0.5,1.0,2.0"]
  python3 down_place.py --preset tiny --S 8 --work <dir>               # the matrix options of compile_dld.py
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time

import numpy as np
import scipy.sparse as sp

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
from compile_dld import add_plan_args, plan_cfg                     # noqa: E402
from dld_matrix import add_matrix_args, build_system, matrix_cfg    # noqa: E402


def level_order(N, height):
    """(A_lo, cutoffs, q): the rows of N sorted by height (stable); A_lo = N[q][:, q] is strictly lower triangular
    with level l in rows cutoffs[l] .. cutoffs[l + 1]; row k of A_lo is row q[k] of N."""
    height = np.asarray(height, dtype=np.int64)
    q = np.argsort(height, kind="stable")
    A = sp.csr_matrix(N)[q][:, q].tocsr()
    A.sort_indices()
    cut = np.concatenate([[0], np.cumsum(np.bincount(height, minlength=int(height.max()) + 1))]).astype(np.int64)
    coo = A.tocoo()
    assert (coo.row > coo.col).all(), "the level order is not triangular"
    return A, cut, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default=None, help="an UP build directory (artifact_path.json); without it, the "
                    "matrix and plan options of compile_dld.py (e.g. --preset tiny --S 8)")
    add_plan_args(ap)
    add_matrix_args(ap)
    ap.add_argument("--work", required=True, help="directory for the level-ordered DOWN matrix and the schedules")
    ap.add_argument("--place-args", default="", help="more options for dld_place.py (quoted)")
    ap.add_argument("--reuse", action="store_true", help="keep <work>/down_A.npz and down_place.npz if they exist")
    args = ap.parse_args()
    if args.build:
        a = json.load(open(os.path.join(args.build, "artifact_path.json")))
        mcfg, pcfg = dict(a["matrix"]), dict(a["plan"])
    else:
        mcfg, pcfg = matrix_cfg(args), plan_cfg(args)
    S = int(pcfg["S"])
    os.makedirs(args.work, exist_ok=True)
    fA, fC, fQ = (os.path.join(args.work, n) for n in ("down_A.npz", "down_cutoffs.npy", "down_perm.npy"))
    fP, fS = os.path.join(args.work, "down_place.npz"), os.path.join(args.work, "down_schedule.npz")
    t0 = time.perf_counter()
    if not (args.reuse and all(os.path.exists(f) for f in (fA, fC, fQ))):
        s = build_system(dict(mcfg, down=True, fused=False))
        A, cut, q = level_order(s["N"], s["height"])
        K = A.shape[0]
        sp.save_npz(fA, sp.csr_matrix((np.ones(A.nnz, dtype=np.int8), A.indices, A.indptr), shape=A.shape))
        np.save(fC, cut)
        np.save(fQ, q.astype(np.int64))
        print(f"DOWN system ({s['kind']}): K={K:,} nnz={A.nnz:,} levels={len(cut) - 1} -> {fA} "
              f"({time.perf_counter() - t0:.0f} s)")
        del s, A
    q = np.load(fQ)
    K = len(q)
    if not (args.reuse and os.path.exists(fP)):
        cmd = [sys.executable, os.path.join(_HERE, "dld_place.py"), "--file", fA, "--cutoffs", fC, "--S", str(S),
               "--chunk", str(int(pcfg.get("chunk") or 1024)), "--out", fP] + shlex.split(args.place_args)
        print("placer:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    z = np.load(fP, allow_pickle=True)
    pi_lo, rnd_lo = np.asarray(z["pi"], dtype=np.int64), np.asarray(z["rnd"], dtype=np.int64)
    assert len(pi_lo) == K, (len(pi_lo), K)
    pi = np.empty(K, dtype=np.int32)
    rnd = np.empty(K, dtype=np.int32)
    pi[q] = pi_lo
    rnd[q] = rnd_lo
    spec = f"down-place: {str(z['spec']) if 'spec' in z.files else 'dld_place'}"
    np.savez(fS, pi=pi, rnd=rnd, spec=spec, K=K)
    print(f"DOWN schedule ({spec}): classes of {K:,} rows, rounds {int(rnd.max()) + 1} -> {fS} "
          f"({time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
