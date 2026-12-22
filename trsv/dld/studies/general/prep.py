#!/usr/bin/env python3
"""prep.py <name> [--head M] — one candidate factor -> the file form of gen_lib (level-ordered N, cutoffs, d, perm),
the factor itself (<prefix>_L.npz, original order, for the CPU baseline) and <prefix>_stats.json.

  name = lap2d:<n>[:<seed>]   dld_matrix._lap2d_factor (U^T of SuperLU/COLAMD on a weighted 5-point operator)
       | <SuiteSparse name>   IC(0) of $GEN_SS/<name>/<name>.npz by pattern (ILU(0)'s unit lower L if IC(0) breaks down)
       | <SuiteSparse name>+mc   the same after a greedy multicolour reordering of A (gen_lib.multicolor): levels =
                              colours. An EXTRA of the study (another preconditioner than the natural order's)
  --head M                    the leading M x M block of L (a lower-triangular system of the same loader), saved as
                              <name>@M: the small instances of the emulator check
"""
import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp

import gen_lib as g

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--head", type=int, default=0)
ap.add_argument("--mem-gb", type=float, default=12.0)
args = ap.parse_args()
g.watchdog(args.mem_gb)
os.makedirs(g.WORK, exist_ok=True)

t0 = time.perf_counter()
info = {}
if args.name.startswith("lap2d:"):
    parts = args.name.split(":")
    L = g.lap2d(int(parts[1]), int(parts[2]) if len(parts) > 2 else 0)
    kind = "SuperLU(COLAMD) U^T, fill"
else:
    base = args.name.split("+")[0]
    A = sp.load_npz(os.path.join(g.SS, base, base + ".npz")).tocsr()
    sym = abs(A - A.T)
    assert A.shape[0] == A.shape[1] and (sym.nnz == 0 or sym.max() == 0), "not symmetric"
    del sym
    mc = {}
    if args.name.endswith("+mc"):
        A, _order, nc = g.multicolor(A)
        mc = dict(colors=nc)
    L, kind, info = g.ic0_or_ilu0(A)
    info.update(mc)
    if mc:
        kind += f", multicolour order ({nc} colours)"
    assert info["ic0_nnz_L"] == info["ic0_nnz_tril_A"]      # no fill: the pattern of tril(A)
    info["nnz_A"] = int(A.nnz)
    del A
t_fac = time.perf_counter() - t0
name = args.name
if args.head:
    L = sp.csr_matrix(L)[:args.head, :args.head].tocsr()
    name = f"{args.name}@{args.head}"
N, d, height = g.system_from_L(L)
st = g.stats(N, height)
Np, dp, cut, perm = g.level_ordered(N, d, height)
p = g.prefix(name)
sp.save_npz(p + "_L.npz", sp.csr_matrix(L))
sp.save_npz(p + "_A.npz", Np)
np.save(p + "_cutoffs.npy", cut)
np.save(p + "_d.npy", dp)
np.save(p + "_perm.npy", perm)
assert Np.nnz > 0, "no off-diagonal entry (a diagonal block): take a larger --head"
st.update(name=name, kind=kind, factor_s=round(t_fac, 2), abs_N_max=float(np.abs(Np.data).max()),
          abs_N_rowsum_max=float(np.abs(Np).sum(axis=1).max()), peak_rss_gb=round(g.rss_gb(), 2), **info)
with open(p + "_stats.json", "w") as f:
    json.dump(st, f, indent=1)
print("STATS," + json.dumps(st))
