"""Model study (docs/io_optimization.md §6): start the DOWN half of the fused system m rounds before the
UP half ends, with slack s on every weight edge:
   round of DOWN row r' = max( NRu - m + its DOWN round , UP round of its node + 1 + s , its DOWN inputs' rounds (+1
   across classes) ).   m = 0, s = 0 is "UP then DOWN" (fused_gate.py --fused-rounds seq).
Writes the 2K system in level order and one schedule per (m, s) for `lane_fit.py predict ... filer:<schedule>`.
Result, chr21 (placed DOWN): every overlap is slower (123.8-146.7 k cycles against 119.1 k).
   python3 studies/fused_overlap.py <trsv/dld dir> <UP build dir> <seq fused_schedule.npz> <out dir> "m,s m,s ..." """
import json
import os
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[1] + "/..")
from dld_matrix import build_system                              # noqa: E402
from dld_plan import _level_groups, ragged_arange, rounds_for     # noqa: E402
from down_place import level_order                               # noqa: E402

build, sched, out = sys.argv[2], sys.argv[3], sys.argv[4]
grid = [tuple(int(v) for v in t.split(",")) for t in sys.argv[5].split()]
a = json.load(open(os.path.join(build, "artifact_path.json")))
sf = build_system(dict(a["matrix"], down=False, fused=True, fused_scale=None))
N, height, K2 = sp.csr_matrix(sf["N"]), np.asarray(sf["height"], dtype=np.int64), sf["K"]
K = K2 // 2
z = np.load(sched, allow_pickle=False)
pi, rseq = z["pi"].astype(np.int64), z["rnd"].astype(np.int64)
ru = rseq[:K]
nru = int(ru.max()) + 1
rd = rseq[K:] - nru
assert rd.min() >= 0
asap = rounds_for(N, pi, height, "round")
A, cut, q = level_order(N, height)
os.makedirs(out, exist_ok=True)
fa, fc = os.path.join(out, "A.npz"), os.path.join(out, "cutoffs.npy")
sp.save_npz(fa, sp.csr_matrix((np.ones(A.nnz, dtype=np.int8), A.indices, A.indptr), shape=A.shape))
np.save(fc, cut)
order, bounds = _level_groups(height)
for m, s in grid:
    r = np.zeros(K2, dtype=np.int64)
    r[:K] = ru
    floor = nru - m + rd
    for h in range(len(bounds) - 1):
        rows = np.sort(order[bounds[h]:bounds[h + 1]])
        rows = rows[rows >= K]
        if len(rows) == 0:
            continue
        st, en = N.indptr[rows], N.indptr[rows + 1]
        cnt = en - st
        val = floor[rows - K].copy()
        nz = cnt > 0
        if nz.any():
            c = cnt[nz]
            src = N.indices[np.repeat(st[nz], c) + ragged_arange(c)]
            dst = np.repeat(rows[nz], c)
            v = r[src] + np.where(src < K, 1 + s, (pi[src] != pi[dst]).astype(np.int64))
            val[nz] = np.maximum(val[nz], np.maximum.reduceat(v, np.cumsum(c) - c))
        r[rows] = val
    assert (r >= asap).all()
    nr = int(r.max()) + 1
    late = int((r[K:] > floor).sum())
    f = os.path.join(out, f"sched_m{m}_s{s}.npz")
    np.savez(f, pi=pi[q].astype(np.int32), rnd=r[q].astype(np.int32), spec=f"overlap m={m} s={s}", K=K2)
    np.savez(os.path.join(out, f"fused_schedule_m{m}_s{s}.npz"), pi=pi.astype(np.int32), rnd=r.astype(np.int32),
             spec=f"{str(z['spec'])}, DOWN starts {m} rounds before UP ends (weight slack {s})")
    print(f"m={m} s={s}: rounds {nr} (UP {nru}); DOWN rows later than their floor: {late:,} of {K:,}; rows per round "
          f"{np.bincount(r, minlength=nr).tolist()}", flush=True)
print("schedules written")
