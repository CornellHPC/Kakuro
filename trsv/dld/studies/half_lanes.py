"""Model study (docs/io_optimization.md §7): the UP half's source rows (the samples' inputs) in half of
the classes only, so that the x / y regions of the host would cover half the PE rows. What does the kernel pay?
Writes schedules for `lane_fit.py predict <A> <cutoffs> filer:<schedule>`.
Result, chr21 UP alone: 52,013 cycles as it is, 54,735 with the sources in classes 189..566, 56,484 in 0..377;
nonzeros on the busiest PE 451 -> 596-606. Not built (the link gains 0.03 ms in sequence; chr1 would lose CHUNK 512).
   python3 studies/half_lanes.py <A.npz> <schedule.npz> <out dir>"""
import os
import sys

import numpy as np
import scipy.sparse as sp

A = sp.load_npz(sys.argv[1]).tocsr()
z = np.load(sys.argv[2], allow_pickle=False)
pi, rnd = z["pi"].astype(np.int64), z["rnd"].astype(np.int64)
S = 755
src = np.flatnonzero(np.diff(A.indptr) == 0)
print(f"rows {A.shape[0]:,}, sources {len(src):,}, per class max {np.bincount(pi[src], minlength=S).max()}")
os.makedirs(sys.argv[3], exist_ok=True)
for name, f in (("half", lambda c: c // 2), ("mid", lambda c: 189 + c // 2), ("same", lambda c: c)):
    p2 = pi.copy()
    p2[src] = f(pi[src])
    cnt = np.bincount(p2[src], minlength=S)
    # nonzeros per PE (column = class of the source of the nonzero, row = class of its row)
    dst = np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))
    pe = p2[A.indices] * S + p2[dst]
    npe = np.bincount(pe, minlength=S * S)
    np.savez(os.path.join(sys.argv[3], f"sched_{name}.npz"), pi=p2.astype(np.int32), rnd=rnd.astype(np.int32),
             spec=f"sources {name}")
    print(f"{name}: source classes {int((cnt > 0).sum())}, per class max {int(cnt.max())}; nonzeros per PE max "
          f"{int(npe.max())} mean {npe.mean():.1f}")
