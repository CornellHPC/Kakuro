"""Per-round end times of the lane model for several (matrix, schedule) pairs: where a schedule's cycles go
(docs/io_optimization.md §6: this table showed that the fused system's thin rounds cost 5-7 k cycles
where UP alone spends 1.3-3 k, because every row had its earliest round).
   python3 studies/lane_rounds.py <trsv/dld dir> <chunk> name=A.npz,cutoffs.npy,schedule.npz|tail ...
(the schedule's classes are used and the rounds recomputed, as `file:` does; for a schedule's own rounds change
"file:" to "filer:" below)"""
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[1] + "/..")
import lane_fit as lf            # noqa: E402
import sched_study as ss         # noqa: E402

lf.BUILD = "sdk210"
chunk = int(sys.argv[2])
for arg in sys.argv[3:]:
    name, rest = arg.split("=", 1)
    A, cut, spec = rest.split(",")
    r = dict(name=name, A=A, cutoffs=cut, spec=spec if spec == "tail" else "file:" + spec, layout="square:755",
             stagger=list(ss.CS3_STAGGER), hw=1, chunk=chunk, trim=0.0)
    R = lf._prep(r)
    T, M = lf.sim(R, lf.BUILDS[lf.BUILD] + lf.CS3_AUX)
    end = np.nanmax(M, axis=0)
    med = np.nanmedian(M, axis=0)
    rows = np.bincount(R["rnd"], weights=R["rows"], minlength=R["nr"]).astype(np.int64)
    pcs = np.bincount(R["rnd"], minlength=R["nr"])
    mx = np.zeros(R["nr"])
    np.maximum.at(mx, R["rnd"], R["rows"])
    print(f"== {name}: T {T:,.0f}  pieces {R['n']:,}  rounds {R['nr']}")
    prev = 0.0
    for k in range(R["nr"]):
        print(f"   r{k:02d} rows {rows[k]:9,d} pieces {pcs[k]:5d} max piece {int(mx[k]):5d}  end max {end[k]:9,.0f} "
              f"(+{end[k] - prev:7,.0f})  median lane {med[k]:9,.0f}")
        prev = end[k]
