#!/usr/bin/env python3
"""
test_schedule_host.py — host-only checks for compile_dld.py --schedule (no SDK).

For each schedule kind of sched_study.py (tail, levels, grow, center, flat, fill, split) and for dld_place.py
(place:<lam>), on small GRG presets:
  1. export (pi, rnd) exactly as `sched_study.py --write-schedule` does (dense rounds, sources pinned to round 0);
  2. plan it with dld_plan.plan_dld (b_sources, as the r3 runs), rebuild N from the per-PE tables, and run the host
     emulator (device float32 order) against the float64 reference;
  3. sched_study's tail == dld_plan.classes_for('tail') + rounds_for (same π, same rounds), so a --schedule build
     of tail is the same plan as --classes tail.
Small CHUNK so fat rounds have several pieces.

  python3 test_schedule_host.py [--presets tiny,small] [--S 8,16] [--chunk 64] [--export DIR]
"""
import argparse
import os
import sys
import tempfile

import numpy as np
import scipy.sparse as sp

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
from dld_matrix import build_system, reference_solve_N, scale_solve_N, add_matrix_args, matrix_cfg   # noqa: E402
from dld_plan import classes_for, rounds_for, plan_dld, build_buffers, reconstruct_N, emulate, gather_y  # noqa: E402
from compile_dld import schedule_from_file                               # noqa: E402
import sched_study as ss                                                 # noqa: E402
import dld_place                                                         # noqa: E402

SPECS = ["tail", "levels", "grow:4", "center:64:4:2", "flat:s", "fill:1:64:2:0.8", "fill:1:64:2:0.8:cap",
         "fill:1:64:2:0.8@center:64:4:2", "split:2:64:s:2", "place:0.5", "place:2.0"]


def export(N, NT, height, lay, spec, path):
    if spec.startswith("place"):                           # dld_place.py: communication-aware class placement
        pi, g, _ = dld_place.place(N, height, lay.n_classes, lam=float(spec.split(":")[1]))
    else:
        pi, g, r, info, fch = ss.schedule(N, NT, height, lay, spec)
    _, rr = np.unique(g, return_inverse=True)
    rr = rr.astype(np.int32)
    np.savez(path, pi=pi.astype(np.int32), rnd=rr, spec=spec)
    return pi, rr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", default="tiny,small")
    ap.add_argument("--S", default="8,16")
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--export", default=None, help="dir: keep the schedule files (for simulator runs with --schedule)")
    a = ap.parse_args()
    ok_all = True
    tmp = a.export or tempfile.mkdtemp()
    os.makedirs(tmp, exist_ok=True)
    for preset in a.presets.split(","):
        mp = argparse.ArgumentParser()
        add_matrix_args(mp)
        sysd = build_system(matrix_cfg(mp.parse_args(["--preset", preset])))   # same config as compile_dld.py --preset
        N = sp.csr_matrix(sysd["N"])
        height = sysd["height"]
        Nb = sp.csr_matrix((np.ones(N.nnz, dtype=np.int8), N.indices.astype(np.int32), N.indptr.astype(np.int64)),
                           shape=N.shape)
        NT = Nb.T.tocsr()
        dst, src = ss.edges(Nb)
        b = np.random.default_rng(1).random(N.shape[0])
        b[np.diff(N.indptr) > 0] = 0.0                     # b only on rows without inputs (GRG samples)
        ref = reference_solve_N(N, height, b)
        scale = scale_solve_N(N, height, b)
        for S in (int(x) for x in a.S.split(",")):
            lay = ss.make_layout(f"square:{S}")
            ss.CTX.update(dst=dst, src=src, chunk=a.chunk, L0=848.0, o=214.0, cs=1.504, c1=ss.C1["r3_140"])
            # 3. tail equivalence
            pi0, _ = classes_for(N, height, S, "tail")
            r0 = rounds_for(N, pi0, height, "round")
            pi1, g1, r1, _, _ = ss.schedule(Nb, NT, height, lay, "tail")
            same = np.array_equal(pi0, pi1) and np.array_equal(r0, r1)
            print(f"[{preset} S={S}] sched_study tail == dld_plan tail: {'OK' if same else 'MISMATCH'}")
            ok_all &= same
            for spec in SPECS:
                path = os.path.join(tmp, f"{preset}_{S}_{spec.replace(':', '_').replace('@', '-at-')}.npz")
                export(Nb, NT, height, lay, spec, path)
                pi, rnd, info = schedule_from_file(dict(schedule=path), N.shape[0])
                src_rows = np.diff(N.indptr) == 0
                pl = plan_dld(N, pi, rnd, S, a.chunk, None, valued=sysd["valued"], b_sources=True)
                bufs = build_buffers(pl, b.astype(np.float32))
                Nr = reconstruct_N(pl, bufs)
                diff = abs(Nr - N.astype(np.float32).astype(np.float64))
                rebuild = Nr.nnz == N.nnz and (diff.max() if diff.nnz else 0.0) == 0.0
                y = gather_y(pl, emulate(pl, bufs)).astype(np.float64)
                err = (np.abs(y - ref[pl.y_sel]) / np.maximum(1.0, scale[pl.y_sel])).max()
                good = rebuild and err < 1e-4 and (rnd[src_rows] == 0).all()
                ok_all &= good
                print(f"  {spec:34s} rounds {pl.NR:3d} pieces/class max {pl.MAX_CH:3d} local {pl.n_local:6,} "
                      f"rebuild {'OK' if rebuild else 'MISMATCH'} emulate err {err:.1e} -> {'PASS' if good else 'FAIL'}")
    print("ALL PASS" if ok_all else "SOME FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
