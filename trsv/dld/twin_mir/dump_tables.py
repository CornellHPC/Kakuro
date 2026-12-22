#!/usr/bin/env python3
"""dump_tables.py — the per-PE, per-chunk tables of a DLD build, as the kernel holds them (host only, no SDK).

    python3 dump_tables.py <build dir with artifact_path.json> [--out tables.npz] [--data DIR]

What a PE does in a solve is fixed by these tables (pe_program.csl): for every row chunk c of its row class the
length of the piece (len_row), the accumulator slots it scatters into the piece (red_seg), the b~ values homed
here (x_seg) and the column chunks that must be applied first (need); for every column chunk q of its column
class the piece length (len_col), its nonzeros here (nz_seg) and the outputs homed here (y_seg); on the diagonal
the local-solve pairs (loc_seg); and the chunks per round (q_row, q_col). The twin (twin.py) and the interval
analysis (intervals.py) read this file instead of re-planning.

Saved (PE index = px * S + py, as the driver's device arrays):
    len_row, len_col, need   (n_pes, MAX_CH) int32      n_row / n_col = number of non-zero lengths
    nz_cnt, red_cnt, loc_cnt, y_cnt, x_cnt (n_pes, MAX_CH) int32   per-chunk counts (diffs of the *_seg tables)
    q_row, q_col             (n_pes, NR) int32
    params: S, G, CHUNK, NR, MAX_CH and the build's compile-time parameters (json string)
--data DIR: where the matrix files are, if not where artifact_path.json says (basenames are looked up there).
"""
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))


def _opt(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


def main():
    out = _opt("--out")
    data = _opt("--data")
    bdir = sys.argv[1]
    out = out or os.path.join(bdir, "twin_tables.npz")
    with open(os.path.join(bdir, "artifact_path.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    mcfg, pcfg = dict(cfg["matrix"]), dict(cfg["plan"])
    for k in ("file", "cutoffs", "outputs", "fused_scale"):
        v = mcfg.get(k)
        if v and not os.path.exists(v):
            for d in ([data] if data else []) + [bdir]:
                c = os.path.join(d, os.path.basename(v))
                if os.path.exists(c):
                    mcfg[k] = c
                    break
            else:
                raise SystemExit(f"{k}: {v} not found (give --data DIR)")
    sch = pcfg.get("schedule")
    if sch and not os.path.exists(sch):
        c = os.path.join(bdir, "schedule.npz")
        assert os.path.exists(c), f"schedule {sch} not found"
        pcfg["schedule"] = c
    from compile_dld import make_plan
    t0 = time.perf_counter()
    cwd = os.getcwd()
    os.chdir(bdir)                                    # make_plan resolves relative paths of the build
    sysd, pl, _ts = make_plan(mcfg, pcfg)
    os.chdir(cwd)
    print(f"  plan: {time.perf_counter() - t0:.1f} s; K={pl.K:,} S={pl.S} MAX_CH={pl.MAX_CH} NR={pl.NR}", flush=True)
    MC = pl.MAX_CH
    d = lambda t: np.diff(np.asarray(t), axis=1).astype(np.int32)     # (n_pes, MAX_CH + 1) prefix sums -> counts
    tabs = dict(len_row=np.asarray(pl.len_row, dtype=np.int32), len_col=np.asarray(pl.len_col, dtype=np.int32),
                need=np.asarray(pl.need, dtype=np.int32), nz_cnt=d(pl.nz_seg), red_cnt=d(pl.red_seg),
                loc_cnt=d(pl.loc_seg), y_cnt=d(pl.y_seg),
                q_row=np.asarray(pl.q_row, dtype=np.int32), q_col=np.asarray(pl.q_col, dtype=np.int32))
    if getattr(pl, "xtab", False):
        tabs["x_cnt"] = d(pl.x_seg)
    if getattr(pl, "valp", False):
        tabs["nzv_cnt"] = d(pl.nz_vseg)                # VALUED = 2: the non-unit nonzeros of each column chunk
    if getattr(pl, "need_d", None) is not None:
        tabs["need_d"] = np.asarray(pl.need_d, dtype=np.int32)
    for k, v in tabs.items():
        assert v.shape[0] == pl.n_pes, (k, v.shape)
        assert v.shape[1] in (MC, pl.NR), (k, v.shape)
    params = dict(S=int(pl.S), G=int(pcfg["G"]), CHUNK=int(pl.CHUNK), NR=int(pl.NR), MAX_CH=int(MC), K=int(pl.K),
                  nnz=int(sysd["nnz"]), valued=bool(pl.valued), cparams=cfg.get("params", {}),
                  cslc=cfg.get("cslc"), cslc_args=cfg.get("cslc_args"), aux=int(cfg.get("params", {}).get("GA", 0)),
                  aux_rows=bool(cfg.get("aux_rows")), matrix=mcfg, plan=pcfg)
    np.savez(out, params=json.dumps(params), **tabs)
    tot = {k: int(v.sum()) for k, v in tabs.items() if k.endswith("_cnt")}
    print(f"  saved {out}: " + ", ".join(f"{k} {v.shape}" for k, v in tabs.items()))
    print(f"  totals: {tot}; row pieces on the diagonal {int((tabs['len_row'].reshape(pl.S, pl.S, MC)[np.arange(pl.S), np.arange(pl.S)] > 0).sum()):,}")


if __name__ == "__main__":
    main()
