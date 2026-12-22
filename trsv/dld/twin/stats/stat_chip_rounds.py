#!/usr/bin/env python3
"""stat_chip_rounds.py — the chip's round lengths of every build that saved per-PE stamps (run_dld_test.py
--save-times -> dld_times.npz), for the per-round statistics model (stat_fit.py --rounds).

    python3 stat_chip_rounds.py [--hw $WORK/perfmodel/hw] [--out $WORK/perfmodel/stats/chip_rounds.csv]

One line per build: name, PROF (event log slots; 0 = the production kernel), solves, total (max over PEs of the end,
median over the timed solves; the first solve if none), total_first, end_mean (mean over PEs of the end), and the
mean over PEs of each PE's round length, rounds joined by ';' (median over the timed solves where the run saved
their round stamps, else the first solve)."""
import glob
import json
import os
import sys

import numpy as np


def _opt(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


def main():
    hw = os.path.expanduser(_opt("--hw", os.path.join(os.environ.get("WORK", os.path.expanduser("~/kakuro/work")), "perfmodel/hw")))
    out = os.path.expanduser(_opt("--out", os.path.join(os.environ.get("WORK", os.path.expanduser("~/kakuro/work")), "perfmodel/stats/chip_rounds.csv")))
    lines = ["name,PROF,solves,total,total_first,total_min,total_max,end_mean,src,round_len"]
    for d in sorted(glob.glob(f"{hw}/dld_S755_*")):
        p = f"{d}/dld_times.npz"
        if not os.path.exists(p):
            continue
        n = os.path.basename(d)[len("dld_S755_"):]
        prof = json.load(open(f"{d}/artifact_path.json"))["params"]["PROF"]
        z = np.load(p)
        rel = z["rel"].astype(np.float64)                         # [1 + rounds, PE] of the first solve
        sol = z["solves"].astype(np.float64) if "solves" in z.files else np.zeros((0, rel.shape[1]))
        if "solves_rel" in z.files and z["solves_rel"].size:
            sr = z["solves_rel"].astype(np.float64)               # [solve, 1 + rounds, PE]
            r = sr[:, 1:, :]
            ln = np.diff(np.concatenate([np.zeros((r.shape[0], 1, r.shape[2])), r], axis=1), axis=1).mean(axis=2)
            ln = np.median(ln, axis=0)
            end_mean = float(np.median(sr[:, 0, :].mean(axis=1)))
            src = f"median of {sr.shape[0]} solves"
        else:
            r = rel[1:]
            ln = np.diff(np.concatenate([np.zeros((1, r.shape[1])), r], axis=0), axis=0).mean(axis=1)
            end_mean = float(rel[0].mean())
            src = "first solve"
        m = sol.max(axis=1) if sol.size else np.array([rel[0].max()])
        lines.append(f"{n},{prof},{sol.shape[0]},{np.median(m):.0f},{rel[0].max():.0f},{m.min():.0f},{m.max():.0f},{end_mean:.0f},{src},"
                     + ";".join(f"{x:.0f}" for x in ln))
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
