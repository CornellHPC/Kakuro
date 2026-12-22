#!/usr/bin/env python3
"""stat_rounds.py [name ...] — the per-level and per-round statistics of builds (stat_features.csv) next to the chip's
round lengths where this branch measured them (per-PE round stamps of the no-log builds, mean over PEs, first solve).

    python3 stat_rounds.py c21_al c1_al h_chr9
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# mean over PEs of each PE's round length, first solve, builds without the event log (CS-3)
CHIP_ROUNDS = {
    "c21_al": [9771, 13485, 7471, 4407, 2704, 2068, 1692, 1474, 1310, 1279],
    "c1_al": [18587, 34635, 21801, 14534, 11291, 7855, 5699, 4538, 3446, 2835, 2313, 1888],
}


def L(s):
    return [float(x) for x in s.split(";")] if s else []


def main():
    F = {r["name"]: r for r in csv.DictReader(open(f"{HERE}/stat_features.csv"))}
    for n in sys.argv[1:] or ["c21_al", "c1_al"]:
        f = F[n]
        print(f"{n}: K {f['K']} nnz {f['nnz']} L {f['L']} NR {f.get('NR')} | nonzeros per PE max / p99 / mean "
              f"{f.get('pe_nnz_max')} / {f.get('pe_nnz_p99')} / {float(f.get('pe_nnz_mean') or 0):.0f} | MAX_NNZ {f.get('MAX_NNZ')} "
              f"MAX_SLOTS {f.get('MAX_SLOTS')} MAX_CH {f.get('MAX_CH')}")
        rows_l, e_l = L(f["rows_lvl"]), L(f["edges_lvl"])
        if not f.get("NR"):
            for i, (a, b) in enumerate(zip(rows_l, e_l)):
                print(f"  {i:3d} {a:10.0f} {b:12.0f}")
            continue
        rr, lm, lmean, lp99, pc, ce, pm, pp, pmean = (L(f[k]) for k in (
            "rows_rnd", "lane_max_rnd", "lane_mean_rnd", "lane_p99_rnd", "pieces_rnd", "col_edges_rnd", "pe_rnd_max",
            "pe_rnd_p99", "pe_rnd_mean"))
        print("  lvl/rnd  rows_lvl  edges_in_lvl | rows_rnd lane_mean lane_p99 lane_max pieces | col_edges  pe_mean pe_p99 pe_max | chip round")
        for i in range(int(f["NR"])):
            c = CHIP_ROUNDS.get(n, [0] * 99)[i]
            print(f"  {i:3d} {rows_l[i] if i < len(rows_l) else 0:10.0f} {e_l[i] if i < len(e_l) else 0:12.0f} | {rr[i]:9.0f} "
                  f"{lmean[i]:8.0f} {lp99[i]:8.0f} {lm[i]:8.0f} {pc[i]:4.0f} | {ce[i]:11.0f} {pmean[i]:7.1f} {pp[i]:6.0f} {pm[i]:6.0f} | {c:6d}")


if __name__ == "__main__":
    main()
