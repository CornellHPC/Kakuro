#!/usr/bin/env python3
"""
prof_dld.py <log> — where a piece's cycles go, from the event log of a --prof build (PROFPE lines of
run_dld_test.py). Per role (member, leader, diagonal, sorted by distance to the diagonal), summed over
the log: time inside each op (issue -> done), the local work, and the idle time of the PE's main thread.
Busy per op = cycles between its issue and its completion; ops overlap, so the columns do not add up.
"""
import re
import sys
from collections import defaultdict

ID = dict(col_issue=0, col_done=1, apply_end=2, pack_start=3, pack_end=4, s1_issue=5, s1_done=6, s2_issue=7,
          s2_done=8, loc_end=9, bc_issue=10, bc_done=11, root_apply_end=12)


def role(px, py, S, G):
    if px == py:
        return "diag"
    d = abs(px - py)
    return "leader" if (d - 1) % G == 0 else "member"


def load(path):
    meta, pes = {}, {}
    for line in open(path, errors="replace"):
        if line.startswith("PROF_META,"):
            meta = {k: int(v) for k, v in (kv.split("=") for kv in line.strip().split(",")[1:])}
        elif line.startswith("PROFPE,"):
            f = line.strip().split(",", 4)
            px, py = int(f[1]), int(f[2])
            ev = [tuple(int(x) for x in e.split(":")) for e in f[4].split()] if len(f) > 4 else []
            pes[(px, py)] = ev
    return meta, pes


def spans(ev):
    """piece -> {id: t}; sums per interval kind."""
    by = defaultdict(dict)
    for i, p, t in ev:
        by[p].setdefault(i, t)
    tot = defaultdict(int); cnt = defaultdict(int)
    for p, e in by.items():
        for name, a, b in (("col_op", 0, 1), ("apply", 1, 2), ("pack", 3, 4), ("s1_op", 5, 6), ("s2_op", 7, 8),
                           ("local", 8, 9), ("bc_op", 10, 11), ("root_apply", 9, 12)):
            if a in e and b in e:
                tot[name] += e[b] - e[a]; cnt[name] += 1
        if 4 in e and (5 in e or 7 in e):
            tot["pack->stage"] += min(e.get(5, 1 << 60), e.get(7, 1 << 60)) - e[4]
        if 6 in e and 7 in e:
            tot["s1->s2"] += max(0, e[7] - e[6])
        if 8 in e and 3 in e:
            tot["piece(pack->s2 done)"] += e[8] - e[3]; cnt["piece(pack->s2 done)"] += 1
    return tot, cnt, by


def main():
    meta, pes = load(sys.argv[1])
    S, G = meta["S"], meta["G"]
    print(f"S={S} G={G} CHUNK={meta['CHUNK']} PEs logged {len(pes)}")
    agg = defaultdict(lambda: defaultdict(list))
    last = {}
    for (px, py), ev in sorted(pes.items()):
        if not ev:
            continue
        tot, cnt, by = spans(ev)
        r = role(px, py, S, G)
        for k, v in tot.items():
            agg[r][k].append(v)
        agg[r]["end"].append(max(t for _, _, t in ev))
        agg[r]["pieces"].append(len([p for p in by if 3 in by[p]]))
    keys = ["pieces", "end", "piece(pack->s2 done)", "pack", "pack->stage", "s1_op", "s1->s2", "s2_op", "local", "bc_op",
            "root_apply", "col_op", "apply"]
    print(f"{'role':8s} {'PEs':>4s} " + " ".join(f"{k[:12]:>12s}" for k in keys) + "   (mean over PEs of per-PE totals, cycles)")
    for r in ("member", "leader", "diag"):
        if r not in agg:
            continue
        n = len(agg[r]["end"])
        print(f"{r:8s} {n:4d} " + " ".join(f"{(sum(agg[r][k]) / max(1, len(agg[r][k]))):12,.0f}" for k in keys))
    # per-piece timeline of one PE of each role
    if len(sys.argv) > 2:
        for spec in sys.argv[2:]:
            px, py = (int(v) for v in spec.split(","))
            tot, cnt, by = spans(pes[(px, py)])
            print(f"\nPE ({px},{py}) role {role(px, py, S, G)}: per piece  packS packE s1I s1D s2I s2D colI colD applyE")
            for p in sorted(by)[:40]:
                e = by[p]
                print(f"  {p:4d} " + " ".join(f"{e.get(i, -1):8d}" for i in (3, 4, 5, 6, 7, 8, 0, 1, 2)))


if __name__ == "__main__":
    main()
