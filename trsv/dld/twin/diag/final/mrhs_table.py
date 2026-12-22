#!/usr/bin/env python3
"""mrhs_table.py <mrhs/results.txt> [--mhz 750]: several right-hand sides on the final kernels (REPRODUCE.md §5).
One row per build and sequence: milliseconds per application (complete = pack + link + unpack; the drivers divide a
queued / batched / iterated sequence by its applications), the kernel's cycles where the sequence reports them, and
the check. A build that ran twice: the last block wins. Then the paper's three numbers per operator: one at a time,
batches queued (the best btr), m applications per launch (the best itr)."""
import re
import sys

a = sys.argv[1:]
mhz = 750.0
if "--mhz" in a:
    i = a.index("--mhz"); mhz = float(a[i + 1]); del a[i:i + 2]
blocks, cur = {}, None
for ln in open(a[0], errors="replace"):
    m = re.match(r"== (\S+) \(result\)", ln)
    ln = ln.strip()                      # hw_io.sh indents the lines it copies from the launch log
    if m:
        cur = m.group(1); blocks[cur] = []
    elif ln.startswith("== "):           # a block marked lost / void: not a result
        cur = None
    elif cur and ln.startswith(("RESULT_SOLVE,", "RESULT_MIRROR_IO,", "RESULT,", "RESULT_MIRROR,")) or (cur and "WATCHDOG" in ln):
        blocks[cur].append(ln)


def kv(line):
    return dict(x.split("=", 1) for x in line.split(",") if "=" in x)


def fl(d, k):
    try:
        return float(d[k])
    except (KeyError, ValueError):
        return float("nan")


print("| build | sequence | batch | applications timed | complete ms / application, median (min) | link ms / application, "
      "median | kernel cycles, median | kernel ms | checked |")
print("|---" * 9 + "|")
best = {}
for n, ls in blocks.items():
    if any("WATCHDOG" in x for x in ls):
        print(f"| {n} | watchdog | | | | | | | |")
    for x in ls:
        if not x.startswith(("RESULT_SOLVE,", "RESULT_MIRROR_IO,")):
            continue
        d = kv(x); s = d.get("seq", "?")
        cyc = fl(d, "rep_cycles_median"); cm = fl(d, "complete_median_ms")
        cyc = cyc if cyc > 0 else float("nan")      # -1: the sequence does not read the counters
        print(f"| {n} | {s} | {d.get('batch', '')} | {d.get('solves', '')} | {cm:.3f} ({fl(d, 'complete_min_ms'):.3f}) | "
              f"{fl(d, 'io_median_ms'):.3f} | {cyc:,.0f} | {cyc / (mhz * 1e3):.3f} | {d.get('checked', '?')} |".replace("nan", "-"))
        kind = re.match(r"[a-z]+", s).group(0)
        grp = {"nbr": "one at a time" if s == "nbr1" else "queued", "opr": "one at a time, device layout", "plr": "queued",
               "btr": "batches queued", "itr": "m per launch", "itar": "m per launch, all outputs"}.get(kind)
        if grp and cm == cm and (grp not in best.get(n, {}) or cm < best[n][grp][0]):
            best.setdefault(n, {})[grp] = (cm, s)
print("\n| build | " + " | ".join(g for g in ("one at a time", "one at a time, device layout", "queued", "batches queued",
                                              "m per launch", "m per launch, all outputs")) + " |")
print("|---" * 7 + "|")
for n, b in best.items():
    print(f"| {n} | " + " | ".join(f"{b[g][0]:.3f} ({b[g][1]})" if g in b else "" for g in
                                   ("one at a time", "one at a time, device layout", "queued", "batches queued",
                                    "m per launch", "m per launch, all outputs")) + " |")
print("\n(ms per application, the best sequence of each kind in brackets)")
