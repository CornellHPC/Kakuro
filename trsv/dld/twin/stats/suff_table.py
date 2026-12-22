#!/usr/bin/env python3
"""suff_table.py <results.txt> [reference name, default real] — the statistics-sufficiency table: every generated graph
(suff_gen.py) against the real one (the same frozen twin, --nolog)."""
import sys

WHAT = dict(
    real_stored="real graph, the stored schedule (h build)",
    real="real graph, placement re-run",
    d="real, rows permuted inside levels (labels only)",
    a="K, levels, rows/level, edges/child level; parents uniform over earlier levels",
    b="a + edges per (child level, parent level)",
    c="b + every row's in/out degrees per level (configuration model)",
    e="c, but consecutive-level edges keep the real wiring",
    f="c, but only consecutive-level edges re-paired",
)
rows = {}
for ln in open(sys.argv[1]):
    if not ln.startswith("SUFF,"):
        continue
    p = ln.strip().split(",")
    d = dict(x.split("=", 1) for x in p[2:] if "=" in x)
    rows[p[1]] = d                                   # the last line of a name wins
ref = sys.argv[2] if len(sys.argv) > 2 else "real"
T0, M0 = float(rows[ref]["twin_max"]), float(rows[ref]["twin_mean"])
print(f"reference {ref}: twin max {T0:,.0f} mean {M0:,.0f}")
print(f"{'graph':12s} {'twin max':>9s} {'vs real':>8s} {'mean':>8s} {'vs real':>8s} {'window':>7s} {'lane':>7s} {'placer':>7s} "
      f"{'NR':>3s} {'MAX_CH':>6s} {'MAX_NNZ':>7s} {'SLOTS':>6s} {'B/PE':>6s} {'unseen':>6s}  statistics kept")
order = sorted(rows, key=lambda k: (0 if k.startswith("real") else 1, "dfecba".find(k[0]), k))
for k in order:
    d = rows[k]
    T, M = float(d["twin_max"]), float(d["twin_mean"])
    w = d.get("classes", "").split(":l")[-1]
    key = k if k.startswith("real") else k[0]
    print(f"{k:12s} {T:9,.0f} {100 * (T / T0 - 1):+7.2f}% {M:8,.0f} {100 * (M / M0 - 1):+7.2f}% {w:>7s} {d.get('lane', ''):>7s} "
          f"{d.get('placer', ''):>7s} {d['NR']:>3s} {d['MAX_CH']:>6s} {d['MAX_NNZ']:>7s} {d['MAX_SLOTS']:>6s} {d['bytes_pe']:>6s} "
          f"{d.get('unseen', ''):>6s}  {WHAT.get(key, '')}")
