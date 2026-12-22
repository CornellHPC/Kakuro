#!/usr/bin/env python3
"""start_scan.py [-v]: how a solve starts in every build under $WORK/final (read-only).

  wafer       --go-start N (kernel GOSTART): the launch arms the PEs, the solve starts on a wavelet from PE (0, S - 1)
  host+align  each PE starts at its own launch, after an aligned wait (--align)
  host        each PE starts at its own launch

The wafer start exists in the single-solve kernel only (compile_dld.py: no --mirror, --batch, --fused or --pca), so a
fused, stored-once, batched or PCA / Lanczos build is host+align by construction. Prints one line per set x kernel
kind x start (and every build with -v). One start per kind of result; this is the check.
"""
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict

F = os.path.join(os.environ.get("WORK", os.path.expanduser("~/kakuro/work")), "final")
pats = ["hw*/dld_S755_*", "*/hw/dld_S755_*", "*/*/hw/dld_S755_*"]
dirs = sorted({d for p in pats for d in glob.glob(os.path.join(F, p)) if os.path.isfile(d + "/artifact_path.json")})
rows = []
for d in dirs:
    try:
        a = json.load(open(d + "/artifact_path.json"))
    except Exception as e:
        print("ERR", d, str(e)[:60])
        continue
    ca = a.get("cslc_args") or ""
    P = a.get("params") or {}
    g = re.search(r"GOSTART:(\d+)", ca)
    al = re.search(r"ALIGN:(\d+)", ca)
    m = a.get("matrix") or {}
    pl = a.get("plan") or {}

    def flag(k):
        v = P.get(k)
        return int(v) if isinstance(v, (int, float)) else (1 if v else 0)
    kern = []
    if flag("MIRROR") or pl.get("mirror"):
        kern.append("stored-once")
    if m.get("fused") or pl.get("fused") or flag("FUSED"):
        kern.append("fused")
    if flag("NPC") or flag("PCA"):
        kern.append("pca")
    if flag("NB") > 1:
        kern.append("batch%d" % flag("NB"))
    if m.get("down") or pl.get("down"):
        kern.append("down")
    if not kern:
        kern.append("up")
    if m.get("general"):
        kern.append("general")
    rel = os.path.relpath(d, F)
    rows.append((rel.split("/dld_S755_")[0], rel.split("dld_S755_")[1], "+".join(kern), int(g.group(1)) if g else 0, int(al.group(1)) if al else -1))
if "-v" in sys.argv:
    for r in rows:
        print("%-18s %-22s %-22s go=%-6d align=%-3d" % r)
summ = defaultdict(Counter)
ex = defaultdict(list)
tot = Counter()
for st, n, k, g, al in rows:
    mode = "wafer" if g else ("host+align" if al >= 0 else "host")
    summ[(st, k)][mode] += 1
    ex[(st, k, mode)].append(n)
    single = k in ("up", "down", "up+general", "down+general")
    tot[("single solve" if single else "operator / PCA / batch", mode)] += 1
print("set | kernel | start: count (names when <= 10)")
for (st, k) in sorted(summ):
    for mode, c in sorted(summ[(st, k)].items()):
        names = ex[(st, k, mode)]
        print("%-18s | %-20s | %-10s %3d  %s" % (st, k, mode, c, " ".join(names) if c <= 10 else " ".join(names[:5]) + " ..."))
print("totals:", ", ".join("%s %s %d" % (k[0], k[1], v) for k, v in sorted(tot.items())), "| builds", len(rows))
