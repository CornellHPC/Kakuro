"""digest_check.py <input_digests.tsv> <runs dir>: summary of the table + query digests against the recorded JSONs."""
import collections
import csv
import json
import os
import sys

tsv, runs = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(tsv), delimiter="\t"))
logs = collections.OrderedDict()
for r in rows:
    logs.setdefault(r["log"], []).append(r)
print(f"{len(logs)} runs, {len(rows)} rows")

bad = [(lg, r["role"], r["checks"]) for lg, rs in logs.items() for r in rs
       if any(w in r["checks"] for w in ("DIFF", "MISSING", "ERROR"))]
warn = sorted({(lg, c) for lg, rs in logs.items() for r in rs for c in r["checks"].split("; ") if c.startswith("WARN")})
print(f"runs with DIFF / MISSING / ERROR: {len({b[0] for b in bad})}")
for b in bad[:20]:
    print("  ", b[0], "|", b[1], "|", b[2][:200])
print(f"warnings: {len(warn)} (runs {len({w[0] for w in warn})})")
for w in warn[:30]:
    print("  ", w[0], "|", w[1])

# what each check said, per check name
cnt = collections.Counter()
for lg, rs in logs.items():
    for c in rs[0]["checks"].split("; "):
        k = c.split(" ")[0] if not c.startswith("LANCZOS_START") else "LANCZOS_START"
        if c.startswith(("order", "sha of", "file")):
            continue
        cnt[(k, "ok" if c.endswith("ok") or c.endswith(": ok") else c[:60])] += 1
print("checks (runs):")
for (k, v), n in sorted(cnt.items()):
    print(f"   {k:14s} {v:60s} {n}")

# per driver / kind
kinds = collections.Counter((rs[0]["driver"], rs[0]["kind"]) for rs in logs.values())
print("runs by driver and kind:")
for (d, k), n in sorted(kinds.items()):
    print(f"   {d:16s} {k:30s} {n}")
graphs = {rs[0]["graph"] for rs in logs.values()}
builds = {rs[0]["build"] for rs in logs.values()}
print(f"distinct graphs (matrix files) {len(graphs)}, builds {len(builds)}")

# queries against runs/*_query_inputs.json
rec = {}
for fn in os.listdir(runs):
    if fn.endswith("_query_inputs.json"):
        d = json.load(open(os.path.join(runs, fn)))
        for side in ("up", "down"):
            if side in d:
                rec[d[side]["vectors_float32_sha256"]] = f"{fn}:{side}"
nq = okq = 0
for lg, rs in logs.items():
    for r in rs:
        if r["role"].startswith("genotype queries"):
            nq += 1
            hit = rec.get(r["sha256"])
            okq += bool(hit)
            print(f"   query {r['set']:10s} {r['sha256'][:16]} -> {hit or 'NOT IN THE RECORDED JSONs'}")
print(f"queries: {okq} of {nq} equal a recorded vectors_float32_sha256")
