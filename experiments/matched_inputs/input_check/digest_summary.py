"""digest_summary.py <input_digests.tsv>: runs and vectors per graph family and kind (markdown)."""
import collections
import csv
import re
import sys

rows = list(csv.DictReader(open(sys.argv[1]), delimiter="\t"))


def family(g):
    if "g500k/" in g or "g1m/" in g:
        m = re.search(r"(chr\d+)", g)
        return "1M (500k samples)", m.group(1) if m else g
    if "kgp" in g:
        m = re.search(r"(chr\d+)", g)
        return "1000 Genomes", m.group(1) if m else "chr1"      # abl/data/kgpu = 1000 Genomes chr1 unreduced
    if "gen/" in g or g.startswith("lap2d"):
        return "general factors", g.split("/")[-1]
    if "cohort" in g or "coh" in g:
        return "cohort", g
    m = re.search(r"(chr\d+)", g)
    return "400k", m.group(1) if m else g


runs = collections.OrderedDict()
for r in rows:
    runs.setdefault(r["log"], []).append(r)
tab = collections.defaultdict(lambda: [0, 0, set()])
for lg, rs in runs.items():
    fam, chrom = family(rs[0]["graph"])
    kind = rs[0]["kind"]
    if rs[0]["driver"] == "run_pca.py":
        kind = "PCA / Lanczos"
    t = tab[(fam, kind)]
    t[0] += 1
    t[1] += sum(int(r["vectors"] or 0) for r in rs)
    t[2].add(chrom)
print("| graphs | kind | runs | graphs (chromosomes) | vectors hashed |")
print("|---|---|---:|---:|---:|")
for (fam, kind), (n, v, ch) in sorted(tab.items()):
    print(f"| {fam} | {kind} | {n} | {len(ch)} | {v:,} |")
print(f"| all | | {len(runs)} | | {sum(t[1] for t in tab.values()):,} |")
