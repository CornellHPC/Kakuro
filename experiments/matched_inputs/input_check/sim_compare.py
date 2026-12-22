"""sim_compare.py <tag> [ordered]: input_digests.py expect (<tag>.expect) against the driver's own packs (<tag>.draws).
Unordered (solves, operator): every expected vector is packed by the driver, and every packed vector is expected.
Ordered (PCA): the sequence of io.pack_x vectors equals the expected sequence."""
import sys

tag = sys.argv[1]
ordered = len(sys.argv) > 2 and sys.argv[2] == "ordered"
exp = [ln.rstrip("\n").split("\t") for ln in open(f"{tag}.expect") if ln.startswith("EXPECT")]
packs = [ln.rstrip("\n").split("\t") for ln in open(f"{tag}.draws") if ln.startswith("PACK")]
ended = any(ln.startswith("END") for ln in open(f"{tag}.draws"))
e_sha = [(r[1], int(r[2]), r[3]) for r in exp]
p_sha = [(r[1], int(r[2]), r[3], r[4] if len(r) > 4 else "") for r in packs]
print(f"{tag}: {len(e_sha)} expected, {len(p_sha)} packs, driver ended={ended}")
if not ordered:
    ps = {s for _w, _n, s, _site in p_sha}
    es = {s for _r, _n, s in e_sha}
    miss = [r for r in e_sha if r[2] not in ps]
    extra = sorted({(w, n, s, site) for w, n, s, site in p_sha if s not in es})
    for r in e_sha:
        print(f"  {'ok  ' if r[2] in ps else 'MISS'} {r[0]} n={r[1]} {r[2][:16]}")
    for w, n, s, site in extra:
        print(f"  EXTRA pack not expected: {w} n={n} {s[:16]} at {site}")
    print(f"RESULT {tag}: {'MATCH' if not miss and not extra else 'DIFF'} ({len(miss)} missing, {len(extra)} extra)")
else:
    seq = [(s, n, site) for w, n, s, site in p_sha if w == "io.pack_x"]
    k = min(len(seq), len(e_sha))
    bad = 0
    for i in range(max(len(seq), len(e_sha))):
        a = e_sha[i] if i < len(e_sha) else ("-", 0, "-")
        b = seq[i] if i < len(seq) else ("-", 0, "-")
        same = a[2] == b[0]
        bad += not same
        print(f"  {'ok  ' if same else 'DIFF'} #{i} {a[0]} n={a[1]} exp {a[2][:16]} got {b[0][:16]} at {b[2]}")
    print(f"RESULT {tag}: {'MATCH' if bad == 0 else 'DIFF'} ({bad} of {max(len(seq), len(e_sha))} positions differ, "
          f"compared {k})")
