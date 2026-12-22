"""loop_trace.py <sim.log> <PE e.g. P5.2> <n> : find the instructions issued n times (the @map loop body)
and print one steady-state iteration: issue (IS) and execute (EX) lines with cycle numbers."""
import re, sys, collections
log, pe, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
pat = re.compile(r"^@(\d+) " + re.escape(pe) + r": .*?Msg: \[(IS|EX) OP\](.*)$")
lines = []
for ln in open(log, errors="replace"):
    m = pat.match(ln)
    if m: lines.append((int(m.group(1)), m.group(2), m.group(3).rstrip(), ln.rstrip()))
addr_re = re.compile(r"(0x[0-9a-f]+): (T\S+)\s+(\S+)")
cnt = collections.Counter()
for c, kind, rest, _ in lines:
    if kind == "IS":
        m = addr_re.search(rest)
        if m: cnt[m.group(1)] += 1
hot = sorted(a for a, k in cnt.items() if n - 2 <= k <= n + 2)
print(f"{pe}: {len(lines)} trace lines; addresses issued ~{n} times: {len(hot)}")
for a in hot: print("  ", a, cnt[a])
# pick iteration ~n/2: the k-th issue of the first hot address, until its (k+1)-th issue
first = hot[0]
issues = [i for i, (c, kind, rest, _) in enumerate(lines) if kind == "IS" and f"{first}:" in rest]
k = len(issues) // 2
i0, i1 = issues[k], issues[k + 1]
c0, c1 = lines[i0][0], lines[i1][0]
print(f"\niteration {k}: cycles {c0} .. {c1}  ({c1 - c0} cycles between issues of {first})\n")
for c, kind, rest, raw in lines[i0:i1 + 1]:
    print(f"@{c:6d} +{c - c0:3d} {kind} {re.sub(r'  +', ' ', rest)[:150]}")
# cycles-per-iteration histogram over all iterations
d = collections.Counter(lines[issues[j + 1]][0] - lines[issues[j]][0] for j in range(len(issues) - 1))
print("\nperiod histogram (cycles: count):", dict(sorted(d.items())))
