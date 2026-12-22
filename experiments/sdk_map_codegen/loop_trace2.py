"""loop_trace2.py <sim.log> <PE e.g. P5.2> <n>: every loop whose instructions issue ~n times on that PE, grouped
by contiguous addresses; for each: instruction count, one steady-state iteration (issue + execute lines) and the
period histogram. (loop_trace.py assumes one such loop.)"""
import re, sys, collections

log, pe, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
pat = re.compile(r"^@(\d+) " + re.escape(pe) + r": .*?Msg: \[(IS|EX) OP\](.*)$")
addr_re = re.compile(r"(0x[0-9a-f]+): (T\S+)\s+(\S+)")
lines = []
for ln in open(log, errors="replace"):
    m = pat.match(ln)
    if m:
        lines.append((int(m.group(1)), m.group(2), m.group(3).rstrip()))
cnt = collections.Counter()
for c, kind, rest in lines:
    if kind == "IS":
        m = addr_re.search(rest)
        if m:
            cnt[m.group(1)] += 1
hot = sorted((int(a, 16) for a, k in cnt.items() if n - 2 <= k <= n + 2))
groups, cur = [], []
for a in hot:
    if cur and a - cur[-1] > 8:
        groups.append(cur); cur = []
    cur.append(a)
if cur:
    groups.append(cur)
print(f"{pe}: {len(groups)} loop(s) issued ~{n} times")
for g in groups:
    first = f"0x{g[0]:04x}"
    issues = [i for i, (c, kind, rest) in enumerate(lines) if kind == "IS" and f"{first}:" in rest]
    k = len(issues) // 2
    i0, i1 = issues[k], issues[k + 1]
    c0 = lines[i0][0]
    d = collections.Counter(lines[issues[j + 1]][0] - lines[issues[j]][0] for j in range(len(issues) - 1))
    print(f"\n== loop {first}..0x{g[-1]:04x}: {len(g)} instructions, period histogram {dict(sorted(d.items()))}")
    for c, kind, rest in lines[i0:i1 + 1]:
        print(f"@{c:6d} +{c - c0:3d} {kind} {re.sub(r'  +', ' ', rest)[:140]}")
