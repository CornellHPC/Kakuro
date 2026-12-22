#!/usr/bin/env python3
"""solve_breakdown.py <stats.tsv> <host.md> [--mhz 750] [--case plain:timeline_back_to_back]: one solve end to end,
split as far as the probe can split it (pack, H2D call, kernel, the rest, unpack), from medians of WARM trials only
(t10_stats.py rows).

g1m_score.py's end-to-end table takes pack and unpack from the driver's RESULT_SOLVE line, which prints them as the
MINIMUM over the trials (run_dld_test.py: pack_ms = ir[:,0].min()), next to link and complete as medians; this table
uses the warm-trial median for every column.
  pack, unpack, link, complete    sequence nbr1 (one solve at a time) / nbr8 (8 queued, per solve)
  H2D call, rest                  probe case (default plain:timeline_back_to_back): H2D call = h2d_done_ms, when the
                                  H2D call returns, BEFORE its data is on every PE; rest_ms = total - H2D
                                  done = the input's landing + launch call + kernel + D2H (the launch handle is done
                                  before the H2D handle, so it does not mark the kernel's end).
                                  The column `rest - kernel` is all of that but the kernel: D2H alone only
                                  when the input is small (UP: 0.03-0.2 MB in); a DOWN input of tens of MB lands in it.
  kernel                          host.md's kernel cycles (dld_times.npz: median over the timed solves of the max over
                                  PEs) / --mhz
  threads, x MB                   host.md
"""
import re
import sys

a = sys.argv[1:]
mhz = float(a[a.index("--mhz") + 1]) if "--mhz" in a else 750.0
case = a[a.index("--case") + 1] if "--case" in a else "plain:timeline_back_to_back"
tsv, host = a[0], a[1]

S = {}
hdr = None
for ln in open(tsv):
    f = ln.rstrip("\n").split("\t")
    if hdr is None:
        hdr = f
        continue
    d = dict(zip(hdr, f))
    S[(d["job"], d["group"], d["field"])] = d

H = {}
for ln in open(host):
    if not ln.startswith("| ") or ln.startswith("| job"):
        continue
    c = [x.strip() for x in ln.strip().strip("|").split("|")]
    H[c[0]] = dict(thr=c[2], xmb=c[3], cyc=float(c[10].replace(",", "")), st=c[11])


def med(job, group, field):
    d = S.get((job, group, field))
    if not d:
        return float("nan"), 0
    return float(d["median_warm"]), int(d["n_warm"])


def chrom(n):
    m = re.search(r"chr(\d+)", n)
    return int(m.group(1)) if m else 99


print(f"| genome | threads (timed on) | x MB (useful) | pack | H2D call returns | kernel ({mhz:.0f} MHz) | rest - kernel (input landing, launch, D2H) | unpack | "
      "probe total | link, one at a time | complete, one at a time | link, 8 queued / solve | complete, 8 queued / solve | "
      "n warm (solve / probe) | status |")
print("|---" * 15 + "|")
for job in sorted(H, key=chrom):
    h = H[job]
    pk, n1 = med(job, "nbr1", "pack_ms")
    up, _ = med(job, "nbr1", "unpack_ms")
    l1, _ = med(job, "nbr1", "io_ms")
    c1, _ = med(job, "nbr1", "complete_ms")
    l8, _ = med(job, "nbr8", "io_ms")
    c8, _ = med(job, "nbr8", "complete_ms")
    h2d, npr = med(job, case, "h2d_done_ms")
    rest, _ = med(job, case, "rest_ms")
    tot, _ = med(job, case, "total_ms")
    k = h["cyc"] / (mhz * 1e3)
    print(f"| chr{chrom(job)} | {h['thr']} | {h['xmb']} | {pk:.3f} | {h2d:.3f} | {k:.3f} | {rest - k:.3f} | {up:.3f} | "
          f"{tot:.3f} | {l1:.3f} | {c1:.3f} | {l8:.3f} | {c8:.3f} | {n1} / {npr} | {h['st']} |")
print(f"\nms, medians of the warm trials (first two of a sequence dropped); probe case `{case}`; probe total = median of the trials' totals; "
      "each of the three columns before it is a median of its own, so their sum is close to it, not equal; the probe's total is not the nbr1 link (another "
      "sequence).")
