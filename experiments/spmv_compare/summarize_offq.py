#!/usr/bin/env python3
"""
summarize_offq.py — one table from the hardware comparison logs written by trsv/launch_offqueue.sh
($LOGS/offq_spmv_<W>x<H>_ch<C>_*.log and offq_hs_<W>x<H>_ch<C>_*.log; newest log per tag).

  python3 summarize_offq.py [LOGDIR] [FILTER]      e.g. FILTER=strong, weak, 64x64

Columns per config: kernel cycles (ours: max over PEs of per-PE end - start, after a pre-launch barrier;
theirs: max end - min start after their allreduce sync, reference-clock corrected), and the end-to-end
host wall clock from RESULT_E2E: first solve (A + x + init + kernel + y) and per solve with A resident
(x + kernel + y; ours also re-zeroes y), min over repeats.
"""
import glob
import os
import re
import sys

LOGDIR = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("LOGS", os.path.expanduser("~/kakuro/logs"))


def newest(kind, tag):
    fs = sorted(glob.glob(os.path.join(LOGDIR, f"offq_{kind}_{tag}_*.log")))
    return fs[-1] if fs else None


def last(pat, text):
    m = re.findall(pat, text, re.M)
    return m[-1] if m else None


rows = []
FILTER = sys.argv[2] if len(sys.argv) > 2 else ""          # e.g. "strong" or "weak_a1.0"


def sort_key(t):
    m = re.match(r"(\d+)x(\d+)_ch(\d+)$", t)              # spmv_compare weak-scaling configs
    if m:
        return (0, "", int(m.group(1)), int(m.group(3)))
    m = re.match(r"(strong|weak)_a([\d.]+)_ch(\d+)$", t)  # paper configs
    if m:
        return (1, m.group(1), float(m.group(2)), int(m.group(3)))
    return (2, t, 0, 0)


tags = sorted({re.sub(r"_\d{8}_\d{6}\.log$", "", os.path.basename(f))[len("offq_spmv_"):]
               for f in glob.glob(os.path.join(LOGDIR, "offq_spmv_*.log"))}, key=sort_key)
tags = [t for t in tags if FILTER in t]
for tag in tags:
    fo, fh = newest("spmv", tag), newest("hs", tag)
    if not (fo and fh):
        continue
    o, h = open(fo).read(), open(fh).read()
    r_o = last(r"^RESULT,(\d+,.*)$", o)
    r_h = last(r"^RESULT,hypersparse,(.*)$", h)
    e_o = last(r"^RESULT_E2E,ours,(.*)$", o)
    e_h = last(r"^RESULT_E2E,hypersparse,(.*)$", h)
    if not (r_o and r_h and e_o and e_h):
        rows.append((tag, None))
        continue
    ro, rh, eo, eh = r_o.split(","), r_h.split(","), e_o.split(","), e_h.split(",")
    bar = "barrier after H2D" in o
    rows.append((tag, dict(nnz=int(eo[2]), cyc_o=int(ro[9]), cyc_h=int(rh[6]), st_o=ro[10], st_h=rh[10],
                           first_o=float(eo[8]), first_h=float(eh[8]), solve_o=float(eo[9]), solve_h=float(eh[9]),
                           rep_o=eo[12], rep_h=eh[12], bar=bar, x_o=float(eo[4]), y_o=float(eo[7]),
                           x_h=float(eh[4]), y_h=float(eh[7]))))

print(f"{'config':18} {'nnz':>13} | {'kernel cycles':>23} {'ratio':>6} | {'first solve ms':>17} | "
      f"{'per solve ms (A res.)':>21} | status")
print(f"{'':18} {'':>13} | {'ours':>11} {'theirs':>11} {'h/o':>6} | {'ours':>8} {'theirs':>8} | "
      f"{'ours':>10} {'theirs':>10} |")
for tag, d in rows:
    if d is None:
        print(f"{tag:18} incomplete logs")
        continue
    print(f"{tag:18} {d['nnz']:>13,} | {d['cyc_o']:>11,} {d['cyc_h']:>11,} {d['cyc_h']/d['cyc_o']:>6.1f} | "
          f"{d['first_o']*1e3:>8.3f} {d['first_h']*1e3:>8.3f} | {d['solve_o']*1e3:>10.3f} {d['solve_h']*1e3:>10.3f} | "
          f"{d['st_o']}/{d['st_h']} rep {d['rep_o']}/{d['rep_h']}{'' if d['bar'] else ' (ours: no barrier)'}")
