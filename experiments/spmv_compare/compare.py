#!/usr/bin/env python3
"""
compare.py — read the two run logs and print the comparison.

ours (testing/run_test.py):  RESULT,max_nnz,tl_min,tl_mean,tl_max,tr_min,tr_mean,tr_max,tt_min,tt_mean,tt_max,status
                             plus "  H2D transfer:  <s>s"
hypersparse_worker.py:        RESULT,hypersparse,W,H,rows,cols,nnz,max_local_nnz,cycles,us,mem_bytes,x_h2d_s,status
both, end to end:             RESULT_E2E,<who>,W,H,nnz,A_s,x_s,init_s,kernel_s,y_s,first_total_s,solve_min_s,solve_median_s,reps,rep_status
  (init_s = ours: y_partial zero H2D; hypersparse: chip-wide f_sync)
"""
import re
import sys

CLOCK = 0.85e9

def last(pattern, text, default=None):
    m = re.findall(pattern, text, re.M)
    return m[-1] if m else default

ours_log, hs_log = sys.argv[1], sys.argv[2]
o = open(ours_log).read(); h = open(hs_log).read()

o_res = last(r"^RESULT,(.*)$", o, "")
o_f = o_res.split(",") if o_res else []
o_h2d = float(last(r"H2D transfer:\s+([0-9.]+)s", o, "nan"))
o_mem_nnz = int(o_f[0]) if o_f else 0
o_tl = int(o_f[3]) if o_f else 0
o_tt = int(o_f[9]) if o_f else 0
o_status = o_f[10] if len(o_f) > 10 else "?"

h_res = last(r"^RESULT,hypersparse,(.*)$", h, "")
h_f = h_res.split(",") if h_res else []
(W, H, rows, cols, nnz, h_maxnnz, h_cyc, h_us, h_mem, h_xh2d, h_status) = (
    (int(h_f[0]), int(h_f[1]), int(h_f[2]), int(h_f[3]), int(h_f[4]), int(h_f[5]),
     int(h_f[6]), float(h_f[7]), int(h_f[8]), float(h_f[9]), h_f[10]) if len(h_f) >= 11 else
    (0, 0, 0, 0, 0, 0, 0, 0.0, 0, 0.0, "?"))

o_mem = 8 * o_mem_nnz   # i32 row + col per nnz (x/y buffers excluded)
print(f"matrix {rows}x{cols} nnz={nnz:,}  grid {W}x{H}")
print(f"{'':28} {'ours':>14} {'hypersparse':>14}")
print(f"{'max nnz / PE':28} {o_mem_nnz:>14,} {h_maxnnz:>14,}")
print(f"{'index/value bytes per PE':28} {o_mem:>14,} {h_mem:>14,}")
print(f"{'local cycles (max PE)':28} {o_tl:>14,} {'-':>14}")
print(f"{'kernel cycles (max PE)':28} {o_tt:>14,} {h_cyc:>14,}")
print(f"{'kernel us @850MHz':28} {o_tt/CLOCK*1e6:>14.2f} {h_us:>14.2f}")
print(f"{'x H2D wall (s)':28} {o_h2d:>14.4f} {h_xh2d:>14.4f}")
print(f"{'kernel + x H2D (us)':28} {o_tt/CLOCK*1e6 + o_h2d*1e6:>14.1f} {h_us:>14.2f}")
print(f"{'status':28} {o_status:>14} {h_status:>14}")
if o_tt and h_cyc:
    print(f"\nkernel-only ratio hypersparse/ours = {h_cyc/o_tt:.2f}x  "
          f"(note: hypersparse window includes moving x through the fabric; ours pre-places x by memcpy)")


def e2e(text, who):
    r = last(rf"^RESULT_E2E,{who},(.*)$", text, "")
    f = r.split(",") if r else []
    if len(f) < 13:
        return None
    k = ("W", "H", "nnz", "A", "x", "init", "kernel", "y", "first", "smin", "smed", "reps", "rep")
    return dict(zip(k, [int(f[0]), int(f[1]), int(f[2])] + [float(v) for v in f[3:11]] + [int(f[11]), f[12]]))


eo, eh = e2e(o, "ours"), e2e(h, "hypersparse")
if eo and eh:
    ms = lambda v: f"{v*1e3:14.3f}"   # noqa: E731
    print("\nend to end, host wall clock (ms), blocking copies:")
    print(f"{'':28} {'ours':>14} {'hypersparse':>14}")
    print(f"{'A on (once per matrix)':28} {ms(eo['A'])} {ms(eh['A'])}")
    print(f"{'x on':28} {ms(eo['x'])} {ms(eh['x'])}")
    print(f"{'init (y zero / f_sync)':28} {ms(eo['init'])} {ms(eh['init'])}")
    print(f"{'kernel launch (blocking)':28} {ms(eo['kernel'])} {ms(eh['kernel'])}")
    print(f"{'y off':28} {ms(eo['y'])} {ms(eh['y'])}")
    print(f"{'first solve total':28} {ms(eo['first'])} {ms(eh['first'])}")
    print(f"{'per solve, A resident, min':28} {ms(eo['smin'])} {ms(eh['smin'])}")
    print(f"{'per solve, A resident, med':28} {ms(eo['smed'])} {ms(eh['smed'])}")
    print(f"{'repeats (n, status)':28} {str(eo['reps']) + ' ' + eo['rep']:>14} {str(eh['reps']) + ' ' + eh['rep']:>14}")
