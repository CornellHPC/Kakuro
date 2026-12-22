#!/usr/bin/env python3
"""gen_score.py <sealed_gen file> <gen dir> [<base_pm.py output>] [--mhz 750] [--out score.md]

The general factors on the wafer (REPRODUCE.md §7), after the jobs:
  1. kernel cycles against the sealed lane prediction (the file's `lane`: aligned start) and the bound P:
     chip = median over the 12 barrier'd solves of the max over PEs (dld_times.npz 'solves'), error =
     (prediction - chip) / chip;
  2. one solve end to end (bytes, pack, link one at a time / 8 queued, unpack, complete, the probe's H2D / D2H split);
  3. with the baselines' output: the wafer's kernel and complete times against cuSPARSE's solve phase (A100) and the
     CPU node (serial, best level-scheduled), in the wafer's precision (f32) and in f64.
Reads <gen dir>/run_<case>.out and <gen dir>/hw/dld_S755_<case>/dld_times.npz; nothing is read before the sealed
file exists (it is an argument)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for d in (HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", "..", "twin", "diag", "final")):   # usernode: final/gen + final
    if os.path.exists(os.path.join(d, "g1m_score.py")):
        sys.path.insert(0, d)
from g1m_score import chip_of, fl, parse_run  # noqa: E402


def main():
    a = sys.argv[1:]
    mhz, out = 750.0, None
    if "--mhz" in a:
        i = a.index("--mhz"); mhz = float(a[i + 1]); del a[i:i + 2]
    if "--out" in a:
        i = a.index("--out"); out = a[i + 1]; del a[i:i + 2]
    sealed, D = a[0], a[1]
    base = {}
    if len(a) > 2:
        for ln in open(a[2]):
            if ln.startswith("BASE,"):
                r = json.loads(ln[5:]); base[r["name"]] = r
    cases = []
    for ln in open(sealed):
        if ln.startswith("PRED_GEN,"):
            f = ln.strip().split(",")
            cases.append((f[1], dict(x.split("=", 1) for x in f[2:] if "=" in x)))
    L = []
    P = L.append
    P(f"### General factors on the wafer: kernel cycles against the sealed lane prediction ({os.path.basename(sealed)}) "
      f"and the bound P\n")
    P("| case | factor | class map | rounds | chip median (min–max, n) | lane | lane err | P | chip / P | first-solve status |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    runs, errs = {}, []
    for n, k in cases:
        r = parse_run(f"{D}/run_{n}.out"); c = chip_of(f"{D}/hw/dld_S755_{n}/dld_times.npz"); runs[n] = (r, c)
        lane, pb = fl(k, "lane"), fl(k, "P")
        if c is None:
            why = "watchdog" if r["watchdog"] else ("no run yet" if not r["seq"] and not r["exit"] else f"no times (exit {r['exit']})")
            P(f"| {n} | {k['matrix']} | {k['sched']} | {int(k['rounds']):,} | {why} | {lane:,.0f} | | "
              f"{pb:,.0f} | | {r['status']} |".replace("nan", "not run"))
            continue
        e = 100 * (lane - c[0]) / c[0]; errs.append(e)
        P(f"| {n} | {k['matrix']} | {k['sched']} | {int(k['rounds']):,} | {c[0]:,.0f} ({c[1]:,}–{c[2]:,}, {c[3]}) | "
          f"{lane:,.0f} | {e:+.2f} % | {pb:,.0f} | {c[0] / pb:.2f} | {r['status']} |".replace("nan", "not run"))
    if errs:
        ae = [abs(e) for e in errs]
        P(f"\n**lane model, valued general factors:** {len(errs)} cases, mean |error| {sum(ae) / len(ae):.2f} %, max |error| "
          f"{max(ae):.2f} %, signed mean {sum(errs) / len(errs):+.2f} % (constants fitted on binary GRG kernels: an "
          f"extrapolation)")
    P(f"\n### One solve end to end, kernel at {mhz:.0f} MHz\n")
    P("| case | x MB | y MB | pack ms | link, one at a time ms | link, 8 queued ms / solve | unpack ms | complete, one ms | "
      "complete, queued ms | kernel cycles (median) | kernel ms | probe: one solve ms | H2D done ms | rest = D2H ms | "
      "status, checks |\n" + "|---" * 15 + "|")
    e2e = {}
    for n, k in cases:
        r, c = runs[n]
        if not r["seq"]:
            continue
        s1, s8, b, p = r["seq"].get("nbr1", {}), r["seq"].get("nbr8", {}), r["seq"].get("bar", {}), r["probe"]
        cyc = c[0] if c else fl(b, "rep_cycles_median")
        kern = cyc / (mhz * 1e3)
        tot, h2d = fl(p, "median_ms"), fl(p, "h2d_done_ms")
        chk = ",".join(f"{s}:{d.get('checked', '?')}" for s, d in sorted(r["seq"].items()))
        e2e[n] = (kern, fl(s1, "complete_median_ms"), fl(s8, "complete_median_ms"))
        P(f"| {n} | {fl(s1, 'x_MB'):.2f} | {fl(s1, 'y_MB'):.2f} | {fl(s1, 'pack_ms'):.3f} | {fl(s1, 'io_median_ms'):.3f} | "
          f"{fl(s8, 'io_median_ms'):.3f} | {fl(s1, 'unpack_ms'):.3f} | {fl(s1, 'complete_median_ms'):.3f} | "
          f"{fl(s8, 'complete_median_ms'):.3f} | {cyc:,.0f} | {kern:.3f} | {tot:.3f} | {h2d:.3f} | "
          f"{tot - h2d - kern:.3f} | {r['status'] or '?'} {chk} |")
    if base and e2e:
        r0 = next(iter(base.values()))
        P(f"\n### Against the baselines ({r0['gpu']}; {r0['cpu']}; medians of {r0['reps']} solves), ms per solve\n")
        P("| case | factor | wafer kernel | wafer complete, one / 8 queued | cuSPARSE solve f32 (f64) | CPU serial f32 (f64) | "
          "CPU best level-scheduled f32 (threads; f64) | kernel vs GPU / best CPU (f32) | complete, queued vs GPU / best CPU (f32) |")
        P("|---|---|---|---|---|---|---|---|---|")
        for n, k in cases:
            if n not in e2e or k["matrix"] not in base:
                continue
            b = base[k["matrix"]]
            l32 = {int(x.split("_")[1][5:]): v for x, v in b.items() if x.startswith("c_level") and x.endswith("_f32_ms")}
            l64 = {int(x.split("_")[1][5:]): v for x, v in b.items() if x.startswith("c_level") and x.endswith("_f64_ms")}
            t32 = min(l32, key=l32.get); cpu = min(l32[t32], b["c_serial_f32_ms"])
            kern, one, que = e2e[n]
            P(f"| {n} | {k['matrix']} | {kern:.3f} | {one:.3f} / {que:.3f} | {b['gpu_solve_f32_ms']:.3f} "
              f"({b['gpu_solve_f64_ms']:.3f}) | {b['c_serial_f32_ms']:.3f} ({b['c_serial_f64_ms']:.3f}) | "
              f"{l32[t32]:.3f} ({t32}; {min(l64.values()):.3f}) | {b['gpu_solve_f32_ms'] / kern:.1f}× / {cpu / kern:.1f}× | "
              f"{b['gpu_solve_f32_ms'] / que:.2f}× / {cpu / que:.2f}× |")
        P("\n(best CPU = the faster of the serial solve and the best level-scheduled thread count; the GPU's and the CPU's "
          "numbers are the solve phase with the vectors resident, the wafer's complete time includes the host link.)")
    s = "\n".join(L) + "\n"
    if out:
        open(out, "w").write(s)
    print(s)


if __name__ == "__main__":
    main()
