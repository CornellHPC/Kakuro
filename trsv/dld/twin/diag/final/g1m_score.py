#!/usr/bin/env python3
"""g1m_score.py <sealed prediction file> <g1m dir> [--mhz 750] [--out score.md]
g1m_score.py --one <run_<name>.out> <dld_times.npz>          (parse one launch, for a check)

The sealed 1M test (22 GRGs of 500k samples), after the launches:
  1. model error per genome: chip = median over the 12 barrier'd solves of the max over PEs (dld_times.npz 'solves'),
     against the twin's twin_max (PRED) and the lane model's total (PRED_LANE) of the SEALED file; error =
     (prediction - chip) / chip. Mean |error|, max |error| and the signed mean of each model.
  2. UP solve end to end per genome (g1_chrN_sq), and DOWN (g1_chrN_dn): bytes in / out, pack, link one at a time
     (modes nbr:1 = tag nbr1) and with 8 queued (nbr:8 = nbr8, per solve), unpack, complete, kernel (cycles / --mhz), and one solve's link
     time split (probe, case timeline_back_to_back): H2D done, kernel, the rest (total - H2D done - kernel: input landing, launch, D2H).
Reads the launch logs (g1m/launch/run_<name>.out: the full RESULT lines), nothing else of the chip.
Options: --prefix kg --title "1000 Genomes;6,404 haplotypes" with <dir> = $WORK/final/kgp gives the same tables
for the 1000 Genomes builds (kg_chrN_sq / _dn).
"""
import glob
import os
import re
import sys

import numpy as np


def kv(line):
    d = {}
    for f in line.strip().split(","):
        if "=" in f:
            k, v = f.split("=", 1)
            d[k] = v
    return d


def fl(d, k):
    try:
        return float(d[k])
    except (KeyError, ValueError, TypeError):
        return float("nan")


def parse_run(path):
    """-> dict: seq -> RESULT_SOLVE fields, 'probe' -> fields of the timeline case, 'status', 'watchdog'"""
    r = {"seq": {}, "probe": {}, "status": "", "watchdog": False, "exit": ""}
    if not os.path.exists(path):
        return r
    # run_<name>.out is the launch loop's excerpt (indented RESULT lines, no PROBE lines) and names the launcher's
    # full log after "->": read that one too (the end-to-end tables came out empty without it)
    lines = [ln.strip() for ln in open(path, errors="replace")]
    for ln in list(lines):
        m = re.search(r"launch exit \S+ .*-> (\S+\.log)", ln)
        if m and os.path.exists(m.group(1)):
            lines += [x.strip() for x in open(m.group(1), errors="replace")]
    for ln in lines:
        if ln.startswith("RESULT_SOLVE,"):
            d = kv(ln)
            r["seq"][d.get("seq", "?")] = d
        elif ln.startswith("PROBE,solve,") and "case=timeline_back_to_back" in ln and not r["probe"]:
            r["probe"] = kv(ln)
        elif ln.startswith("RESULT,"):
            r["status"] = kv(ln).get("status", "")
            r["cycles_first"] = kv(ln).get("cycles_max", "")
        elif "WATCHDOG" in ln:
            r["watchdog"] = True
        elif "launch exit" in ln:
            m = re.search(r"launch exit (\S+)", ln)
            r["exit"] = m.group(1) if m else ""
    return r


def chip_of(npz):
    if not os.path.exists(npz):
        return None
    z = np.load(npz)
    if "solves" not in z.files or z["solves"].size == 0:
        return None
    m = z["solves"].astype(np.int64).max(axis=1)
    return float(np.median(m)), int(m.min()), int(m.max()), len(m)


PFX = "g1"          # build names <PFX>_chrN[f]_sq / _dn (--prefix kg: the 1000 Genomes builds)


def chrom(n):
    m = re.match(PFX + r"_chr(\d+)f?_", n)
    return int(m.group(1)) if m else 99


def e2e_row(n, r, chip, mhz):
    a, q, b, p = r["seq"].get("nbr1", {}), r["seq"].get("nbr8", {}), r["seq"].get("bar", {}), r["probe"]
    cyc = chip[0] if chip else fl(b, "rep_cycles_median")
    kern = cyc / (mhz * 1e3) if cyc == cyc else float("nan")
    tot, h2d = fl(p, "median_ms"), fl(p, "h2d_done_ms")
    chk = ",".join(f"{s}:{d.get('checked', '?')}" for s, d in sorted(r["seq"].items()))
    return (f"| chr{chrom(n)} | {fl(a, 'x_MB'):.2f} | {fl(a, 'y_MB'):.2f} | {fl(a, 'pack_ms'):.3f} | "
            f"{fl(a, 'io_median_ms'):.3f} | {fl(q, 'io_median_ms'):.3f} | {fl(a, 'unpack_ms'):.3f} | "
            f"{fl(a, 'complete_median_ms'):.3f} | {fl(q, 'complete_median_ms'):.3f} | {cyc:,.0f} | {kern:.3f} | "
            f"{tot:.3f} | {h2d:.3f} | {tot - h2d - kern:.3f} | {r['status'] or '?'} {chk} |")


E2E_HEAD = ("| genome | x MB | y MB | pack ms | link, one at a time ms | link, 8 queued ms / solve | unpack ms | "
            "complete, one ms | complete, queued ms | kernel cycles (median) | kernel ms | probe: one solve ms | "
            "H2D done ms | rest (input landing, launch, D2H) ms | status, checks |\n" + "|---" * 15 + "|")


def main():
    a = sys.argv[1:]
    mhz = 750.0
    if "--mhz" in a:
        i = a.index("--mhz"); mhz = float(a[i + 1]); del a[i:i + 2]
    out = None
    if "--out" in a:
        i = a.index("--out"); out = a[i + 1]; del a[i:i + 2]
    global PFX
    what, samp = "Sealed 1M test", "500k samples"
    if "--prefix" in a:
        i = a.index("--prefix"); PFX = a[i + 1]; del a[i:i + 2]
    if "--title" in a:      # --title "<test name>;<sample set>"
        i = a.index("--title"); what, samp = a[i + 1].split(";"); del a[i:i + 2]
    if a and a[0] == "--one":
        r = parse_run(a[1]); c = chip_of(a[2])
        print("seqs", sorted(r["seq"]), "probe", bool(r["probe"]), "status", r["status"], "chip", c)
        print(E2E_HEAD); print(e2e_row(PFX + "_chr0_sq", r, c, mhz))
        return
    pred, D = a[0], a[1]
    tw, ln_ = {}, {}
    for line in open(pred):
        if line.startswith("PRED,"):
            n = line.split(",")[1]; tw[n] = fl(kv(line), "twin_max")
        elif line.startswith("PRED_LANE,"):
            n = line.split(",")[1]; ln_[n] = fl({"lane": line.split("lane=")[1].split(",")[0]}, "lane")
    L = []
    P = L.append
    P(f"### {what}: model error (predictions {os.path.basename(pred)}; chip = median of the barrier'd solves' max over PEs)\n")
    P("| genome | chip median (min–max, n) | twin | twin err | lane | lane err | first-solve status |")
    P("|---|---|---|---|---|---|---|")
    et, el = [], []
    names = sorted((os.path.basename(b)[len("dld_S755_"):] for b in glob.glob(f"{D}/hw/dld_S755_{PFX}_chr*_sq")), key=chrom)
    runs = {}
    for n in names:
        r = parse_run(f"{D}/launch/run_{n}.out"); c = chip_of(f"{D}/hw/dld_S755_{n}/dld_times.npz"); runs[n] = (r, c)
        t, l = tw.get(n, float("nan")), ln_.get(n, float("nan"))
        if c is None:
            why = "watchdog" if r["watchdog"] else ("no run yet" if not r["seq"] and not r["exit"] else f"no times (exit {r['exit']})")
            P(f"| chr{chrom(n)} | {why} | {t:,.0f} | | {l:,.0f} | | {r['status']} |")
            continue
        d1, d2 = 100 * (t - c[0]) / c[0], 100 * (l - c[0]) / c[0]
        if d1 == d1: et.append(d1)
        if d2 == d2: el.append(d2)
        P(f"| chr{chrom(n)} | {c[0]:,.0f} ({c[1]:,}–{c[2]:,}, {c[3]}) | {t:,.0f} | {d1:+.2f} % | {l:,.0f} | {d2:+.2f} % | {r['status']} |")
    for lab, e in (("twin", et), ("lane", el)):
        if e:
            e = np.array(e)
            P(f"\n**{lab}:** {len(e)} genomes, mean |error| {np.abs(e).mean():.2f} %, max |error| {np.abs(e).max():.2f} %, "
              f"signed mean {e.mean():+.2f} %, within 1 %: {int((np.abs(e) <= 1).sum())}, within 3 %: {int((np.abs(e) <= 3).sum())}")
    for kind, title in (("sq", "UP solve (Gᵀ w) end to end"), ("dn", "DOWN solve (G v) end to end")):
        P(f"\n### {title}, {samp}, kernel at {mhz:.0f} MHz\n"); P(E2E_HEAD)
        for b in sorted(glob.glob(f"{D}/hw/dld_S755_{PFX}_chr*_{kind}"), key=lambda x: chrom(os.path.basename(x)[len('dld_S755_'):])):
            n = os.path.basename(b)[len("dld_S755_"):]
            r, c = runs.get(n) or (parse_run(f"{D}/launch/run_{n}.out"), chip_of(f"{b}/dld_times.npz"))
            if r["seq"]:
                P(e2e_row(n, r, c, mhz))
    s = "\n".join(L) + "\n"
    if out:
        open(out, "w").write(s)
    print(s)


if __name__ == "__main__":
    main()
