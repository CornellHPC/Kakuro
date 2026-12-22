#!/usr/bin/env python3
"""collect_un.py [chr...]: one table of the 500k-GRG campaign from the newest launch logs in $LOGS.

Per genome: the single-solve build (offq_dld_S755_g5_chrN_sq_*.log) and the stored-once PCA build
(pca_dld_S755_g5_chrN_mir_*.log). Cycles convert to time at 750 MHz (the paper's clock; repo tsc_ms values are at
850 MHz and are not used). Host wall-clock seconds (power iteration, Lanczos) are copied as measured.
Prints a markdown table and, with --raw, every RESULT-like line verbatim."""
import glob
import os
import re
import sys

LOGS = os.environ.get("LOGS", os.path.expanduser("~/kakuro/logs"))
MHZ = 750.0
KEYS = ("RESULT", "LANCZOS_WAFER", "PCARES_STEPS", "LANCZOS_TIME", "PCARES_TIME", "WATCHDOG", "Traceback",
        "MISMATCH", "  solve (K x", "  launch total", "  sum of the parts", "TSC cycles total")


def newest(pat):
    f = sorted(glob.glob(os.path.join(LOGS, pat)), key=os.path.getmtime)
    return f[-1] if f else None


def kv(line):
    return dict(p.split("=", 1) for p in line.strip().split(",") if "=" in p)


def grab(path):
    if not path:
        return []
    out = []
    with open(path, errors="replace") as fh:
        for ln in fh:
            if any(ln.startswith(k) or k in ln[:40] for k in KEYS):
                out.append(ln.rstrip("\n"))
    return out


def row(c):
    sq, mir = newest(f"offq_dld_S755_g5_chr{c}_sq_*.log"), newest(f"pca_dld_S755_g5_chr{c}_mir_*.log")
    r = dict(chr=c, sq_log=sq, mir_log=mir)
    for ln in grab(sq):
        if ln.startswith("RESULT,"):
            d = kv(ln); r.update(K=d.get("K"), nnz=d.get("nnz"), rounds=d.get("rounds"), chunk=d.get("chunk"),
                                 sq_status=d.get("status"), first_cycles=d.get("cycles_max"))
        elif ln.startswith("RESULT_SOLVE,") and "seq=bar" in ln:
            d = kv(ln); r.update(solve_med=d.get("rep_cycles_median"), solve_min=d.get("rep_cycles_min"),
                                 solve_chk=d.get("checked"))
        elif ln.startswith("RESULT_SOLVE,") and "seq=nb" in ln and "batch=1" in ln and "complete_median_ms" in ln:
            d = kv(ln); r.setdefault("complete_ms", d.get("complete_median_ms"))
        elif ln.startswith("WATCHDOG") or ln.startswith("Traceback"):
            r["sq_err"] = ln[:80]
    lz = []
    for ln in grab(mir):
        if ln.startswith("RESULT_PCA,"):
            d = kv(ln); r.update(pi_steps=d.get("steps"), pi_s=d.get("pca_s"), pi_ms_step=d.get("ms_per_step"),
                                 pi_status=ln.rsplit(",", 1)[-1], samples=d.get("samples"))
        elif ln.startswith("RESULT_LANCZOS,"):
            d = kv(ln); lz.append((float(d.get("pca_s", "nan")), d.get("steps"), ln.rsplit(",", 1)[-1],
                                   d.get("max_resid")))
        elif ln.startswith("LANCZOS_WAFER,"):
            d = kv(ln); r.setdefault("lz_cycles", d.get("total"))
        elif ln.startswith("  launch total"):
            r.setdefault("pi_step_cycles", ln.split()[2])
        elif ln.startswith("RESULT_PCA_ALL,"):
            r["pca_all"] = ln.rsplit(",", 1)[-1]
        elif ln.startswith("WATCHDOG") or ln.startswith("Traceback"):
            r["mir_err"] = ln[:80]
    if lz:
        r.update(lz_s_first=lz[0][0], lz_s_best=min(x[0] for x in lz), lz_steps=lz[0][1],
                 lz_status="/".join(x[2] for x in lz))
    return r


def us(cyc):
    return f"{int(cyc) / MHZ:,.1f}" if cyc not in (None, "") else "–"


def main():
    raw = "--raw" in sys.argv
    chrs = [a for a in sys.argv[1:] if not a.startswith("--")] or [str(i) for i in range(1, 23)]
    rows = [row(c) for c in chrs]
    print("| chr | rows K | nnz | SpTRSV cycles (median of 12) | µs @750 MHz | check | power iter steps / s | "
          "power step cycles | Lanczos steps / s (first, best) | Lanczos wafer cycles | PCA check |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        f = lambda k: r.get(k) or "–"
        print(f"| {r['chr']} | {f('K')} | {f('nnz')} | {f('solve_med')} | {us(r.get('solve_med'))} | {f('solve_chk')} | "
              f"{f('pi_steps')} / {f('pi_s')} | {f('pi_step_cycles')} | {f('lz_steps')} / "
              f"{r.get('lz_s_first', '–')}, {r.get('lz_s_best', '–')} | {f('lz_cycles')} | "
              f"{f('pi_status')} {f('lz_status')} {f('pca_all')} {r.get('sq_err', '')} {r.get('mir_err', '')} |")
    if raw:
        for r in rows:
            for k in ("sq_log", "mir_log"):
                if r.get(k):
                    print(f"\n### chr{r['chr']} {os.path.basename(r[k])}\n```")
                    print("\n".join(grab(r[k])))
                    print("```")


if __name__ == "__main__":
    main()
