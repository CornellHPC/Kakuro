#!/usr/bin/env python3
"""pca_collect.py <results.txt> [job regex]: the paper's PCA tables from the PCA jobs (REPRODUCE.md §6).

Input: pca/results.txt ('== <job> (result) <time> <log>' headers, then run_pca.py's report lines as kept by
the job's launcher). A job that ran twice: the LAST block wins (a relaunch replaces a result). Output: markdown.
  1. end to end: power iteration and Lanczos, per job the mean (min .. max) over its runs of one setting
  2. breakdown of a run: launches, steps on the wafer (+ the history read), that read alone, projection start,
     store / vector read, host tridiagonal solves, Ritz vectors; cold costs (program load, tables, host setup)
  3. convergence: components at each tolerance, steps, basis slots and headroom
  4. loss of orthogonality (--orth: the wafer's basis read back, one projection with the Pythagoras norm / two)
  5. single steps (PROFSTEP): the cycles a power step and a Lanczos step add to the operator
Times are host wall clock on the worker; cycles are per-PE TSC (max over PEs)."""
import re
import sys
from collections import OrderedDict

import numpy as np


def parse(line):
    head = line.strip().split(" (", 1)[0]
    f = head.split(",")
    d = OrderedDict(_tag=f[0])
    for x in f[1:]:
        if "=" in x:
            k, v = x.split("=", 1)
            d[k] = v
        elif x in ("PASS", "FAIL"):
            d["_verdict"] = x
    return d


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def stat(vals, fmt="{:.3f}"):
    v = np.array([x for x in vals if np.isfinite(x)], dtype=float)
    if not len(v):
        return ""
    if len(v) == 1 or v.min() == v.max():
        return fmt.format(v.mean())
    return f"{fmt.format(v.mean())} ({fmt.format(v.min())} .. {fmt.format(v.max())})"


jobs, cur = OrderedDict(), None
for ln in open(sys.argv[1], errors="replace"):
    m = re.match(r"== (\S+) \(result\) (\S+)", ln)
    if m:
        cur = jobs[m.group(1)] = dict(when=m.group(2), lines=[])       # a later block of the same job replaces it
        continue
    if cur is not None and re.match(r"[A-Z_]+[,A-Z]", ln):
        cur["lines"].append(parse(ln))
    elif cur is not None and ("WATCHDOG" in ln or "Traceback" in ln):
        cur.setdefault("trouble", []).append(ln.strip()[:120])
pat = re.compile(sys.argv[2]) if len(sys.argv) > 2 else None
jobs = OrderedDict((k, v) for k, v in jobs.items() if not pat or pat.search(k))
if not jobs:
    sys.exit("no job in the file")


def rows(job, tag):
    return [d for d in job["lines"] if d["_tag"] == tag]


def setting(run):          # "0:3000:1e-6" -> "3000:1e-6"; "lz1:135:1e-06:32" -> "135:1e-06:32"
    return run.split(":", 1)[1] if ":" in run else run


def groups(ds):            # runs of one setting together, in the order they ran
    g = OrderedDict()
    for d in ds:
        g.setdefault(setting(d.get("run", "")), []).append(d)
    return g


print("### End to end, 30 PCs (host wall clock; mean (min .. max) over the runs of a job)\n")
print("| job | samples | power: runs | steps | s | ms / step | max λ err | max resid | Lanczos: runs | steps | launches | "
      "steps s | Ritz s | total s | max λ err | max resid | power / Lanczos | verdict |")
print("|" + "---|" * 18)
for name, job in jobs.items():
    P, L = rows(job, "RESULT_PCA"), rows(job, "RESULT_LANCZOS")
    allv = rows(job, "RESULT_PCA_ALL")
    gp, gl = groups(P), groups(L)
    for i in range(max(len(gp), len(gl), 1)):
        p = list(gp.values())[i] if i < len(gp) else []
        l_ = list(gl.values())[i] if i < len(gl) else []
        ps = [num(d.get("pca_s")) for d in p]
        ls = [num(d.get("pca_s")) for d in l_]
        ratio = f"{np.nanmean(ps) / np.nanmean(ls):.1f}×" if p and l_ else ""
        smp = (p or l_ or [{}])[0].get("samples", "")
        verdict = (allv[-1].get("_verdict", "") if allv else "no result") + ("; " + job["trouble"][0] if job.get("trouble") else "")
        print(f"| {name} | {int(num(smp)):,} | " if smp else f"| {name} | | ", end="")
        print(f"{len(p)} | {stat([num(d.get('steps')) for d in p], '{:.0f}')} | {stat(ps)} | "
              f"{stat([num(d.get('ms_per_step')) for d in p])} | {stat([num(d.get('max_lam_rel')) for d in p], '{:.1e}')} | "
              f"{stat([num(d.get('max_resid')) for d in p], '{:.1e}')} | "
              f"{len(l_)} | {stat([num(d.get('steps')) for d in l_], '{:.0f}')} | {stat([num(d.get('launches')) for d in l_], '{:.0f}')} | "
              f"{stat([num(d.get('lanczos_s')) for d in l_], '{:.4f}')} | {stat([num(d.get('ritz_s')) for d in l_], '{:.4f}')} | "
              f"{stat(ls, '{:.4f}')} | {stat([num(d.get('max_lam_rel')) for d in l_], '{:.1e}')} | "
              f"{stat([num(d.get('max_resid')) for d in l_], '{:.1e}')} | {ratio} | {verdict} |")

print("\n### Breakdown of a run (seconds unless marked; mean over the runs of a job) and cold costs\n")
print("| job | kind | start | launch calls | steps on the wafer + history read | history read alone (ms × launches) | "
      "store / tridiagonal | vector read / Ritz | total | program load | tables (s, MB) | host setup |")
print("|" + "---|" * 12)
for name, job in jobs.items():
    ld, tb = rows(job, "PCA_LOAD"), rows(job, "PCA_TABLES")
    cold = (f"{num(ld[-1].get('program_s')):.3f}" if ld else "") + " | " + \
           (f"{num(tb[-1].get('seconds')):.3f}, {num(tb[-1].get('wire_bytes')) / 1e6:,.1f}" if tb else "") + " | " + \
           (f"{num(tb[-1].get('setup_s')):.1f}" if tb else "")
    for kind, tag in (("power", "PCA_PARTS"), ("Lanczos", "LANCZOS_PARTS")):
        for d in groups(rows(job, tag)).values():
            def mean(k):
                v = [num(x.get(k)) for x in d]
                v = [x for x in v if np.isfinite(x)]
                return float(np.mean(v)) if v else float("nan")
            nl = mean("step_launches") if kind == "power" else mean("launches")
            a = f"{mean('store_s'):.4f}" if kind == "power" else f"{mean('tridiag_s'):.4f} ({mean('tridiag_calls'):.0f} calls)"
            b = f"{mean('vector_read_s'):.4f}" if kind == "power" else f"{mean('ritz_s'):.4f}"
            idle = f"{mean('hist_read_idle_ms'):.3f} × {nl:.0f}" if np.isfinite(mean("hist_read_idle_ms")) else "not measured"
            print(f"| {name} | {kind} {setting(d[0].get('run', ''))} | {mean('start_s'):.4f} | {mean('step_launch_s'):.4f} | "
                  f"{mean('hist_read_s'):.4f} | {idle} | {a} | {b} | {mean('total_s'):.4f} | {cold} |")
            cold = " | | "

print("\n### Convergence, basis length and headroom\n")
print("| job | kind | tolerance | components converged | steps (min .. max) | step cap | basis slots | headroom (steps) | "
      "est ≤ 1e-4 / 1e-5 / 1e-6 / 1e-8 |")
print("|" + "---|" * 9)
for name, job in jobs.items():
    for d in groups(rows(job, "PCA_CONV")).values():
        print(f"| {name} | power {setting(d[0].get('run', ''))} | {d[0].get('tol')} | "
              f"{stat([num(x.get('converged')) for x in d], '{:.0f}')} of {d[0].get('of')} | "
              f"{min(num(x.get('steps_min')) for x in d):.0f} .. {max(num(x.get('steps_max')) for x in d):.0f} | "
              f"{d[0].get('iters_max')} | | | |")
    for d in groups(rows(job, "LANCZOS_CONV")).values():
        e = " / ".join(stat([num(x.get(k)) for x in d], "{:.0f}") for k in ("est_le_1e-4", "est_le_1e-5", "est_le_1e-6", "est_le_1e-8"))
        print(f"| {name} | Lanczos {setting(d[0].get('run', ''))} | {d[0].get('tol')} | "
              f"{stat([num(x.get('converged')) for x in d], '{:.0f}')} (1 = all {d[0].get('components')}) | "
              f"{stat([num(x.get('steps')) for x in d], '{:.0f}')} | {d[0].get('steps_cap')} | {d[0].get('basis_slots')} | "
              f"{stat([num(x.get('headroom_steps')) for x in d], '{:.0f}')} | {e} |")

O = [(n, j) for n, j in jobs.items() if rows(j, "ORTH_RUN")]
if O:
    print("\n### Loss of orthogonality of the wafer's basis (read back; 1p = one projection with the Pythagoras norm, "
          "2p = the kernel's two)\n")
    print("| job | mode | steps | max abs QᵀQ − I | spectral norm | first step without a norm | max λ err | max resid |")
    print("|" + "---|" * 8)
    for name, job in O:
        res = {d.get("mode"): d for d in rows(job, "ORTH_RESULT")}
        for d in rows(job, "ORTH_RUN"):
            r = res.get(d.get("mode"), {})
            print(f"| {name} | {d.get('mode')} | {d.get('steps')} | {d.get('max_abs_final')} | {d.get('spectral_final')} | "
                  f"{d.get('first_step_without_norm')} | {r.get('max_lam_rel', '')} | {r.get('max_resid', '')} |")

S = [(n, j) for n, j in jobs.items() if rows(j, "PROFSTEP")]
if S:
    print("\n### Single steps (cycles, median of the repetitions)\n")
    print("| job | operator | step | launch total | step − operator | pass 1 | pass 2 | projection |")
    print("|" + "---|" * 8)
    for name, job in S:
        op = None
        for d in rows(job, "PROFSTEP"):
            reps = next((v for k, v in d.items() if k.startswith("totals_of_")), "")
            t = float(np.median([int(x) for x in reps.split(";")])) if reps else num(d.get("launch_total"))
            if d.get("kind") == "op":
                op = t
                continue
            print(f"| {name} | {op:,.0f} | {d.get('kind')}:{d.get('nf')} | {t:,.0f} | {t - op:,.0f} | "
                  f"{num(d.get('pass1')):,.0f} | {num(d.get('pass2')):,.0f} | {num(d.get('projection')):,.0f} |"
                  if op is not None else f"| {name} | | {d.get('kind')}:{d.get('nf')} | {t:,.0f} | | | | |")
