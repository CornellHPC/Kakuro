#!/usr/bin/env python3
"""
extract_logs.py — every wafer-cycle measurement of the PCA / Lanczos kernels out of the run logs
($LOGS/pca_dld_S755_*.log), as two small tables next to this file:

  pca_builds.csv   one row per build (artifact sha): genome, K, nnz, compile parameters, layout
  pca_meas.csv     one row per measured number (kernel TSC cycles), with its launch context

    python3 extract_logs.py --logs $LOGS --out .

Measurement kinds (column `kind`; `ctx` = how the launch was issued, which decides what its total holds):
  op1      PROFSTEP kind=op : one dld_solve launch (UP + DOWN of the stored-once operator), blocking
  pca1     PROFSTEP kind=pca: one dld_pca(1, nf) launch, blocking
  lz1      PROFSTEP kind=lz : one dld_lanczos(1, j0) launch (ONE step on a basis of nf = j0 vectors), blocking
           rep 0..2 = totals_of_3; rep >= 3 = the further launches of PROFSTEP_WINDOWS; the four pca_cyc slot
           maxima (each a max over PEs: they come from different PEs and do not add up) are those of rep 2
  lzrun    LANCZOS_WAFER steps=: SUM of the launch totals of a run's dld_lanczos launches (blocking, each followed
           by a read): `steps` steps from basis 1 in `launches` launches of `m` steps (the last one shorter)
  project  LANCZOS_WAFER project=: pca_project(0) right after an H2D of x without a barrier
  ritz     LANCZOS_WAFER ritz=: SUM over the run's lz_ritz(steps, kk) launches (kk = kb, the last one shorter)
  pcaq     PCARES_STEPS: the LAST of a train of queued (nonblocking) dld_pca(m, nf) launches; cycles = printed
           per-step value * m (the print rounds to 1 cycle per step)
  lzparts  LANCZOS_STEPS: slot maxima of one blocking dld_lanczos(8, j0); no launch total is printed
  mop      run_mirror.py MIRROR_SOLVE: one dld_solve launch (blocking); mop_up / mop_dn its halves' stamps;
           mop_bar_min / mop_bar_med: RESULT_MIRROR_IO seq=bar rep_cycles (launches behind a barrier read)
Every total is the driver's get_total(): max over PEs of (stamp 1 - stamp 0) on each PE's own clock.
"""
import argparse
import csv
import glob
import os
import re

ap = argparse.ArgumentParser()
ap.add_argument("--logs", default=os.environ.get("LOGS", os.path.expanduser("~/kakuro/logs")))
ap.add_argument("--glob", default="pca_dld_S755_*.log")
ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
args = ap.parse_args()

NOISE = ("COUT", "HWKA", "HAAP", "Opened ", "PCARES_PC", "downloaded")
BCOLS = ["sha", "genome", "driver_logs", "first_log", "samples", "K", "nnz", "rounds", "S", "G", "CHUNK", "R", "NPC",
         "MAX_X", "MAX_Y", "MAX_NNZ", "MAX_SLOTS", "MAX_CH", "MIRROR", "MVAL", "RP16", "PT16", "ALIGN", "ALIGNX",
         "PROF", "NB", "xcols", "smp_note", "weights", "classes"]
MCOLS = ["sha", "log", "kind", "ctx", "m", "nf", "steps", "launches", "kb", "rep", "cycles", "solve", "pass1",
         "pass2", "proj", "tag"]
builds, meas = {}, []


def num(s):
    return int(s.replace(",", ""))


def genome(logname, K):
    # 5867950 = 2 x 2933975: chr21 as the fused 2K system (two table sets, MIRROR = 0), the builds before the mirror
    return {2933975: "chr21", 15926618: "chr1", 22266374: "chr1_500k",
            5867950: "chr21_fused2K"}.get(K, "kgp1" if "kgp1" in logname else "?")


for path in sorted(glob.glob(os.path.join(args.logs, args.glob))):
    log = os.path.basename(path)
    with open(path, errors="replace") as f:
        lines = [ln.rstrip("\n") for ln in f if not ln.startswith(NOISE)]
    txt = "\n".join(lines)
    m_ = re.search(r"artifact_path: \./cs_([0-9a-f]+)\.tar\.gz", txt)
    if not m_:
        continue
    sha = m_.group(1)[:12]
    drv = re.search(r"run command:\s+cs_python (\S+)", txt)
    drv = drv.group(1) if drv else "?"
    b = builds.setdefault(sha, dict(sha=sha, driver_logs="", first_log=log))
    b["driver_logs"] = (b["driver_logs"] + " " + log.replace("pca_dld_S755_", "").replace(".log", "")
                        + ":" + drv.replace("run_", "").replace(".py", "")).strip()
    p_ = re.search(r"--params=(\S+)", txt)
    if p_:
        pr = dict(kv.split(":") for kv in p_.group(1).split(","))
        for k in ("S", "G", "CHUNK", "R", "NPC", "MAX_X", "MAX_Y", "MAX_NNZ", "MAX_SLOTS", "MAX_CH", "MIRROR", "MVAL",
                  "RP16", "PT16", "ALIGN", "ALIGNX", "PROF", "NB"):
            b[k] = int(pr.get(k, 0))
    s_ = re.search(r"system: .*K=([\d,]+) nnz=([\d,]+)", txt)
    if s_:
        b["K"], b["nnz"] = num(s_.group(1)), num(s_.group(2))
        b["genome"] = genome(log, b["K"])
    r_ = re.search(r"plan \(DLD\): K=[\d,]+ rounds=(\d+)", txt)
    if r_:
        b["rounds"] = int(r_.group(1))
    x_ = re.search(r"(mirror \(graph stored once\)|same homes): ([\d,]+) samples, ([^;\n]*?); [^\n]*?region[^\n]*?"
                   r"\((\d+), (\d+), (\d+), (\d+)\)[^\n]*?weights: (\S+)", txt)
    if x_:
        b["samples"], b["smp_note"], b["xcols"], b["weights"] = num(x_.group(2)), x_.group(3), int(x_.group(6)), \
            x_.group(8)
    c_ = re.search(r"classes=(.*)$", txt, re.M)
    if c_:
        b["classes"] = c_.group(1)[:60].replace(",", ";")

    def add(kind, ctx, cycles="", m="", nf="", steps="", launches="", kb="", rep="", parts=("", "", "", ""), tag=""):
        meas.append(dict(sha=sha, log=log, kind=kind, ctx=ctx, m=m, nf=nf, steps=steps, launches=launches, kb=kb,
                         rep=rep, cycles=cycles, solve=parts[0], pass1=parts[1], pass2=parts[2], proj=parts[3],
                         tag=tag))

    lz_plan = {}
    nf_time = ""
    for i, ln in enumerate(lines):
        g = re.match(r"\s+\[(lz\S+)\] Lanczos: (\d+) steps in (\d+) launches.*\((\d+) launches of (\d+)\)", ln)
        if g:
            lz_plan[g.group(1)] = tuple(int(v) for v in g.groups()[1:])
        g = re.match(r"LANCZOS_WAFER,run=(\S+?),project=(\d+),steps=(\d+),per_step=\d+,ritz=(\d+),", ln)
        if g:
            tag = g.group(1)
            N, L, Lr, kb = lz_plan[tag]
            mstep = int(tag.split(":")[3])
            add("project", "block_after_h2d", int(g.group(2)), nf=0, tag=tag)
            add("lzrun", "block", int(g.group(3)), m=mstep, nf=1, steps=N, launches=L, tag=tag)
            add("ritz", "block", int(g.group(4)), m=N, steps=N, launches=Lr, kb=kb, tag=tag)
        g = re.match(r"PCARES_TIME,.*nf=(\d+),", ln)
        if g:
            nf_time = int(g.group(1))
        g = re.match(r"PCARES_STEPS,m=(\d+),", ln)
        if g:
            mm = int(g.group(1))
            v = [int(lines[i + 1 + k].split()[-6]) for k in range(5)]
            add("pcaq", "queued", v[4] * mm, m=mm, nf=nf_time, steps=mm, launches=1, parts=[x * mm for x in v[:4]])
        g = re.match(r"LANCZOS_STEPS,basis=(\d+)\.\.(\d+)", ln)
        if g:
            v = [int(lines[i + 1 + k].split()[-6]) for k in range(4)]
            add("lzparts", "block", m=8, nf=int(g.group(1)), steps=8, launches=1, parts=[x * 8 for x in v],
                tag="two_full_allreduces" if "each part summed" not in ln else "")
        g = re.match(r"PROFSTEP,kind=(\w+),nf=(\d+),PROF=\d+,launch_total=(\d+),solve=(\d+),pass1=(\d+),pass2=(\d+),"
                     r"projection=(\d+),sum_of_parts=\d+,totals_of_3=(\S+)", ln)
        if g:
            kind = {"op": "op1", "pca": "pca1", "lz": "lz1"}[g.group(1)]
            tots = [int(t) for t in g.group(8).split(";")]
            for r, t in enumerate(tots):
                add(kind, "block", t, m=1, nf=int(g.group(2)), steps=1, launches=1, rep=r,
                    parts=[int(g.group(k)) for k in (4, 5, 6, 7)] if r == len(tots) - 1 and kind != "op1"
                    else ("", "", "", ""))
        g = re.match(r"PROFSTEP_WINDOWS,kind=(\w+),nf=(\d+),windows=\d+,PROF=\d+,launch_totals=([\d;]+)", ln)
        if g:
            kind = {"op": "op1", "pca": "pca1", "lz": "lz1"}[g.group(1)]
            for r, t in enumerate(g.group(3).split(";")[1:]):          # window 0 is rep 2 above
                add(kind, "block", int(t), m=1, nf=int(g.group(2)), steps=1, launches=1, rep=3 + r, tag="window")
        g = re.match(r"MIRROR_SOLVE,solve=(\d+),cycles=(\d+),up_cycles=(\d+),down_cycles=(\d+)", ln)
        if g:
            add("mop", "block", int(g.group(2)), m=1, rep=int(g.group(1)))
            add("mop_up", "block", int(g.group(3)), m=1, rep=int(g.group(1)))
            add("mop_dn", "block", int(g.group(4)), m=1, rep=int(g.group(1)))
        g = re.match(r"RESULT_MIRROR_IO,.*seq=(\w+),.*rep_cycles_min=(\d+),rep_cycles_median=(\d+)", ln)
        if g:
            add("mop_bar_min", "block_barrier", int(g.group(2)), m=1, tag=g.group(1))
            add("mop_bar_med", "block_barrier", int(g.group(3)), m=1, tag=g.group(1))

os.makedirs(args.out, exist_ok=True)
with open(os.path.join(args.out, "pca_builds.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, BCOLS, restval="")
    w.writeheader()
    for b in sorted(builds.values(), key=lambda d: d["first_log"]):
        w.writerow({k: b.get(k, "") for k in BCOLS})
with open(os.path.join(args.out, "pca_meas.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, MCOLS, restval="")
    w.writeheader()
    w.writerows(meas)
print(f"{len(builds)} builds, {len(meas)} measurements -> {args.out}/pca_builds.csv, pca_meas.csv")
