#!/usr/bin/env python3
"""
pca_model.py — wafer cycles per launch of the power-iteration (dld_pca) and Lanczos (dld_lanczos, lz_ritz) kernels on
the stored-once (MIRROR) DLD operator, as a decomposition fitted to the CS-3 run logs and checked on launches that
the fit did not see. numpy only; reads pca_builds.csv / pca_meas.csv next to it (extract_logs.py made them from
$LOGS/pca_dld_S755_*.log; npz_split.py made npz_split.txt from the profiled builds' per-PE counters).

    python3 pca_model.py                         # every table
    python3 pca_model.py --predict lz --t-op 95671 --steps 96 --per-launch 32     # one prediction

Unit: cycles of the kernel's TSC. A launch total is the driver's get_total(): max over PEs of (end - start stamp).

What a launch does (pe_program.csl: pca_next):
  dld_pca(m, nf)       m x [ solve (UP then DOWN) ; all-reduce(nf) ]
  dld_lanczos(m, j0)   m x [ solve ; all-reduce A (min(j, 2) vectors, no normalize) ; all-reduce B (j vectors) + store ]
                       with j = j0 + k at step k (the basis grows by one per step)
  all-reduce(n)        pass 1 (pack n + 4 words, row reduce, column multicast), pass 2 (the same on the row sums),
                       projection (demean, deflate against n stored vectors, normalize) on every PE
  pca_project(nf)      one all-reduce(nf) without a solve;  lz_ritz(m, kk): the two passes with m * kk words + combine

Model (S = 755; constants per kernel class, T_op per matrix and build):
  R(n)                      = a + b n                                   one all-reduce on n stored vectors
  T[dld_solve]              = T_op                                      aligned start, UP + DOWN
  T[dld_pca(m, nf)]         = m (T_op + R(nf))                + (m - 1) d
  T[dld_lanczos(m, j0)]     = sum_k (T_op + R(min(j, 2)) + R(j)) + (m - 1) d,   j = j0 + k
  a blocking launch of an ALIGN = 0 build adds F_u (the launch's own travel over the wafer)
  T[lz_ritz run]            = L_r r0 + r1 m npc                         L_r launches, npc vectors from an m-step basis
d = (the operator inside a multi-step launch, started by the all-reduce before it) - T_op: per matrix; measured
-0.4 % (chr21) and +0.6 % (chr1) of T_op (-0.9 / +0.3 % on the builds with the event log), so T_op alone gives the sum
of a run's launches to -0.5 .. +0.7 % (table 4).
The slope b of dld_pca is measured at nf = 30 only on the mirror builds: other nf are an extrapolation (table 9).
Errors are printed against the mean of the repeats and against the worst single repeat.
"""
import argparse
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INT = ("m", "nf", "steps", "launches", "kb", "rep", "cycles", "solve", "pass1", "pass2", "proj")


def read(name):
    with open(os.path.join(HERE, name), newline="") as f:
        return list(csv.DictReader(f))


BUILDS = {r["sha"]: r for r in read("pca_builds.csv")}
MEAS = read("pca_meas.csv")
for r_ in MEAS:
    for k_ in INT:
        r_[k_] = int(r_[k_]) if r_[k_] != "" else None


def bi(sha, k):
    v = BUILDS[sha].get(k, "")
    return int(v) if v not in ("", None) else 0


def sel(sha, kind, **kw):
    return [r for r in MEAS if r["sha"] == sha and r["kind"] == kind and all(r[k] == v for k, v in kw.items())]


def cyc(sha, kind, **kw):
    return np.array([r["cycles"] for r in sel(sha, kind, **kw)], dtype=float)


def label(sha):
    b = BUILDS[sha]
    w = "unit" if b["weights"] in ("None", "") else "std"
    return f"{b['genome']}/{sha[:4]} c{b['CHUNK']} {w}"


# ---------------- the model ----------------
def nfsum(n_steps, j0=1):
    """sum over the steps of a Lanczos launch of (j + min(j, 2)): the vectors of all-reduce B and of all-reduce A"""
    j = np.arange(j0, j0 + n_steps)
    return int((j + np.minimum(j, 2)).sum())


def t_pca(m, nf, t_op, a, b, d=0.0, f=0.0):
    return m * (t_op + a + b * nf) + (m - 1) * d + f


def t_lz(m, j0, t_op, a, b, d=0.0, f=0.0):
    return m * (t_op + 2 * a) + b * nfsum(m, j0) + (m - 1) * d + f


def t_lz_run(n, per_launch, t_op, a, b, d=0.0, f=0.0):
    """sum of the launch totals of a run: n steps from basis 1 in launches of per_launch steps"""
    tot, j = 0.0, 1
    while j <= n:
        mm = min(per_launch, n - j + 1)
        tot += t_lz(mm, j, t_op, a, b, d, f)
        j += mm
    return tot


def pct(pred, meas):
    return 100.0 * (pred - meas) / meas


def spread(v):
    return 100.0 * (v.max() - v.min()) / v.mean() if len(v) > 1 else float("nan")


ERR = []      # (table, held-out?, error % against the mean of the repeats, worst error % against one repeat)


def row(tab, held, name, v, pred, extra=""):
    e = pct(pred, v.mean())
    w = max(pct(pred, v.min()), pct(pred, v.max()), key=abs)
    ERR.append((tab, held, e, w))
    print(f"  {name:34s} {len(v):2d} {v.mean():12.0f} {spread(v):6.2f} {pred:12.0f} {e:+7.2f} {w:+7.2f}  "
          f"{'held out' if held else 'in fit':8s} {extra}")


HDR = f"  {'launch':34s} {'n':>2s} {'measured':>12s} {'rep %':>6s} {'predicted':>12s} {'err %':>7s} {'worst':>7s}"
LEGEND = ("Columns of the tables below: measured = mean of the n repeats (cycles); rep % = their max - min; err % = "
          "(predicted - measured) / measured;\nworst = the same against the single repeat farthest from the prediction.")
ALIGNED = [s for s in BUILDS if bi(s, "ALIGN") > 0]
MIRT = {BUILDS[s]["genome"]: s for s in ALIGNED if bi(s, "PROF") == 0}
MIRP = {BUILDS[s]["genome"]: s for s in ALIGNED if bi(s, "PROF") > 0}


def fit_two(sha):
    """T_op and (a, b) of one aligned build from its operator launches and its Lanczos steps on bases 8 and 64"""
    t_op = cyc(sha, "op1").mean()
    l8, l64 = cyc(sha, "lz1", nf=8).mean(), cyc(sha, "lz1", nf=64).mean()
    b = (l64 - l8) / 56.0
    a = (l8 - t_op - b * 10.0) / 2.0
    return t_op, a, b


def fit_all(shas):
    """(a, b) by least squares on every single-step launch of the builds (each with its own measured T_op)"""
    A, y = [], []
    for sha in shas:
        t_op = cyc(sha, "op1").mean()
        for r in sel(sha, "lz1"):
            A.append([2.0, r["nf"] + min(r["nf"], 2)])
            y.append(r["cycles"] - t_op)
        for r in sel(sha, "pca1"):
            A.append([1.0, r["nf"]])
            y.append(r["cycles"] - t_op)
    A, y = np.array(A), np.array(y)
    co, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    rms = float(np.sqrt(np.mean((A @ co - y) ** 2)))
    return float(co[0]), float(co[1]), rms


def main():
    print(LEGEND)
    print("=" * 110)
    print("1. Repeats of the same launch (the floor of any model)")
    print("=" * 110)
    print(f"  {'build':28s} {'launch':12s} {'n':>2s} {'mean':>10s} {'max-min %':>9s} {'sd %':>6s}")
    for sha in ALIGNED:
        for kind, nfs in (("op1", (0,)), ("pca1", (30,)), ("lz1", (8, 64, 120))):
            for nf in nfs:
                v = cyc(sha, kind, nf=nf)
                print(f"  {label(sha) + (' PROF' if bi(sha, 'PROF') else ''):28s} {kind + ' ' + str(nf):12s} "
                      f"{len(v):2d} {v.mean():10.0f} {spread(v):9.2f} {100 * v.std(ddof=1) / v.mean():6.2f}")
    sp_run, sp_ritz, proj = [], [], []
    for sha in BUILDS:
        for key in {(r["steps"], r["launches"]) for r in sel(sha, "lzrun")}:
            v = cyc(sha, "lzrun", steps=key[0], launches=key[1])
            if len(v) > 1:
                sp_run.append(spread(v))
            v = cyc(sha, "ritz", steps=key[0])
            if len(v) > 1:
                sp_ritz.append(spread(v))
        v = cyc(sha, "project")
        if len(v):
            proj.append((label(sha), v))
    print(f"  sums over a run's Lanczos launches, repeated in one job: {len(sp_run)} groups, max-min "
          f"{np.median(sp_run):.3f} % median, {max(sp_run):.3f} % worst")
    print(f"  sums over a run's lz_ritz launches, repeated in one job: {len(sp_ritz)} groups, max-min "
          f"{np.median(sp_ritz):.3f} % median, {max(sp_ritz):.3f} % worst")
    allp = np.concatenate([v for lb, v in proj if "kgp1" not in lb])
    print(f"  pca_project(0), the launch after the H2D of x: {len(allp)} launches on the 400k / 1M-sample builds, "
          f"{allp.min():.0f} .. {allp.max():.0f} (x{allp.max() / allp.min():.1f}); the two kgp1 builds (same 9 PE "
          "columns of x): " + " and ".join(f"{v.min():.0f}..{v.max():.0f}" for lb, v in proj if "kgp1" in lb)
          + ". Not modelled: cause of the spread not located")

    print()
    print("=" * 110)
    print("2. Single-step launches, within a build (ALIGN builds; blocking). Fit: T_op = operator launches; (a, b)")
    print("   from the Lanczos steps on bases 8 and 64. Held out: the Lanczos step on basis 120, the power step nf = 30")
    print("=" * 110)
    con = {}
    for sha in ALIGNED:
        t_op, a, b = fit_two(sha)
        con[sha] = (t_op, a, b)
        print(f" {label(sha)}{' PROF' if bi(sha, 'PROF') else ''}: T_op {t_op:.0f}, a {a:.0f}, b {b:.1f}")
        print(HDR)
        row("2", False, "dld_lanczos(1, 8)", cyc(sha, "lz1", nf=8), t_lz(1, 8, t_op, a, b))
        row("2", False, "dld_lanczos(1, 64)", cyc(sha, "lz1", nf=64), t_lz(1, 64, t_op, a, b))
        row("2", True, "dld_lanczos(1, 120)", cyc(sha, "lz1", nf=120), t_lz(1, 120, t_op, a, b))
        row("2", True, "dld_pca(1, 30)", cyc(sha, "pca1", nf=30), t_pca(1, 30, t_op, a, b))

    print()
    print("=" * 110)
    print("3. Across genomes: (a, b) from every single step of ONE genome's build, the other genome's steps from its")
    print("   own T_op alone (the per-matrix input)")
    print("=" * 110)
    cls = {}
    for name, grp in (("PROF = 0 (mirt)", MIRT), ("PROF > 0 (mirp)", MIRP)):
        for src, dst in (("chr21", "chr1"), ("chr1", "chr21")):
            a, b, rms = fit_all([grp[src]])
            t_op = cyc(grp[dst], "op1").mean()
            print(f" {name}: constants of {src} (a {a:.0f}, b {b:.1f}, rms {rms:.0f}) -> {dst}, T_op {t_op:.0f}")
            print(HDR)
            for nf in (8, 64, 120):
                row("3", True, f"dld_lanczos(1, {nf})", cyc(grp[dst], "lz1", nf=nf), t_lz(1, nf, t_op, a, b))
            row("3", True, "dld_pca(1, 30)", cyc(grp[dst], "pca1", nf=30), t_pca(1, 30, t_op, a, b))
        a, b, rms = fit_all(list(grp.values()))
        cls[name] = (a, b)
        print(f" {name}: both genomes pooled: a = {a:.0f}, b = {b:.1f} cycles per stored vector (rms {rms:.0f})")
    A0, B0 = cls["PROF = 0 (mirt)"]

    print()
    print("=" * 110)
    print("4. Multi-step blocking launches of the ALIGN builds: sum of a run's dld_lanczos launch totals (96 steps from")
    print("   basis 1 in 3 launches of 32), from the build's single-step constants of table 2 with d = 0 (nothing of")
    print("   the run is in the fit); then the d the run implies")
    print("=" * 110)
    print(HDR)
    dfit = {}
    for sha in ALIGNED:
        t_op, a, b = con[sha]
        for r in sel(sha, "lzrun"):
            v = np.array([r["cycles"]], dtype=float)
            p = t_lz_run(r["steps"], r["m"], t_op, a, b)
            d = (v[0] - p) / (r["steps"] - r["launches"])
            dfit[sha] = d
            row("4", True, f"{label(sha)}{' PROF' if bi(sha, 'PROF') else ''}", v, p,
                f"d = {d:+.0f} ({100 * d / t_op:+.2f} % of T_op)")

    print()
    print("=" * 110)
    print("5. Runs of the other mirror builds (ALIGN = 0, one sample per PE, blocking launches)")
    print("=" * 110)
    others = [s for s in BUILDS if bi(s, "MIRROR") and not bi(s, "ALIGN") and bi(s, "MAX_X") == 1
              and sel(s, "lzrun")]

    def runs(sha):
        return sorted({(r["steps"], r["launches"], r["m"]) for r in sel(sha, "lzrun")})
    # 5a: the premium of a blocking launch of an ALIGN = 0 build, from one build's 16- against 32-step launches
    ref = [s for s in others if BUILDS[s]["first_log"].startswith("pca_dld_S755_c21_mir_std_20261129")][0]
    s32, s16 = cyc(ref, "lzrun", m=32), cyc(ref, "lzrun", m=16)
    n_ref = sel(ref, "lzrun", m=16)[0]
    f_u = (s16.mean() - s32.mean()) / (n_ref["launches"] - sel(ref, "lzrun", m=32)[0]["launches"])
    print(f" 5a. F_u = {f_u:.0f} cycles per blocking launch, from {label(ref)} (96 steps in 6 launches against 3). "
          f"The 16-step runs of the other builds from their own 32-step runs + F_u per extra launch (a weak test: "
          f"the premium is 0.1 % of the sum; the builds' own premiums are in the last column):")
    print(HDR)
    for sha in others:
        if sha == ref or not len(cyc(sha, "lzrun", m=16)):
            continue
        r16, r32 = sel(sha, "lzrun", m=16)[0], sel(sha, "lzrun", m=32)[0]
        dl = r16["launches"] - r32["launches"]
        row("5a", True, f"{label(sha)} {r16['steps']} in {r16['launches']}", cyc(sha, "lzrun", m=16),
            cyc(sha, "lzrun", m=32).mean() + dl * f_u,
            f"its own premium {(cyc(sha, 'lzrun', m=16).mean() - cyc(sha, 'lzrun', m=32).mean()) / dl:.0f} per launch")
    # 5b: the steady-state step of a genome from its ALIGN build's run, for the other builds of that genome
    print(f" 5b. per genome C = (run sum of the ALIGN PROF = 0 build - b nfsum) / steps, b = {B0:.1f} (table 3); "
          f"other builds of the genome: steps C + b nfsum + launches F_u")
    print(HDR)
    cg = {}
    for g, sha in MIRT.items():
        r = sel(sha, "lzrun")[0]
        cg[g] = (r["cycles"] - B0 * nfsum(r["steps"])) / r["steps"]
    for sha in others:
        g = BUILDS[sha]["genome"]
        if g not in cg:
            continue
        same = bi(sha, "CHUNK") == bi(MIRT[g], "CHUNK")
        for n, nl, mm in runs(sha):
            v = cyc(sha, "lzrun", steps=n, launches=nl)
            p = n * cg[g] + B0 * nfsum(n) + nl * f_u
            if same:
                row("5b", True, f"{label(sha)} {n} in {nl}", v, p, f"x {BUILDS[sha]['xcols']} cols")
            else:
                print(f"  {label(sha) + f' {n} in {nl}':34s} {len(v):2d} {v.mean():12.0f} {spread(v):6.2f} {p:12.0f} "
                      f"{pct(p, v.mean()):+7.2f}  not counted: another CHUNK = another solve (T_op is per build)")
    # 5c: kgp1, the 256-step run from the 135-step run of another build (b from chr21 / chr1)
    kg = sorted([s for s in others if BUILDS[s]["genome"] == "kgp1"], key=lambda s: bi(s, "NPC"))
    if len(kg) == 2:
        n, nl, mm = runs(kg[0])[0]
        c_k = (cyc(kg[0], "lzrun").mean() - B0 * nfsum(n) - nl * f_u) / n
        print(f" 5c. kgp1 (6,404 samples): C = {c_k:.0f} from the {n}-step run of the NPC = 136 build; the NPC = 320 "
              f"build's run with b = {B0:.1f} and F_u from chr21:")
        print(HDR)
        row("5c", False, f"{label(kg[0])} {n} in {nl}", cyc(kg[0], "lzrun"), n * c_k + B0 * nfsum(n) + nl * f_u)
        n2, nl2, mm2 = runs(kg[1])[0]
        row("5c", True, f"{label(kg[1])} {n2} in {nl2}", cyc(kg[1], "lzrun"),
            n2 * c_k + B0 * nfsum(n2) + nl2 * f_u)
        b_k = ((cyc(kg[1], "lzrun").mean() - nl2 * f_u) / n2 - (cyc(kg[0], "lzrun").mean() - nl * f_u) / n) \
            / (nfsum(n2) / n2 - nfsum(n) / n)
        print(f"     (the two runs alone give b = {b_k:.1f} for kgp1)")

    # 5d: the operator's own blocking launch (run_mirror.py, same build) as the per-matrix input
    withop = [s for s in others if len(cyc(s, "mop"))]
    cal = [s for s in withop if BUILDS[s]["genome"] == "chr21" and BUILDS[s]["weights"] != "None"
           and bi(s, "NB") == 1][0]
    n, nl, mm = runs(cal)[0]
    g_u = (cyc(cal, "lzrun", steps=n, launches=nl).mean() - B0 * nfsum(n) - nl * f_u) / n - 2 * A0 \
        - cyc(cal, "mop").mean()
    print(f" 5d. from the build's own dld_solve launch (run_mirror.py; blocking, ALIGN = 0, so it holds the launch's "
          f"travel): step intercept = T_solve + g + 2 a, g = {g_u:.0f} fitted on {label(cal)}; a, b, F_u as above")
    print(HDR)
    for sha in withop:
        for n, nl, mm in runs(sha):
            v = cyc(sha, "lzrun", steps=n, launches=nl)
            t_s = cyc(sha, "mop")
            row("5d", sha != cal, f"{label(sha)} {n} in {nl}", v,
                n * (t_s.mean() + g_u + 2 * A0) + B0 * nfsum(n) + nl * f_u,
                f"T_solve {t_s.mean():.0f} (n {len(t_s)}, max-min {spread(t_s):.2f} %)")

    print()
    print("=" * 110)
    print("6. Power iteration from Lanczos: a build's dld_pca(m, 30) launches (the last of a queued train) from the")
    print(f"   steady-state step of ITS Lanczos runs: per step C_X - a + 30 b, C_X = (run sum - b nfsum - launches F_u)")
    print(f"   / steps, a = {A0:.0f}, b = {B0:.1f} from the two ALIGN builds (table 3). Nothing of these builds' power")
    print("   iteration is in a fit")
    print("=" * 110)
    print(HDR)
    two_s = [s for s in BUILDS if bi(s, "MIRROR") and not bi(s, "ALIGN") and bi(s, "MAX_X") == 2 and sel(s, "lzrun")]
    for grp, tab in ((others, "6"), (two_s, "6x2")):
        if grp is two_s:
            print("  two samples per PE (chr1 500k), with the constants of one sample per PE (b is not measured there):")
        for sha in grp:
            if not sel(sha, "pcaq"):
                continue
            n, nl, mm = runs(sha)[0]
            c_x = (cyc(sha, "lzrun", steps=n, launches=nl).mean() - B0 * nfsum(n) - nl * f_u) / n
            for m in (8, 1):
                v = cyc(sha, "pcaq", m=m)
                row(tab, True, f"{label(sha)} m={m}", v, m * (c_x - A0 + 30 * B0))

    print()
    print("=" * 110)
    print("7. Ritz vectors: sum of a run's lz_ritz launches = L_r r0 + r1 m npc (npc = 30 vectors, basis of m steps)")
    print("=" * 110)
    one = [s for s in BUILDS if bi(s, "MIRROR") and bi(s, "MAX_X") == 1 and sel(s, "ritz")]
    fitb = [s for s in one if BUILDS[s]["genome"] == "chr21" and "mir2" in BUILDS[s]["first_log"]]
    A, y = [], []
    for sha in fitb:
        for r in sel(sha, "ritz"):
            A.append([r["launches"], r["steps"] * 30.0])
            y.append(r["cycles"])
    (r0, r1), *_ = np.linalg.lstsq(np.array(A), np.array(y, dtype=float), rcond=None)
    print(f" r0 = {r0:.0f} per launch, r1 = {r1:.2f} per broadcast word, from the two chr21 'mir2' builds (m = 96, 128)")
    print(HDR)
    for sha in one:
        for n in sorted({r["steps"] for r in sel(sha, "ritz")}):
            rr = sel(sha, "ritz", steps=n)
            tag = " PROF" if bi(sha, "PROF") else ""
            old = "_mir_std_20261129" in BUILDS[sha]["first_log"] or "_mir_unit_20261129" in BUILDS[sha]["first_log"]
            old = old and BUILDS[sha]["genome"] == "chr21"
            v = cyc(sha, "ritz", steps=n)
            p = rr[0]["launches"] * r0 + r1 * n * 30.0
            name = f"{label(sha)}{tag} m={n} kb={rr[0]['kb']}"
            if tag:
                print(f"  {name:34s} {len(v):2d} {v.mean():12.0f} {spread(v):6.2f} {p:12.0f} {pct(p, v.mean()):+7.2f}  "
                      f"not counted: event log on (another kernel class)")
            else:
                row("7", sha not in fitb, name, v, p,
                    "the first two mirror builds; cause not known" if old else "")
    two = [s for s in BUILDS if bi(s, "MIRROR") and bi(s, "MAX_X") == 2 and sel(s, "ritz")]
    if two:
        src = sel(two[0], "ritz")[0]
        r1b = (cyc(two[0], "ritz").mean() - src["launches"] * r0) / (src["steps"] * 30.0)
        print(f" two samples per PE (chr1 500k, 1 M samples): r1 = {r1b:.2f} from {label(two[0])} (r0 kept)")
        print(HDR)
        for sha in two:
            for n in sorted({r["steps"] for r in sel(sha, "ritz")}):
                rr = sel(sha, "ritz", steps=n)
                row("7", sha != two[0], f"{label(sha)} m={n} kb={rr[0]['kb']}", cyc(sha, "ritz", steps=n),
                    rr[0]["launches"] * r0 + r1b * n * 30.0)

    print()
    print("=" * 110)
    print("8. Where a single step's cycles are (profiled builds, per-PE counters; npz_split.txt)")
    print("=" * 110)
    p = os.path.join(HERE, "npz_split.txt")
    if os.path.exists(p):
        with open(p) as f:
            sp = [json.loads(ln) for ln in f if ln.strip()]
        for r in sp:
            if "wall_split_solve_pass1_pass2_proj" in r:
                w = r["wall_split_solve_pass1_pass2_proj"]
                print(f"  {r['build']} dld_pca(1, 30), wall time from the aligned start: the last solve ends at {w[0]} "
                      f"on PE {tuple(r['solve_end_max_pe'][1:])}, the last pass 1 +{w[1]} on "
                      f"{tuple(r['pass1_end_max_pe'][1:])}, the last pass 2 +{w[2]} and the last projection +{w[3]} "
                      f"on {tuple(r['end_max_pe'][1:])} = {sum(w)} (launch total {r['launch_total']})")
        for r in sp:
            if r["step"].startswith("lz"):
                s = r["crit_pe_slots"]
                print(f"  {r['build']} {r['step']:6s}: the PE that ends last {tuple(r['end_max_pe'][1:])}: its own solve "
                      f"ends {r['crit_pe_solve_end']}, its passes 1 {s[1]}, passes 2 {s[2]}, projections {s[3]}; the "
                      f"PEs end between {r['end_q'][0]} and {r['end_q'][4]}")

    print()
    print("=" * 110)
    print("9. Two direct readings: the projection slot (PE-local: its max over PEs is one PE's own work) and the")
    print("   premium of a queued single-step launch over a step of a queued 8-step launch (dld_pca, nf = 30)")
    print("=" * 110)
    for smp in (1, 2):
        pj = [r["proj"] / r["m"] for sha in BUILDS if bi(sha, "MIRROR") and bi(sha, "MAX_X") == smp
              for r in sel(sha, "pcaq") if r["nf"] == 30]
        pm = [cyc(sha, "pcaq", m=1)[0] - cyc(sha, "pcaq", m=8)[0] / 8 for sha in BUILDS
              if bi(sha, "MIRROR") and bi(sha, "MAX_X") == smp and len(cyc(sha, "pcaq", m=1))]
        if pj:
            print(f"  {smp} sample(s) per PE: projection of dld_pca(., 30) {min(pj):.0f} .. {max(pj):.0f} cycles per step "
                  f"over {len(pj)} launches of {len(pm)} builds; T(m = 1) - T(m = 8) / 8: median {np.median(pm):+.0f}, "
                  f"{min(pm):+.0f} .. {max(pm):+.0f}")
    print("  the nf slope of dld_pca is NOT measured on a mirror build (every launch there has nf = 30):")
    for sha in BUILDS:
        z, t = sel(sha, "pcaq", nf=0), sel(sha, "pcaq", nf=30)
        if z and t:
            for m in (1, 8):
                c0 = [r["cycles"] for r in z if r["m"] == m][0] / m
                c30 = [r["cycles"] for r in t if r["m"] == m][0] / m
                print(f"    {label(sha)} (fused 2K system, MIRROR = 0; queued, m = {m}): nf = 0 {c0:.0f}, nf = 30 "
                      f"{c30:.0f} per step: {(c30 - c0) / 30:.1f} cycles per vector against b = {B0:.1f} "
                      f"(extrapolating to nf = 0 with b would be off by {(B0 * 30 - (c30 - c0)):+.0f} cycles)")
    for lb, v in proj:
        if "kgp1" in lb and v.max() < 20000:
            print(f"    {lb}: pca_project(0) = {v.mean():.0f} (one all-reduce on 0 vectors, no solve) against "
                  f"a = {A0:.0f}")
    lp = sorted({(r["nf"], r["proj"] // 8, bi(sha, "MAX_X")) for sha in BUILDS if bi(sha, "MIRROR")
                 for r in sel(sha, "lzparts")})
    print("  projections of a Lanczos step (both, mean of 8 steps from basis j0), (j0, cycles, samples per PE): "
          + ", ".join(f"({a}, {b}, {c})" for a, b, c in lp))

    print()
    print("=" * 110)
    print("Summary, per table (|err| %; a run can appear in several tables, so no pooled figure is given)")
    print("=" * 110)
    what = {"2": "single steps of a build from its own op / lz 8 / lz 64 launches (lz 120, pca 30)",
            "3": "single steps of one genome from the other genome's (a, b) and its own T_op",
            "4": "sums of 3 x 32-step launches from single-step constants, d = 0",
            "5a": "16-step runs from the 32-step runs + F_u (weak: 0.1 % effect)",
            "5b": "runs of other builds of the same matrix from the ALIGN build's run (reproducibility of C)",
            "5c": "kgp1: the 256-step run from the 135-step run, b from chr21 / chr1",
            "5d": "runs from the build's own unaligned dld_solve launch, offset fitted on one chr21 build",
            "6": "queued dld_pca(m, 30) from the same build's Lanczos runs, (a, b) from the ALIGN builds",
            "6x2": "the same with two samples per PE (constants of one sample per PE)",
            "7": "sums of lz_ritz launches, (r0, r1) from two chr21 builds; r1 refitted for two samples per PE"}
    for tab in sorted({t for t, h, e, w in ERR}):
        e = np.abs([x for t, h, x, w in ERR if t == tab and h])
        w = np.abs([w for t, h, x, w in ERR if t == tab and h])
        print(f"  table {tab:3s} held out n = {len(e):2d}: mean {e.mean():.2f}, max {e.max():.2f}; against the worst single "
              f"repeat max {w.max():.2f}, {int((w > 1.0).sum())} over 1 %   [{what[tab]}]")
    fu_all = [f_u] + [(cyc(s_, "lzrun", m=16).mean() - cyc(s_, "lzrun", m=32).mean())
                      / (sel(s_, "lzrun", m=16)[0]["launches"] - sel(s_, "lzrun", m=32)[0]["launches"])
                      for s_ in others if s_ != ref and len(cyc(s_, "lzrun", m=16))]
    print(f"  constants (S = 755, one sample per PE, PROF = 0): a = {A0:.0f}, b = {B0:.1f}, r0 = {r0:.0f}, r1 = {r1:.2f};"
          f" F_u = {min(fu_all):.0f} .. {max(fu_all):.0f} over {len(fu_all)} builds ({f_u:.0f} used)")
    print("  d (cycles; per matrix and build): " + ", ".join(
        f"{label(s_)}{' PROF' if bi(s_, 'PROF') else ''} {v:+.0f}" for s_, v in dfit.items()))
    return A0, B0, f_u, r0, r1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict", choices=("pca", "lz"), default=None)
    ap.add_argument("--t-op", type=float, default=None, help="cycles of one dld_solve launch from the aligned start")
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--per-launch", type=int, default=32)
    ap.add_argument("--nf", type=int, default=30, help="pca: stored components")
    ap.add_argument("--d", type=float, default=0.0)
    ap.add_argument("--f", type=float, default=0.0, help="per blocking launch (ALIGN = 0 builds: F_u)")
    args = ap.parse_args()
    if args.predict:
        a_, b_, _ = fit_all(list(MIRT.values()))
        if args.predict == "lz":
            t = t_lz_run(args.steps, args.per_launch, args.t_op, a_, b_, args.d, args.f)
        else:
            nl = -(-args.steps // args.per_launch)
            t = args.steps * (args.t_op + a_ + b_ * args.nf) + (args.steps - nl) * args.d + nl * args.f
        print(f"{args.predict}: {args.steps} steps, {args.per_launch} per launch, T_op {args.t_op:.0f}, a {a_:.0f}, "
              f"b {b_:.1f}: {t:.0f} cycles ({t / args.steps:.0f} per step)")
    else:
        main()
