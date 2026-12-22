#!/usr/bin/env python3
"""cohort_score.py <cohort dir> <sealed cohort predictions> [--g1m <g1m dir>] [--g1m-pred <sealed 1M file>]
                   [--pca <pca/results.txt>] [--mhz 750] [--out score.md]

The chr1 haplotype sweep after its jobs: one row per cohort size.
  1. solve (coh<k>k_sq; 1M: g1_chr1f_sq of --g1m): kernel cycles (median of the 12 barrier'd solves, max over PEs)
     against the sealed lane total, one solve end to end one at a time and 8 queued;
  2. operator, graph stored once (coh<k>k_mir_e2e / g1_chr1f_mir_e2e, run_mirror.py): kernel cycles, one application
     complete in device layout one at a time (opr1) and queued (plr8), and
     gamma = (complete, device layout, one at a time - kernel) / kernel   (ours.tex, the I/O model);
  3. Lanczos (job pcoh<k>k_std / p1m1_std of --pca): steps, launches, seconds for 30 components (mean of the runs),
     and the single steps (PROFSTEP launch totals) against the sealed step predictions (PRED_STEP).
Reads launch logs and dld_times.npz only."""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for d in (HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", "..", "twin", "diag", "final")):
    if os.path.exists(os.path.join(d, "g1m_score.py")):
        sys.path.insert(0, d)
from g1m_score import chip_of, fl, kv, parse_run  # noqa: E402


def opt(a, name, default=None):
    if name in a:
        i = a.index(name); v = a[i + 1]; del a[i:i + 2]
        return v
    return default


def mirror_run(path):
    """seq -> RESULT_MIRROR_IO fields, 'verdict'"""
    r = {"seq": {}, "verdict": ""}
    if os.path.exists(path):
        for ln in open(path, errors="replace"):
            ln = ln.strip()          # the launcher's .out indents the driver's lines
            if ln.startswith("RESULT_MIRROR_IO,"):
                d = kv(ln); r["seq"][d.get("seq", "?")] = d
            elif ln.startswith("RESULT_MIRROR,"):
                r["verdict"] = ln.strip().split(",")[-1]
            elif "WATCHDOG" in ln:
                r["verdict"] = "watchdog"
    return r


def pca_blocks(path):
    """job -> lines of its LAST block in pca/results.txt"""
    b, cur = {}, None
    if path and os.path.exists(path):
        for ln in open(path, errors="replace"):
            m = re.match(r"== (\S+) \(result\)", ln)
            if m:
                cur = m.group(1); b[cur] = []
            elif cur:
                b[cur].append(ln.strip())
    return b


def main():
    a = sys.argv[1:]
    mhz = float(opt(a, "--mhz", 750)); out = opt(a, "--out"); g1m = opt(a, "--g1m"); g1p = opt(a, "--g1m-pred")
    pca = pca_blocks(opt(a, "--pca"))
    C, predf = a[0], a[1]
    lane, step = {}, {}
    for f in [predf] + (g1p.split(",") if g1p else []):     # --g1m-pred: comma-separated (1M lane, 1M step seals)
        if f and os.path.exists(f):
            for ln in open(f):
                p = ln.strip().split(",")
                if p[0] == "PRED_LANE":
                    lane[p[1]] = fl({"l": ln.split("lane=")[1].split(",")[0]}, "l")
                elif p[0] == "PRED_STEP":
                    d = kv(ln); step[(p[1], d.get("step"))] = fl(d, "E")
    pts = []      # (haplotypes, square name, its dir, its run, mirror name, e2e run, pca job)
    for b in sorted((x for x in os.listdir(f"{C}/hw") if re.match(r"dld_S755_coh\d+k_sq$", x)),
                    key=lambda x: int(re.search(r"coh(\d+)k", x).group(1))):
        k = int(re.search(r"coh(\d+)k", b).group(1))
        pts.append((k * 1000, f"coh{k}k_sq", f"{C}/hw/{b}", f"{C}/launch/run_coh{k}k_sq.out", f"coh{k}k_mir",
                    f"{C}/launch/run_coh{k}k_mir_e2e.out", f"pcoh{k}k_std"))
    if g1m:
        pts.append((1000000, "g1_chr1f_sq", f"{g1m}/hw/dld_S755_g1_chr1f_sq", f"{g1m}/launch/run_g1_chr1f_sq.out",
                    "g1_chr1f_mir", f"{C}/launch/run_g1_chr1f_mir_e2e.out", "p1m1_std"))
    L = []
    P = L.append
    P(f"### chr1 haplotype sweep: one solve (UP), kernel at {mhz:.0f} MHz\n")
    P("| haplotypes | rows K | kernel cycles, median (min–max, n) | lane | lane err | kernel ms | x MB | y MB | "
      "complete, one ms | complete, 8 queued ms / solve | status |")
    P("|---" * 11 + "|")
    for h, n, bd, run, mn, e2e, job in pts:
        r = parse_run(run); c = chip_of(f"{bd}/dld_times.npz")
        s1, s8 = r["seq"].get("nbr1", {}), r["seq"].get("nbr8", {})
        ln_ = lane.get(n, float("nan"))
        if c is None:
            P(f"| {h:,} | | {'watchdog' if r['watchdog'] else 'no run yet'} | {ln_:,.0f} | | | | | | | {r['status']} |")
            continue
        P(f"| {h:,} | {s1.get('K', '')} | {c[0]:,.0f} ({c[1]:,}–{c[2]:,}, {c[3]}) | {ln_:,.0f} | "
          f"{100 * (ln_ - c[0]) / c[0]:+.2f} % | {c[0] / (mhz * 1e3):.3f} | {fl(s1, 'x_MB'):.2f} | {fl(s1, 'y_MB'):.2f} | "
          f"{fl(s1, 'complete_median_ms'):.3f} | {fl(s8, 'complete_median_ms'):.3f} | {r['status']} |")
    P(f"\n### chr1 haplotype sweep: one application of the operator (graph stored once), kernel at {mhz:.0f} MHz\n")
    P("| haplotypes | kernel cycles, median | kernel ms | vector MB each way | complete, device layout, one at a time ms | "
      "γ = (complete − kernel) / kernel | queued (8) ms / application | complete with pack + unpack, one ms | verdict |")
    P("|---" * 9 + "|")
    for h, n, bd, run, mn, e2e, job in pts:
        m = mirror_run(e2e)
        if not m["seq"]:
            P(f"| {h:,} | {m['verdict'] or 'no run yet'} | | | | | | | |")
            continue
        bar, op, pl, nb = (m["seq"].get(t, {}) for t in ("bar", "opr1", "plr8", "nbr1"))
        cyc = fl(bar, "rep_cycles_median"); kern = cyc / (mhz * 1e3); one = fl(op, "complete_median_ms")
        P(f"| {h:,} | {cyc:,.0f} | {kern:.3f} | {fl(op, 'x_MB'):.2f} | {one:.3f} | {(one - kern) / kern:.2f} | "
          f"{fl(pl, 'complete_median_ms'):.3f} | {fl(nb, 'complete_median_ms'):.3f} | {m['verdict']} |")
    P("\n### chr1 haplotype sweep: Lanczos, 30 components (standardized weights)\n")
    P("| haplotypes | steps | launches | Lanczos s, mean (runs) | Ritz vectors s | total s | lz:64: E chip (E sealed, "
      "E err; step total err) | pca:30: E chip (E sealed, E err; step total err) | operator launch cycles | verdicts |")
    P("|---" * 10 + "|")
    allps = []
    for h, n, bd, run, mn, e2e, job in pts:
        ls = pca.get(job)
        if not ls:
            P(f"| {h:,} | no run yet | | | | | | | | |")
            continue
        lz = [kv(x) for x in ls if x.startswith("RESULT_LANCZOS,")]
        ps = {}
        for x in ls:
            if x.startswith("PROFSTEP,"):
                # launch total = median of the repeats (totals_of_N), as in the sealed 1M PCA-step predictions
                d = kv(x); mt = re.search(r"totals_of_\d+=([0-9;]+)", x)
                v = sorted(int(t) for t in mt.group(1).split(";")) if mt else [fl(d, "launch_total")]
                ps["op" if d.get("kind") == "op" else f"{d.get('kind')}:{d.get('nf')}"] = (
                    v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2)

        def cell(s):
            # E = cycles the step's launch adds to the operator launch of the same build (the sealed quantity);
            # step total err = (measured op + sealed E - measured step) / measured step
            got, op_, e = ps.get(s, float("nan")), ps.get("op", float("nan")), step.get((mn, s), float("nan"))
            if not (got == got and op_ == op_):
                return f"{got:,.0f}"
            ec = got - op_
            if e != e:
                return f"{ec:,.0f} (no seal)"
            return f"{ec:,.0f} ({e:,.0f}, {100 * (e - ec) / ec:+.1f} %; {100 * (op_ + e - got) / got:+.2f} %)"
        mean = lambda k_: sum(fl(d, k_) for d in lz) / len(lz) if lz else float("nan")   # noqa: E731
        ver = ",".join(x.strip().split(",")[-1] for x in ls if x.startswith("RESULT_LANCZOS,"))
        P(f"| {h:,} | {lz[0].get('steps', '') if lz else ''} | {lz[0].get('launches', '') if lz else ''} | "
          f"{mean('lanczos_s'):.4f} ({len(lz)}) | {mean('ritz_s'):.4f} | {mean('pca_s'):.4f} | {cell('lz:64')} | "
          f"{cell('pca:30')} | {ps.get('op', float('nan')):,.0f} | {ver} |")
        allps.append((h, mn, ps))
    # every sealed step (pca:30, lz:8, lz:64, lz:120) at every point
    P("\n### chr1 haplotype sweep: sealed step scores (E = cycles a step's launch adds to the operator launch; "
      "launch totals = median of the PROFSTEP repeats)\n")
    P("| haplotypes | step | operator launch | step launch | E chip | E sealed | E err | step total (op + E sealed) | "
      "step total err |")
    P("|---" * 9 + "|")
    for h, mn, ps in allps:
        op_ = ps.get("op", float("nan"))
        for s_ in ("pca:30", "lz:8", "lz:64", "lz:120"):
            got, e = ps.get(s_, float("nan")), step.get((mn, s_), float("nan"))
            if not (got == got and op_ == op_ and e == e):
                P(f"| {h:,} | {s_} | {op_:,.0f} | {got:,.0f} | | {e:,.0f} | | | |")
                continue
            ec = got - op_
            P(f"| {h:,} | {s_} | {op_:,.0f} | {got:,.0f} | {ec:,.0f} | {e:,.0f} | {100 * (e - ec) / ec:+.1f} % | "
              f"{op_ + e:,.0f} | {100 * (op_ + e - got) / got:+.2f} % |")
    s = "\n".join(L) + "\n"
    if out:
        open(out, "w").write(s)
    print(s)


if __name__ == "__main__":
    main()
