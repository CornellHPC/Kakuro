#!/usr/bin/env python3
"""t10_stats.py [--tsv out.tsv] [--md out.md] [--name <regex>] <results.txt | log> ...: statistics over the in-job
trials of the CS-3 jobs (at least 10 trials per measurement; mean, median, variance, error bars).

Input: result files of the launch scripts (blocks `== <name> (result) ...`; the LAST such block of a name counts;
blocks relabeled void / lost do not match) or a single driver log (the whole file = one block named by the file).
Trial lines:
  RESULT_SOLVE_TRIAL   run_dld_test.py: one timed repetition of a sequence (pack, H2D, [barrier], launch, D2H, unpack)
  PROBE,trial          the probe's back-to-back and timeline cases (H2D / launch / D2H split of one solve)
  RESULT_MIRROR_TRIAL  run_mirror.py: one application of the stored-once operator
  RESULT_PCA + PCA_PARTS, RESULT_LANCZOS + LANCZOS_PARTS + LANCZOS_WAFER   run_pca.py: one complete eigen-solve
  QUERY_REP            down_query.py: one complete product in the GRG's own orders (scatter, H2D, launch, D2H, gather)
Rules (fixed before the data):
  * all = every trial of the job. warm = without the first WARM trials of the group: 2 for solves, probes and
    operator applications (the first repetitions pay first-touch costs: 1M chr21 `bar` rep 0 io 7.9 ms, rep 1 4.1;
    the probe's own summary drops 2 as well), 1 for PCA runs (the first run in a process is slower). 12 solve
    repetitions leave 10 warm trials. Headline = warm; the first trial is printed next to it.
  * A queued sequence (nbr8, plr8, ...) times a batch: one trial = one batch of 8 (its per-solve mean), n = batches.
  * 95 % interval = mean +- t(0.975, n - 1) s / sqrt(n), s with n - 1 (the trials of one job: within-job spread
    only; the spread between jobs is the comparison of jobs, not this interval).
  * A PCA run that fails its reference check stays in the timing statistics and is counted (pass k of n).
  * A query job: warm = without repetition 0, the driver's own rule (its RESULT_*_QUERY median is over
    repetitions 1..N, the quantity of the draft's "median of 30"); group = packing:transfer.
  * Once per job (n = 1 per job, no in-job statistics): program load, table load, stage times.
Output: --tsv long table (set file, job, kind, group, field, n, mean, median, var, sd, ci95, min, max, first,
n_warm, mean_warm, median_warm, var_warm, sd_warm, ci95_warm, min_warm, max_warm); --md the paper-facing tables.
"""
import json
import math
import os
import re
import statistics as st
import sys

T975 = [0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def tq(dof):
    return T975[dof] if 1 <= dof <= 30 else (1.96 + 2.4 / dof if dof > 30 else float("nan"))


def summ(v):
    v = [x for x in v if x is not None and math.isfinite(x)]
    n = len(v)
    if n == 0:
        return None
    m = st.fmean(v)
    var = st.variance(v) if n > 1 else float("nan")
    sd = math.sqrt(var) if n > 1 else float("nan")
    ci = tq(n - 1) * sd / math.sqrt(n) if n > 1 else float("nan")
    return dict(n=n, mean=m, median=st.median(v), var=var, sd=sd, ci=ci, min=min(v), max=max(v))


def kv(line):
    """key=value fields of a comma-separated line (text in a trailing parenthesis dropped)."""
    line = re.sub(r"\s+\(.*$", "", line.strip())
    d = {}
    for p in line.split(","):
        if "=" in p:
            k, v = p.split("=", 1)
            d[k.strip()] = v.strip()
    return d


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def blocks(path):
    """(name, [lines]) of the last (result) block per name; a file without block headers = one block."""
    txt = open(path, errors="replace").read().splitlines()
    out, cur, any_h = {}, None, False
    for ln in txt:
        m = re.match(r"^== (\S+) \(result\)", ln)
        if re.match(r"^== \S+ \((result|void|lost)", ln):
            any_h = True
            cur = None
            if m:
                cur = m.group(1)
                out[cur] = []
            continue
        if cur is not None:
            out[cur].append(ln.strip())
    if not any_h:
        out[re.sub(r"\.(log|out|txt)$", "", os.path.basename(path))] = [x.strip() for x in txt]
    return out


WARM = {"solve": 2, "probe": 2, "mirror": 2, "power": 1, "lanczos": 1, "query": 1}


def collect(lines):
    """-> trials[(kind, group)][trial index][field] = value; singles[field] = value; flags."""
    tr, single, flags = {}, {}, {}

    def put(kind, group, idx, d, skip=()):
        t = tr.setdefault((kind, group), {}).setdefault(idx, {})
        for k, v in d.items():
            x = num(v)
            if k in skip or x is None:
                continue
            t[k] = x

    for ln in lines:
        if ln.startswith("RESULT_SOLVE_TRIAL,"):
            d = kv(ln)
            put("solve", f"{d.get('seq')}", int(d["rep"]), d, ("rep", "batch"))
            t = tr[("solve", f"{d.get('seq')}")][int(d["rep"])]
            if t.get("cycles", 0) < 0:
                t.pop("cycles")
        elif ln.startswith("PROBE,trial,"):
            lab = ln.split(",")[2]
            d = kv(ln)
            put("probe", f"{lab}:{d.get('case')}", int(d["rep"]), d, ("rep",))
            t = tr[("probe", f"{lab}:{d.get('case')}")][int(d["rep"])]
            # the timeline's split: the H2D handle done, and the rest (launch + kernel + D2H). The launch handle is
            # done before the H2D handle on the CS-3 (the call was accepted: not the kernel's end), so it splits nothing;
            # launch_ack_ms keeps when it was seen
            if "h2d_done_ms" in t and "total_ms" in t and t["h2d_done_ms"] == t["h2d_done_ms"]:
                t["h2d_ms"] = t["h2d_done_ms"]
                t["rest_ms"] = t["total_ms"] - t["h2d_done_ms"]
                if t.get("launch_done_ms") == t.get("launch_done_ms") and "launch_done_ms" in t:
                    t["launch_ack_ms"] = t["launch_done_ms"]
        elif ln.startswith("RESULT_MIRROR_TRIAL,"):
            d = kv(ln)
            put("mirror", f"{d.get('seq')}", int(d["rep"]), d, ("rep", "batch"))
            t = tr[("mirror", f"{d.get('seq')}")][int(d["rep"])]
            if t.get("cycles", 0) < 0:
                t.pop("cycles")
        elif ln.startswith(("RESULT_PCA,", "PCA_PARTS,")):
            d = kv(ln)
            m = re.match(r"(\d+):", d.get("run", ""))
            if not m:
                continue
            i = int(m.group(1))
            put("power", "power", i, d, ("run", "S", "K", "samples", "npc", "iters_max", "tol"))
            if ln.startswith("RESULT_PCA,"):
                tr[("power", "power")][i]["pass"] = 1.0 if ln.rstrip().endswith("PASS") else 0.0
        elif ln.startswith(("RESULT_LANCZOS,", "LANCZOS_PARTS,", "LANCZOS_WAFER,")):
            d = kv(ln)
            m = re.match(r"lz(\d+):", d.get("run", ""))
            if not m:
                continue
            i = int(m.group(1))
            if ln.startswith("LANCZOS_WAFER,"):
                d = {"wafer_" + k: v for k, v in d.items() if k != "run"}
            put("lanczos", "lanczos", i, d, ("run", "S", "K", "samples", "npc", "tol", "steps_per_launch"))
            if ln.startswith("RESULT_LANCZOS,"):
                tr[("lanczos", "lanczos")][i]["pass"] = 1.0 if ln.rstrip().endswith("PASS") else 0.0
        elif ln.startswith("QUERY_REP "):
            try:
                d = json.loads(ln[ln.index("{"):])
            except ValueError:
                continue
            for k in ("haplotype_to_mutation_ms", "mutation_to_haplotype_ms"):
                if k in d:
                    d["total_ms"] = d.pop(k)
            put("query", f"{d.get('packing')}:{d.get('transfer')}", int(d["rep"]), d, ("rep", "vector", "position", "packing", "transfer"))
        elif ln.startswith("QUERY_LAYOUT "):
            try:
                d = json.loads(ln[ln.index("{"):])
            except ValueError:
                continue
            flags["query"] = d
        elif ln.startswith(("RESULT_UP_QUERY,", "RESULT_DOWN_QUERY,")):
            flags["status"] = kv(ln).get("status")
            flags.setdefault("query_results", []).append(ln)
        elif ln.startswith("LANCZOS_START,"):
            d = kv(ln)
            flags.setdefault("lanczos_start", set()).add(f"seed={d.get('seed')} sha256={d.get('sha256')}")
        elif ln.startswith("PCA_LOAD,"):
            d = kv(ln)
            single["program_s"], single["load_s"] = num(d.get("program_s")), num(d.get("load_s"))
        elif ln.startswith("PCA_TABLES,"):
            d = kv(ln)
            single["tables_s"], single["setup_s"] = num(d.get("seconds")), num(d.get("setup_s"))
        elif "DLD_STAGE_TIMING" in ln or "DLD_RUN_TIMING" in ln:
            try:
                for k, v in json.loads(ln[ln.index("{"):]).items():
                    single[k] = float(v)
            except (ValueError, TypeError):
                pass
        elif ln.startswith("RESULT,") and "status=" in ln:
            flags["status"] = kv(ln).get("status")
        elif ln.startswith("RESULT_PCA_ALL,"):
            flags["status"] = ln.rstrip().split(",")[-1]
        elif "WATCHDOG" in ln or "Traceback" in ln:
            flags["trouble"] = ln[:80]
    return tr, single, flags


def rows_of(src, job, tr, single):
    out = []
    for (kind, group), t in sorted(tr.items()):
        # paper rule: every statistic over the FIRST 10 trials of a job (all columns and the
        # *_warm columns alike, n = 10); jobs with 10 or fewer trials are unchanged.
        idx = sorted(t)[:10]
        fields = sorted({k for i in idx for k in t[i]})
        w = WARM[kind]
        for f in fields:
            a = summ([t[i].get(f) for i in idx])
            b = summ([t[i].get(f) for i in idx])
            if not a:
                continue
            first = t[idx[0]].get(f)
            out.append([src, job, kind, group, f, a["n"], a["mean"], a["median"], a["var"], a["sd"], a["ci"], a["min"], a["max"],
                        first if first is not None else float("nan")]
                       + ([b["n"], b["mean"], b["median"], b["var"], b["sd"], b["ci"], b["min"], b["max"]] if b else [0] + [float("nan")] * 7))
    for k, v in sorted(single.items()):
        if v is not None:
            out.append([src, job, "job", "once", k, 1, v, v] + [float("nan")] * 3 + [v, v, v, 0] + [float("nan")] * 7)
    return out


def g(x, p=3):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{p}f}"


def cyc(c):
    return "-" if not c else "{:,.0f} ± {} ({:,.0f}; {})".format(c["mean"], g(c["ci"], 0), c["median"], g(c["sd"], 0))


def rng_(c):
    return "-" if not c else "{:.0f}–{:.0f}".format(c["min"], c["max"])


def full(c, p=4):
    return "-" if not c else "{} ± {} ({}; {}; {}–{})".format(g(c["mean"], p), g(c["ci"], p), g(c["median"], p), g(c["sd"], p), g(c["min"], p), g(c["max"], p))


def pm(c, p=4):
    return "-" if not c else "{} ± {}".format(g(c["mean"], p), g(c["ci"], p))


def pm0(c):
    return "-" if not c else "{:,.0f} ± {}".format(c["mean"], g(c["ci"], 0))


def md_tables(recs):
    """recs: list of (src, job, tr, single, flags)."""
    o = []

    def cell(t, f, w, p=3):
        idx = sorted(t)
        s = summ([t[i].get(f) for i in idx[w:]])
        return "-" if not s else f"{g(s['mean'], p)} ± {g(s['ci'], p)} ({g(s['median'], p)}; {g(s['sd'], p)})"

    sol = [(s, j, k[1], t) for s, j, tr, _si, _fl in recs for k, t in sorted(tr.items()) if k[0] == "solve"]
    if sol:
        o += ["### solves: per trial = pack + H2D + [barrier] + launch + D2H + unpack (ms; warm trials: mean ± 95 % half-width (median; SD))", "",
              "| job | sequence | n warm (all) | complete | link (io) | pack | unpack | kernel cycles | first trial complete |", "|---|---|---|---|---|---|---|---|---|"]
        for s, j, grp, t in sol:
            idx = sorted(t)
            cy = summ([t[i].get("cycles") for i in idx[2:]])
            o.append(f"| {j} | {grp} | {len(idx[2:])} ({len(idx)}) | {cell(t, 'complete_ms', 2)} | {cell(t, 'io_ms', 2)} | {cell(t, 'pack_ms', 2)} | "
                     f"{cell(t, 'unpack_ms', 2)} | {cyc(cy)} | {g(t[idx[0]].get('complete_ms'))} |")
        o.append("")
    pr = [(s, j, k[1], t) for s, j, tr, _si, _fl in recs for k, t in sorted(tr.items()) if k[0] == "probe"]
    if pr:
        o += ["### link probe: one solve at a time (ms; warm trials: mean ± 95 % half-width (median; SD))", "",
              "| job | case | n warm (all) | total | H2D done | rest = launch + kernel + D2H | launch handle done |", "|---|---|---|---|---|---|---|"]
        for s, j, grp, t in pr:
            idx = sorted(t)
            o.append(f"| {j} | {grp} | {len(idx[2:])} ({len(idx)}) | {cell(t, 'total_ms', 2)} | {cell(t, 'h2d_ms', 2)} | {cell(t, 'rest_ms', 2)} | {cell(t, 'launch_ack_ms', 2)} |")
        o.append("")
    mi = [(s, j, k[1], t) for s, j, tr, _si, _fl in recs for k, t in sorted(tr.items()) if k[0] == "mirror"]
    if mi:
        o += ["### stored-once operator: per application (ms; warm trials: mean ± 95 % half-width (median; SD))", "",
              "| job | sequence | n warm (all) | complete | link (io) | pack | unpack | kernel cycles |", "|---|---|---|---|---|---|---|---|"]
        for s, j, grp, t in mi:
            idx = sorted(t)
            cy = summ([t[i].get("cycles") for i in idx[2:]])
            o.append(f"| {j} | {grp} | {len(idx[2:])} ({len(idx)}) | {cell(t, 'complete_ms', 2)} | {cell(t, 'io_ms', 2)} | {cell(t, 'pack_ms', 2)} | "
                     f"{cell(t, 'unpack_ms', 2)} | {cyc(cy)} |")
        o.append("")
    qu = [(s, j, k[1], t, fl) for s, j, tr, _si, fl in recs for k, t in sorted(tr.items()) if k[0] == "query"]
    if qu:
        o += ["### complete products in the GRG's own orders (query jobs; ms; repetitions 1..N: mean ± 95 % half-width (median; SD))", "",
              "| job | direction | packing:transfer | n (all) | complete | pack (scatter) | H2D + kernel + D2H | H2D call | launch call | D2H wait | unpack (gather) | "
              "max abs error | repetition 0 complete | status |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for s, j, grp, t, fl in qu:
            idx = sorted(t)
            er = summ([t[i].get("max_abs") for i in idx])
            o.append(f"| {j} | {fl.get('query', {}).get('direction', '?')} | {grp} | {len(idx[1:])} ({len(idx)}) | {cell(t, 'total_ms', 1)} | {cell(t, 'scatter_ms', 1)} | "
                     f"{cell(t, 'resident_io_ms', 1)} | {cell(t, 'x_call_ms', 1)} | {cell(t, 'launch_ms', 1)} | {cell(t, 'y_wait_ms', 1)} | {cell(t, 'gather_ms', 1)} | "
                     f"{g(er['max']) if er else '-'} | {g(t[idx[0]].get('total_ms'))} | {fl.get('status', '?')} |")
        o.append("")
    pc = [(s, j, tr, si, fl) for s, j, tr, si, fl in recs if ("power", "power") in tr or ("lanczos", "lanczos") in tr]
    if pc:
        o += ["### PCA, 30 components: per run = one complete eigen-solve (s; all runs: mean ± 95 % half-width (median; SD; min–max); first run; runs 1.. mean)", "",
              "| job | method | n | pass | steps (min–max) | time per run | first run | later runs mean ± 95 % | program load s | tables s | start |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for s, j, tr, si, fl in pc:
            for kind in ("power", "lanczos"):
                t = tr.get((kind, kind))
                if not t:
                    continue
                idx = sorted(t)
                a = summ([t[i].get("pca_s") for i in idx])
                b = summ([t[i].get("pca_s") for i in idx[1:]])
                stp = summ([t[i].get("steps") for i in idx])
                ps = sum(1 for i in idx if t[i].get("pass") == 1.0)
                o.append(f"| {j} | {kind} | {a['n'] if a else 0} | {ps}/{len(idx)} | {rng_(stp)} | "
                         f"{full(a)} | "
                         f"{g(t[idx[0]].get('pca_s'), 4)} | {pm(b)} | {g(si.get('program_s'), 1)} | {g(si.get('tables_s'), 3)} | "
                         f"{'; '.join(sorted(fl.get('lanczos_start', []))) if kind == 'lanczos' and fl.get('lanczos_start') else 'driver rng'} |")
        o.append("")
        o += ["### Lanczos run, by part (s per run, all runs: mean ± 95 % half-width)", "",
              "| job | n | start | step launches | history reads (steps on the wafer + read) | host tridiagonal | Ritz vectors | total | wafer cycles (replay) |", "|---|---|---|---|---|---|---|---|---|"]
        for s, j, tr, si, fl in pc:
            t = tr.get(("lanczos", "lanczos"))
            if not t:
                continue
            idx = sorted(t)

            def c(f, p=4):
                a = summ([t[i].get(f) for i in idx])
                return "-" if not a else f"{g(a['mean'], p)} ± {g(a['ci'], p)}"
            wc = summ([t[i].get("wafer_total") for i in idx])
            o.append(f"| {j} | {len(idx)} | {c('start_s')} | {c('step_launch_s', 5)} | {c('hist_read_s')} | {c('tridiag_s')} | {c('ritz_s')} | {c('total_s')} | "
                     f"{pm0(wc)} |")
        o.append("")
    return o


def main():
    a = sys.argv[1:]
    tsv = md = None
    pat = re.compile(".")
    files = []
    while a:
        x = a.pop(0)
        if x == "--tsv":
            tsv = a.pop(0)
        elif x == "--md":
            md = a.pop(0)
        elif x == "--name":
            pat = re.compile(a.pop(0))
        else:
            files.append(x)
    recs, rows = [], []
    for f in files:
        if not os.path.exists(f):
            continue
        for job, lines in blocks(f).items():
            if not pat.search(job):
                continue
            tr, single, flags = collect(lines)
            if not tr:
                continue
            recs.append((f, job, tr, single, flags))
            rows += rows_of(f, job, tr, single)
    head = ["file", "job", "kind", "group", "field", "n", "mean", "median", "var", "sd", "ci95", "min", "max", "first",
            "n_warm", "mean_warm", "median_warm", "var_warm", "sd_warm", "ci95_warm", "min_warm", "max_warm"]
    if tsv:
        with open(tsv, "w") as fh:
            fh.write("\t".join(head) + "\n")
            for r in rows:
                fh.write("\t".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in r) + "\n")
    out = md_tables(recs)
    if md:
        open(md, "w").write("\n".join(out) + "\n")
    else:
        print("\n".join(out))
    print(f"t10_stats: {len(recs)} job(s) with trial lines, {len(rows)} statistics rows" + (f", {tsv}" if tsv else ""), file=sys.stderr)


if __name__ == "__main__":
    main()
