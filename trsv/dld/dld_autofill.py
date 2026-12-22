#!/usr/bin/env python3
"""
dld_autofill.py — choose how far to reduce a GRG before the solve, then place it.

The exact reduction (../grg_reduce.py --fill F) removes rows that are neither samples nor outputs when that adds at
most F edges per removed row. Fewer rows shorten every stream of the solve and usually remove levels; the price is
edges, i.e. apply work and table bytes on the PEs. Which F is best depends on the matrix and on the PE memory, so
this tool does not take F from the user: it runs dld_place.py on every rung of a reduction ladder and keeps the rung
whose placement the model puts lowest among those that fit the PE memory.

  python3 dld_autofill.py --base <prefix>_red --fills 8,16,32,64,128 --out place.npz [dld_place.py options]

--base B: the ladder files are B<F>_A.npz and B<F>_cutoffs.npy (written by `grg_reduce.py --fill 8,16,32,64,128
--out B`). Rungs whose files are missing are skipped. Everything after the known options is passed to dld_place.py.
The chosen schedule file records its matrix; build with that matrix (and its _outputs.npy, _rhs.npz).

Measured on the CS-3 (chr21, placement, cycles): fill 8 62,834; 16 57,889; 32 55,410 (model 64,309 /
56,326 / 53,872: the model keeps the order and is 2-3 % low on the higher rungs).

--collapse-max f (default 0.05; 0 switches it off): after the rung is chosen, also collapse its thin top levels into one
(dld_collapse.py: exact, fewer rounds, more edges), on every rung that models within --margin of the lowest one (what
a rung gains from its collapse differs, so the rung is not fixed first). The deepest cut whose block is still binary and adds at most the
fraction f of nonzeros is placed first, then shallower cuts while they model better; a cut is kept only if the model
puts it --collapse-margin below the uncollapsed rung. The collapsed matrix keeps the rung's rows, so it is built with
the rung's _outputs.npy and _rhs.npz.

The lane model chooses (the default; --placer-model switches it off, --build names the compiler,
default lane_fit.default_build: SDK 2.10; sdk14 only for reproducing a legacy SDK 1.4.0 choice): the rung
and the cut go by the lane model of lane_fit.py (cycle time and latency
of a lane separate, apply work on the lane's busiest PE; constants frozen) instead of the placer's own
figure. The placer's model is within 1 % at fill 8 and up to 9 % low on dense rungs; the lane model is within 4 %
on fills 8 to 128 (CS-3). Each candidate costs one more pass over its matrix.
The placement window is chosen by the lane model as well: the placer is asked for the windows of
--lane-lams (default 0.5,1,2,4; it stops widening by its own figure, which cannot tell them apart on dense matrices:
chr1 at fill 64, windows 1 / 2 / 4: placer 144,702 / 143,014 / 144,299, lane model 177,856 / 158,624 / 142,524),
keeps every one (dld_place.py --keep-windows), and the window that fits at the full piece size with the lowest lane
model time replaces the placer's choice.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="ladder prefix: <base><F>_A.npz, <base><F>_cutoffs.npy")
    ap.add_argument("--fills", default="8,16,32,64,128")
    ap.add_argument("--out", required=True, help="schedule .npz of the chosen rung")
    ap.add_argument("--work", default=None, help="directory for the per-rung schedules and logs (default: next to --out)")
    ap.add_argument("--margin", type=float, default=0.02, help="a higher rung replaces a lower one only if the model "
                    "puts it this far below (the model's rung-to-rung error on the chip)")
    ap.add_argument("--collapse-max", type=float, default=0.05, help="(default 0.05; 0 = off) > 0: also try collapsing the chosen rung's top "
                    "levels, as deep as the nonzeros grow by at most this fraction (e.g. 0.05)")
    ap.add_argument("--collapse-margin", type=float, default=0.03, help="a collapsed matrix replaces the rung only if "
                    "the model puts it this far below")
    ap.add_argument("--lane-model", action="store_true", help="(the default; kept for old commands)")
    ap.add_argument("--placer-model", action="store_true", help="choose by the placer's own one-rate figure "
                    "(no extra pass per candidate; it cannot rank the windows on dense matrices). With --collapse-max 0 "
                    "this is the earlier tool")
    ap.add_argument("--build", default=None, choices=["sdk14", "sdk210"], help="the compiler the lane model is asked "
                    "about (default: lane_fit.default_build = sdk210, every build is SDK 2.10; sdk14 = legacy 1.4.0)")
    ap.add_argument("--lane-lams", default="0.5,1.0,2.0,4.0", help="the window scales the placer is asked for "
                    "(unless --lam is among the placer options)")
    ap.add_argument("--reuse", action="store_true", help="keep a rung's or a cut's placement from an earlier run "
                    "of the same --work when its log ends with the placer's schedule line (a killed run's "
                    "placements are not redone; the lane model still scores them)")
    args, rest = ap.parse_known_args()
    args.lane_model = not args.placer_model
    if args.lane_model:
        import lane_fit
        if args.build:
            os.environ["LF_BUILD"] = args.build        # for the scoring processes (LANE_JOBS)
            lane_fit.BUILD = args.build
        print(f"choosing by the lane model, constants of the {lane_fit.BUILD} build path "
              f"(--placer-model for the placer's own figure)", flush=True)
    work = args.work or os.path.dirname(os.path.abspath(args.out))
    os.makedirs(work, exist_ok=True)
    rows = []
    t0 = time.perf_counter()
    for F in [int(x) for x in args.fills.split(",")]:
        A, cut = f"{args.base}{F}_A.npz", f"{args.base}{F}_cutoffs.npy"
        if not (os.path.exists(A) and os.path.exists(cut)):
            print(f"fill {F:4d}: no {A}, skipped", flush=True)
            continue
        out = os.path.join(work, f"autofill_F{F}.npz")
        log = os.path.join(work, f"autofill_F{F}.log")
        cmd = [sys.executable, "-u", os.path.join(_HERE, "dld_place.py"), "--file", A, "--cutoffs", cut, "--out", out] + rest
        cmd += lane_opts(args, rest, out)
        if args.reuse and placed_before(out, log):
            rc = 0
            print(f"fill {F:4d}: placement of an earlier run reused ({log})", flush=True)
        else:
            rc = run_retry([cmd], log, f"fill {F}")
        txt = open(log).read()
        m = re.search(r"matrix .*?: ([\d,]+) rows, ([\d,]+) edges, (\d+) levels", txt)
        b = re.search(r"BEST .*?model T ([\d,]+)", txt)
        w = re.search(r"wrote .*? \((\d+) rounds, spec (\S+); build with --chunk (\d+)", txt)
        ch = re.search(r"CHOICE: (\S+)", txt)
        if rc != 0 or not (m and w):
            print(f"fill {F:4d}: dld_place.py failed or found no schedule that fits (see {log})", flush=True)
            continue
        import numpy as np
        d = np.load(out)
        T, by = float(d["model_T"]), int(d["bytes_pe"])
        placed = ch is not None and ch.group(1) == "placement"
        if not placed and ch is not None:
            # the file then holds a reference schedule; its model time is on that reference's line of the log
            rm = re.search(r"ref " + re.escape(ch.group(1)) + r"\s+T\s+([\d,]+)", txt)
            if rm:
                T = float(rm.group(1).replace(",", ""))
        T_placer = T
        spec_ = w.group(2)
        if args.lane_model:
            T, T_placer, by, spec_ = lane_pick(A, cut, out, int(w.group(3)), rest, T_placer, by, spec_, f"fill {F}")
        rows.append(dict(F=F, rows=m.group(1), edges=m.group(2), levels=int(m.group(3)), rounds=int(w.group(1)),
                         spec=spec_, chunk=int(w.group(3)), T=T, bytes=by, out=out, placed=placed,
                         T_best=float(b.group(1).replace(",", "")) if b else T))
        print(f"fill {F:4d}: {m.group(1):>12s} rows {m.group(2):>13s} edges {int(m.group(3)):3d} levels -> "
              f"{spec_} at CHUNK {w.group(3)}, {by:,} bytes per PE, model {T:,.0f}"
              + (f" (lane model; the placer's {T_placer:,.0f})" if args.lane_model else "")
              + ("" if placed else "  (the tool kept a reference schedule: its placement is not ahead by the margin)")
              + f"  [{time.perf_counter() - t0:.0f}s]", flush=True)
    if not rows:
        print("no rung produced a schedule")
        return 1
    best = rows[0]
    for r in rows[1:]:
        if r["T"] < best["T"] * (1 - args.margin):
            best = r
    col = None
    if args.collapse_max > 0:
        # The collapse is tried on every rung that the margin rule calls a tie with the lowest one, not only on the
        # pick: what a rung gains from its collapse differs (chr21, CS-3: fills 64 and 128 model 1.1 %
        # apart as they are and 5 % apart collapsed; the pick-first order built the slower one, 52,031 against
        # 49,677). The final pick goes by the same margin rule over the rungs with their collapse.
        best, col = pick_with_collapse(rows, best, args.margin, lambda r: try_collapse(args, rest, work, r, t0))
    if col is not None:
        shutil.copyfile(col["out"], args.out)
        print(f"CHOICE: fill {best['F']} collapsed above level {col['cut']} ({col['rounds']} rounds, model "
              f"{col['T']:,.0f}; uncollapsed {best['T']:,.0f}); wrote {args.out}. Build from {col['pfx']}_A.npz "
              f"with --chunk {col['chunk']} and the outputs / right-hand side files of {args.base}{best['F']}")
        return 0
    shutil.copyfile(best["out"], args.out)
    print(f"CHOICE: fill {best['F']} ({best['rows']} rows, {best['rounds']} rounds, model {best['T']:,.0f}); "
          f"wrote {args.out}. Build from {args.base}{best['F']}_A.npz with --chunk {best['chunk']}")
    return 0


def pick_with_collapse(rows, best, margin, collapse):
    """rows: the rungs in ladder order (dicts with "T"); best: the margin rule's pick among them; collapse(row) ->
    a record with "T" or None. Every rung within the margin of the lowest (and the pick) gets its collapse; the
    result is the margin rule over those rungs at their better form. Returns (rung, its collapse record or None)."""
    low = min(r["T"] for r in rows)
    tied = [r for r in rows if r is best or r["T"] <= low / (1 - margin)]
    fin = []
    for r in tied:
        c = collapse(r)
        fin.append((c["T"] if c is not None else r["T"], r, c))
    pick = fin[0]
    for x in fin[1:]:
        if x[0] < pick[0] * (1 - margin):
            pick = x
    if len(fin) > 1:
        print("rungs tied within the margin, each with its collapse: "
              + "; ".join(f"fill {r['F']} {T:,.0f}" + ("" if c is None else f" (cut {c['cut']})") for T, r, c in fin)
              + f" -> fill {pick[1]['F']}", flush=True)
    return pick[1], pick[2]


def lane_T(A, cut, sched, chunk, rest):
    """lane_fit.py's model for a schedule file (the layout from the placer's options, default square:755)."""
    import lane_fit
    layout = rest[rest.index("--layout") + 1] if "--layout" in rest else "square:755"
    return lane_fit.predict(A, cut, sched, layout=layout, chunk=chunk)


def mem_available_gb():
    """MemAvailable of this host in GB (Linux), or None."""
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1]) / 1048576
    except OSError:
        pass
    return None


def run_retry(cmds, log, what, tries=6, wait=600):
    """Run the commands (argv lists) one after the other, all output to log; stop at the first that fails. A run that
    ended by a signal (rc < 0, 137, 143) or by host memory (MemoryError) is not a result about the matrix: wait and run
    them all again. On a shared host a memory guard or the OOM killer can end a placement (chr5 and chr6
    500k lost their collapse cut 10 that way, read as "no placement that fits"). With DLD_RETRY_AVAIL_GB set, a retry
    also waits (at most 2 h) until the host has that much memory available: another user's batch of model runs took
    ~80 GB within a minute, several times a night."""
    rc = 0
    need = float(os.environ.get("DLD_RETRY_AVAIL_GB", "0"))
    for k in range(tries):
        with open(log, "w") as f:
            for cmd in cmds:
                rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
                if rc != 0:
                    break
        killed = rc < 0 or rc in (137, 143) or "MemoryError" in open(log).read()
        if not killed:
            return rc
        if k + 1 < tries:
            print(f"{what}: ended by a signal or host memory (rc {rc}, try {k + 1} of {tries}): again in {wait} s"
                  + (f", once {need:.0f} GB are available" if need > 0 else ""), flush=True)
            time.sleep(wait)
            t0 = time.time()
            while need > 0 and time.time() - t0 < 7200:
                av = mem_available_gb()
                if av is None or av >= need:
                    break
                time.sleep(60)
    return rc


def placed_before(out, log):
    """--reuse: the placer finished this schedule in an earlier run (its .npz exists and the log has the placer's
    final 'wrote ... (N rounds, spec ...; build with --chunk C)' line; dld_collapse's own 'wrote' line does not count)."""
    if not (os.path.exists(out) and os.path.exists(log)):
        return False
    txt = open(log).read()
    return re.search(r"wrote .*? \((\d+) rounds, spec (\S+); build with --chunk (\d+)", txt) is not None \
        and re.search(r"CHOICE: (\S+)", txt) is not None


def lane_opts(args, rest, out):
    """Placer options of --lane-model: keep every window, and ask for the windows of --lane-lams."""
    if not args.lane_model:
        return []
    o = ["--keep-windows", out[:-4] + "_windows"]
    if "--lam" not in rest:
        o += ["--lam", args.lane_lams]
    return o


def lane_many(A, cut, files, chunk, rest):
    """lane_T for several schedule files; LANE_JOBS > 1 (environment) scores that many at a time, each in a process
    of its own (`lane_fit.py predict`; every one loads the matrix, so mind the memory)."""
    jobs = int(os.environ.get("LANE_JOBS", "1"))
    if jobs <= 1 or len(files) <= 1:
        return [lane_T(A, cut, f, chunk, rest) for f in files]
    layout = rest[rest.index("--layout") + 1] if "--layout" in rest else "square:755"
    out = [None] * len(files)
    for a in range(0, len(files), jobs):
        ps = [(k, subprocess.Popen([sys.executable, "-u", os.path.join(_HERE, "lane_fit.py"), "predict", A, cut, files[k],
                                    "--layout", layout, "--chunk", str(chunk)], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)) for k in range(a, min(a + jobs, len(files)))]
        for k, pr in ps:
            txt = pr.communicate()[0]
            m = re.search(r"LANE_MODEL_T \d+ exact (\S+)", txt)
            assert pr.returncode == 0 and m, f"lane_fit.py predict failed on {files[k]}:\n{txt[-2000:]}"
            out[k] = float(m.group(1))
    return out


def lane_pick(A, cut, out, chunk, rest, T_placer, by, spec, what):
    """The lane model's choice among the windows the placer evaluated: every kept window that fits at the piece size
    of the placer's choice (the full one) is scored; the lowest replaces the placer's schedule in `out`. The placer's
    own choice is scored by itself when it is not one of them (a reference schedule, or a smaller piece size).
    Returns (lane T, placer T, bytes, spec) of what `out` then holds."""
    import glob
    import numpy as np
    full = int(rest[rest.index("--chunk") + 1]) if "--chunk" in rest else 1024
    best, own = None, None
    d0 = np.load(out)
    pi0, rnd0 = d0["pi"], d0["rnd"]
    files = []
    for f in sorted(glob.glob(os.path.join(out[:-4] + "_windows", "place_l*.npz"))):
        dd = np.load(f)
        if "fit_chunk" in dd.files and int(dd["fit_chunk"]) == chunk and chunk == full:
            files.append(f)
    for f, T in zip(files, lane_many(A, cut, files, chunk, rest)):
        dd = np.load(f)
        same = np.array_equal(dd["pi"], pi0) and np.array_equal(dd["rnd"], rnd0)
        print(f"  {what}: window {float(dd['lam']):g}" + ("" if float(dd["fat"]) == 1.0 else f" fat x{float(dd['fat']):g}")
              + f": lane model {T:,.0f} (the placer's {float(dd['model_T']):,.0f}), {int(dd['bytes_pe']):,} bytes per PE"
              + ("  <- the placer's choice" if same else ""), flush=True)
        if same:
            own = T
        if best is None or T < best[0]:
            best = (T, float(dd["model_T"]), int(dd["bytes_pe"]), str(dd["spec"]), f, same)
    if own is None:
        own = lane_T(A, cut, out, chunk, rest)
    if best is None or best[5] or best[0] >= own:
        return own, T_placer, by, spec
    shutil.copyfile(best[4], out)
    return best[:4]


STUDY_LINE = re.compile(r"\s*(\d+)\s+\d+\s+[\d,]+\s+[\d,]+ ->\s+[\d,]+ \(\s*[\d.]+\)\s+[\d,]+ \(([\d.]+)\)\s+(\d+)")


def try_collapse(args, rest, work, best, t0):
    """Collapse cuts of the chosen rung: deepest admissible cut first, then shallower ones while they model better.
    Returns the chosen cut's record, or None when no cut beats the rung by --collapse-margin."""
    import numpy as np
    F = best["F"]
    A, cut = f"{args.base}{F}_A.npz", f"{args.base}{F}_cutoffs.npy"
    coll = os.path.join(_HERE, "dld_collapse.py")
    L = best["levels"]
    st = subprocess.run([sys.executable, "-u", coll, "--file", A, "--cutoffs", cut, "--study", "--min-cut",
                         str(max(2, L - 10))], capture_output=True, text=True)
    ok = []
    for ln in st.stdout.splitlines():
        m = STUDY_LINE.match(ln)            # cut, total nonzeros after / before, largest path count
        if m and float(m.group(2)) <= 1 + args.collapse_max and int(m.group(3)) == 1:
            ok.append(int(m.group(1)))
    if not ok:
        print(f"collapse: no cut of fill {F} stays binary within +{100 * args.collapse_max:.0f} % nonzeros", flush=True)
        return None
    bestc = None
    for c in sorted(ok):
        pfx = os.path.join(work, f"autofill_F{F}_c{c}")
        out, log = pfx + ".npz", pfx + ".log"
        if args.reuse and placed_before(out, log) and os.path.exists(pfx + "_A.npz"):
            rc = 0
            print(f"fill {F} collapse above level {c}: placement of an earlier run reused ({log})", flush=True)
        else:
            rc = run_retry([[sys.executable, "-u", coll, "--file", A, "--cutoffs", cut, "--cut", str(c), "--out", pfx],
                            [sys.executable, "-u", os.path.join(_HERE, "dld_place.py"), "--file", pfx + "_A.npz",
                             "--cutoffs", pfx + "_cutoffs.npy", "--out", out] + rest + lane_opts(args, rest, out)],
                           log, f"fill {F} collapse above level {c}")
        txt = open(log).read()
        w = re.search(r"wrote .*? \((\d+) rounds, spec (\S+); build with --chunk (\d+)", txt)
        ch = re.search(r"CHOICE: (\S+)", txt)
        if rc != 0 or not w or ch is None or ch.group(1) != "placement":
            print(f"fill {F} collapse above level {c}: no placement that fits (see {log})", flush=True)
            continue
        d = np.load(out)
        r = dict(cut=c, T=float(d["model_T"]), bytes=int(d["bytes_pe"]), rounds=int(w.group(1)), chunk=int(w.group(3)),
                 out=out, pfx=pfx)
        if args.lane_model:
            r["T"], _, r["bytes"], _ = lane_pick(pfx + "_A.npz", pfx + "_cutoffs.npy", out, r["chunk"], rest,
                                                 r["T"], r["bytes"], w.group(2), f"fill {F} collapse above {c}")
        print(f"fill {F} collapse above level {c:2d}: {r['rounds']} rounds, {r['bytes']:,} bytes per PE, model {r['T']:,.0f}"
              f"  [{time.perf_counter() - t0:.0f}s]", flush=True)
        if bestc is not None and r["T"] >= bestc["T"]:
            break                                   # a shallower cut is not better: stop
        bestc = r
    if bestc is None or bestc["T"] >= best["T"] * (1 - args.collapse_margin):
        print(f"collapse: no cut of fill {F} is {100 * args.collapse_margin:.0f} % below the uncollapsed rung "
              f"({best['T']:,.0f})", flush=True)
        return None
    return bestc


if __name__ == "__main__":
    sys.exit(main())
