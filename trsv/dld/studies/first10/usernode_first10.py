"""First-ten-solve kernel cycles of jobs whose trial blocks t10_first10.py does not read (numpy needed).

  fn      first launches fN_*: chr21b and chr11b in the model figure and table, fN_c21 / fN_c1 for the lane
          model's sixteen.
  bounds  the aligned host-start solves of the bounds table (jobs c21_al / c1_al).
Default: the per-solve on-chip cycles in the committed job records `kernel_solves_blocks.txt` (verbatim driver log
lines, "on-chip solve (TSC max, cycles)=[...]", max over PEs per solve).
--usernode: the original sources instead (fn: $WORK/final/hw/dld_S755_<job>/dld_times.npz, 'solves'; bounds: the
two driver logs in $LOGS); both give the same statistics.
Every statistic over the first ten solves. Usage: python3 usernode_first10.py fn|bounds [--usernode] > <tsv>
"""
import glob, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLVES = re.compile(r"on-chip solve \(TSC max, cycles\)=\[([^\]]*)\]")
BOUNDS = (("c21_al", "offq_dld_S755_c21_al_20261201_193613.log"),
          ("c1_al", "offq_dld_S755_c1_al_20261201_194125.log"))


def row(job, s, src):
    w = np.asarray(s, float)[:10]
    if len(w) != 10:
        sys.exit(f"{job}: {len(s)} solves")
    return "\t".join(map(str, [job, len(s), len(w), np.median(w), int(w.min()), int(w.max()),
                               round(float(w.mean()), 1), round(float(w.std(ddof=1)), 1), src]))


def blocks():
    """job -> (source log named in the header, per-solve cycles)."""
    out, job = {}, None
    for ln in open(os.path.join(HERE, "kernel_solves_blocks.txt")):
        m = re.match(r"^== (\S+) \(result\) (\S+)", ln)
        if m:
            job, src = m.group(1), m.group(2)
            continue
        f = SOLVES.search(ln)
        if f and job:
            if job in out:
                sys.exit(f"{job}: two solve lists")
            out[job] = (src, [float(x) for x in f.group(1).split(",")])
    return out


print("\t".join("job n n_warm median_warm min_warm max_warm mean_warm sd_warm source".split()))
mode = sys.argv[1]
usernode = "--usernode" in sys.argv[2:]
blk = None if usernode else blocks()
if mode == "fn":
    if usernode:
        H = os.path.join(os.environ.get("WORK", os.path.expanduser("~/kakuro/work")), "final/hw")
        for d in sorted(glob.glob(f"{H}/dld_S755_fN_*")):
            s = np.asarray(np.load(f"{d}/dld_times.npz")["solves"]).astype(float)
            if s.ndim > 1:
                s = s.max(axis=tuple(range(1, s.ndim)))
            print(row(os.path.basename(d)[len("dld_S755_"):], s, "$WORK/final/hw/" + os.path.basename(d)))
    else:
        for job in sorted(j for j in blk if j.startswith("fN_")):
            print(row(job, blk[job][1], blk[job][0]))
elif mode == "bounds":
    for job, log in BOUNDS:
        if usernode:
            text = open(os.path.join(os.environ.get("LOGS", os.path.expanduser("~/kakuro/logs")), log),
                        errors="replace").read()
            found = SOLVES.findall(text)
            if len(found) != 1:
                sys.exit(f"{log}: {len(found)} solve lists")
            print(row(job, [float(x) for x in found[0].split(",")], "$LOGS/" + log))
        else:
            if blk[job][0] != "$LOGS/" + log:
                sys.exit(f"{job}: record from {blk[job][0]}, expected {log}")
            print(row(job, blk[job][1], blk[job][0]))
else:
    sys.exit("usage: usernode_first10.py fn|bounds [--usernode]")
