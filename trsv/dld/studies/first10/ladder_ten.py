"""Ten-solve statistics of the ablation ladder rungs.

Default: reads the committed job records `../ablation/ladder_blocks.txt` (each rung's per-solve kernel cycles,
as its driver log printed them: "on-chip solve (TSC max, cycles)=[...]", max over PEs per solve).
--npz: reads each job's saved solve times instead (usernode: $WORK/final/abl/hw/dld_S755_<job>/dld_times.npz,
'solves' = max over PEs per solve); both give the same table.
The statistics use the first ten solves of each job, the paper's rule for every measurement.
The 2D-cyclic rung (`_v1`, kernel trsv/) has the cycles of one solve (RESULT cycles_max): n = 1.
Usage: python3 ladder_ten.py [--npz] > ladder_ten.tsv
"""
import os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BLOCKS = os.path.join(HERE, "..", "ablation", "ladder_blocks.txt")
HW = os.path.join(os.environ.get("WORK", os.path.expanduser("~/kakuro/work")), "final/abl/hw")
RUNGS = {21: ("abl21", "v1 base merge pk bo fill coll place align go"),
         1: ("abl_chr1f", "v1 base merge pk bo fill coll place win align go")}


def blocks(path):
    out, cur = {}, None
    for ln in open(path):
        m = re.match(r"^== (\S+) \(result\)", ln)
        if m:
            cur = out.setdefault(m.group(1), [])
        elif cur is not None:
            cur.append(ln.rstrip("\n"))
    return out


use_npz = "--npz" in sys.argv[1:]
blk = None if use_npz else blocks(BLOCKS)
src = ("$WORK/final/abl/hw/dld_S755_<job>/dld_times.npz on the usernode" if use_npz
       else "trsv/dld/studies/ablation/ladder_blocks.txt")
print(f"# ladder_ten.tsv: ten-solve statistics (the first ten solves) per ablation rung, from {src} "
      "(runs 2026-12-14); v1 = one solve (n = 1)")
print("\t".join("job chrom step n n_warm median_warm min_warm max_warm mean_warm sd_warm".split()))
for chrom, (prefix, steps) in RUNGS.items():
    for step in steps.split():
        job = f"{prefix}_{step}"
        if step == "v1":
            if use_npz:
                continue
            res = [l for l in blk[job] if l.startswith("RESULT,")]
            c = int(re.search(r"cycles_max=(\d+)", res[-1]).group(1))
            print("\t".join(map(str, [job, chrom, step, 1, 1, float(c), c, c, float(c), "nan"])))
            continue
        if use_npz:
            s = np.asarray(np.load(f"{HW}/dld_S755_{job}/dld_times.npz")["solves"]).astype(float)
            if s.ndim > 1:
                s = s.max(axis=tuple(range(1, s.ndim)))
        else:
            ls = [l for l in blk[job] if "on-chip solve (TSC max, cycles)=[" in l]
            if len(ls) != 1:
                sys.exit(f"{job}: {len(ls)} per-solve lines")
            s = np.array([float(v) for v in ls[0].split("cycles)=[")[1].split("]")[0].split(",")])
        if len(s) != 12:
            sys.exit(f"{job}: {len(s)} solves, expected 12")
        w = s[:10]
        print("\t".join(map(str, [job, chrom, step, len(s), len(w), np.median(w), int(w.min()), int(w.max()),
                                  round(float(w.mean()), 1), round(float(w.std(ddof=1)), 1)])))
