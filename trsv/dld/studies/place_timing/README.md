# Host preprocessing cost of a new GRG (Perlmutter)

Wall time and peak memory of each host stage between a `.grg` file and the schedule `dld_autofill.py` picks.
Measurement only: the tools run unchanged. Results are below (the raw logs are not in this tree).

| file | what |
|---|---|
| `time_convert.sh <name> <grg> <ref prefix> [...]` | `grg_to_adj.py` + `grg_rhs.py` (pygrgl 2.12), each under `/usr/bin/time -v`, then `cmp_conv.py` checks the arrays equal the inputs |
| `time_place.sh <name> <prefix>` | `grg_reduce.py --fill 8,16,32,64,128`, then the default `dld_autofill.py --base --out` through `timed_autofill.py` |
| `timed_autofill.py` | runs `dld_autofill.main()` with `subprocess.call/run` and `lane_T` wrapped: one `STEP` line per placer run, collapse step and lane-model scoring |
| `cmp_conv.py <new> <ref>` | compares A (CSR arrays) and every array of `_meta.npz` / `_rhs.npz` |

Setup (Perlmutter; `PT_ROOT` = the work dir, `R` below):
- `R/tree` = `git archive <commit> trsv`.
- `R/in/` = the matrices (A, meta, rhs, .grg), md5-checked against the copies the builds used.
- The scripts here differ from those of the measured run only in where they sit (`timed_autofill.py` in `trsv/dld/`,
  `cmp_conv.py` in `R/`) and in reading the work dir from `PT_ROOT`.
- `R/venv_grg` = `python -m venv --system-site-packages` + `pip install pygrgl` (2.12), for `time_convert.sh` only.
- `module load python` (3.13.18, numpy 2.5.4, scipy 1.18.1), `sbatch -C cpu -q regular -N 1 --exclusive`.

```bash
export PT_ROOT=<work dir>; R=$PT_ROOT
cd $R && sbatch -t 03:00:00 -J pt-chr21 time_place.sh chr21 $R/in/chr21.merged.igd.final
sbatch -t 12:00:00 -J pt-chr1 time_place.sh chr1 $R/in/chr1.merged.igd.final
sbatch time_convert.sh chr21 $R/in/chr21.merged.igd.final.grg $R/in/chr21.merged.igd.final chr1 $R/in/chr1.merged.igd.final.grg $R/in/chr1.merged.igd.final
```

Units: `stages.txt` prints KB / 10⁶, `STEP` lines KB × 1024 / 10⁹; the results table uses the latter (10⁹ B).
Peak memory is the largest single process; each run's `load.txt` has the node's memory in use every 30 s.

## Results (Perlmutter CPU, one exclusive node: AMD EPYC 7763, 2 × 64 cores, 503 GB)

Python 3.13.18, numpy 2.5.4, scipy 1.18.1, pygrgl 2.12. Peak memory is the largest single process (10⁹ B). The
re-converted arrays equal the inputs on both chromosomes (`CONVERSION SAME AS INPUTS`). Input: the 400,000-haplotype
graphs.

| stage | chr21 s | chr21 peak GB | chr1 s | chr1 peak GB |
|---|---:|---:|---:|---:|
| `grg_to_adj.py` (pygrgl) | 38.1 | 2.6 | 170.1 | 9.7 |
| `grg_rhs.py` (verification reference only) | 2.7 | 0.8 | 12.2 | 4.2 |
| `grg_reduce.py --fill 8,16,32,64,128` | 418.3 | 13.0 | 1,926.5 | 56.1 |
| `dld_autofill.py` (default search) | 4,023.9 | 14.7 | 17,435.2 | 64.5 |
| **total** (`grg_to_adj` + `grg_reduce` + `dld_autofill`) | **4,480 (74.7 min)** | | **19,532 (5.43 h)** | |

Most of the autofill time is the placer on the five rungs: chr21 2,295 s, chr1 11,259 s. A known configuration skips
the search: reduce at one fill, collapse at one cut, place once.
