# Frozen kernels and models

`freeze.ok` is the record written at the freeze. Every final-kernel deliverable
(sealed 1M / 1000G tests, ablation ladder, operator and eigensolver rows, reproducibility) is predicted with these
constants and run on these kernels. Nothing here is fitted to a total: the twin's costs come from intra-PE intervals
of logged runs and microbenchmarks, the lane set from per-lane round ends.

With default flags the kernel sources in this tree build the frozen kernels' ELFs (table below); the one kernel option
beyond them is `--map2 1`, not adopted. The twin's code is that of its commit; only comments differ. The commits named
here and in record and file names (`eb31605`, `382af16`, `388c964`, `7027afe`) are commits of the development
repository, which is not published: they label the records, and the code they name is the code described here.

## Kernels (SDK 2.10)

| kernel | commit | how HEAD builds it |
|---|---|---|
| square solve (UP, DOWN alone) | `eb31605` (byte-offset `@map`) | default flags (`--map2 0`): chr21 and chr1 full-wafer builds, 244 of 244 ELFs equal in every loadable section |
| stored-once operator, PCA, Lanczos | `382af16` (all-reduce loops as DSD ops) | `--mirror ... --pca N`: simulator build `mp8tw`, 58 of 58 ELFs equal, results identical |

Not adopted, decided on the chip: two nonzeros per `@map` callback (`--map2 1`: chr21 -0.09 %, chr1 -0.65 %, rule
≥ 1 % on both).

## PE-level twin (`trsv/dld/twin`, code of commit `388c964`)

| file | what |
|---|---|
| `costs_pool.npz` | the cost pool of the byte-offset kernel (sha1 `fb2bcdda3760606976ddb7a6818b1fffd3c4c4f5`), refitted on byte-offset logs |
| `ev_log.txt` | 55.05: cost of a log event in a logged build (member PEs at round 0; `ev_cal2.txt`) |
| `mark_cost.txt` | 33.88: marker cost (`EVLOG_MARK_COST`) |
| `score_bo.txt` | the 16 no-log 400k builds: mean abs error 0.37 %, largest 1.60 % (`fN_chr11b`), mean +0.03 % |
| `elast_bo.txt` | the kernel sweep's rows (what-ifs; the pair rows were overruled by the chip A/B) |

```bash
EVLOG_MARK_COST=33.88 python3 twin.py <twin_tables.npz> --costs frozen/costs_pool.npz --offsets <start field .npy> \
    --nolog --set ev_log=55.05 --threads 8          # TWIN,...total= : the predicted median of 12 barrier'd solves
```

## Lane model (`trsv/dld/lane_fit.py`)

`consts_fit5.txt` = `lane_fit.py --build sdk210bo` (`CS3_SQUARE_210_BO`). `cmp16.txt`: the same 16 builds, mean abs
error 2.57 %, largest 5.62 %, low on 15 (dense placed builds at fill 128 are 5 % low).

```bash
python3 lane_fit.py predict <M>_A.npz <M>_cutoffs.npy filer:<build>/schedule.npz --chunk <CHUNK> --build sdk210bo \
    [--stagger 0,0 for an aligned start] [--trim 656]
```

Schedules are CHOSEN with the `sdk210` set (`dld_autofill.py --build sdk210`, placer `--consts sdk210`, `c_map`
18.08): redone with the frozen numbers they change the total by -0.11 % / +0.71 %.

## Bound

`bo_floors.json`: the floors of bound P calibrated on the byte-offset logs. Its keys name those logs with `$WORK`; the
floor values are the frozen ones (`freeze.ok` and the sealed files give the sha1 of the copy with full paths).
