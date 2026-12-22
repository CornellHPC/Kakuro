# Run lists of the lane model fit (CS-3)

These runs fit `CS3_SQUARE`, the `sdk14` set of `lane_fit.py` (SDK 1.4.0 builds). The SDK 2.10 sets (`sdk210`, and
`sdk210bo` for the final kernel: `trsv/dld/twin/frozen/consts_fit5.txt`) are described where `lane_fit.py` defines them.

`lane_fit.py` reads these. Paths are those of the CS-3 runs (`$WORK/...`, `$LOGS/...`) with `$DATA`
= the matrices and `$SCHED` = the schedules; a run with a "log" has the per-lane dump (`ROUNDS_ROOT`), a run with
"hw" only its total. The apply rule is the default (`LF_APPLY=round`), the total includes the finish term.

| file | what | command |
|---|---|---|
| `square_fit.json` | the square constants (`CS3_SQUARE`): per-lane fields of four placements + the totals of the two chunk-256 runs in the fit; every other per-lane run (square and auxiliary) and the other piece-size totals as a check | `lane_fit.py fit square_fit.json 97.0115 3.0768 607.3873 4.2211 783.3506 0 1.1995 --free 0,1,2,3,4,6` gives `FIT,43.6449,3.1799,511.3539,4.2440,832.9403,0,1.1987` |
| `per_lane_all.json` | the constants on every run with a per-lane dump: 8 square runs and 8 auxiliary runs that were in no fit (the auxiliary rule is derived from the square's constants: nothing is fitted on them) | `lane_fit.py check per_lane_all.json 43.6449 3.1799 511.3539 4.2440 832.9403 0 1.1987` |
| `square_check_all.json` | the constants on the totals of 31 runs that were in no fit (mean error 1.7 %, largest 3.0 %) | `lane_fit.py check square_check_all.json 43.6449 3.1799 511.3539 4.2440 832.9403 0 1.1987` |
| `predictions.json` | the runs predicted before they ran with the set 97.0115 3.0768 607.3873 4.2211 783.3506 0 1.1995 (no finish term; "hw" holds the one-rate model's figure) | |
