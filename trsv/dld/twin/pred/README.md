# Twin predictions, written before the chip runs

`PRED,` lines as the twin printed them (twin `--nolog` unless `log=1`; `tree=` is the twin's
commit; `set=` the constants changed from the defaults). A file is committed and pushed before the build it names
is launched; the chip's results of the final-kernel files are in `RESULTS.md` and the studies' `stats.tsv` files
(`dev_predictions.txt` and `sealed_go_7027afe.txt` predate the freeze). The commit names in file names and in `tree=`
label commits of the development repository, which is not published (`../frozen/README.md`).

- `dev_predictions.txt`: chr6 / chr7 (with and without the event log), used to choose between rate variants
  (dA defaults, dC `use_cls=1`; on chr6 also m1 `multi=1` and m4 `multi=1 use_cls=2 bc_free=40 ks_bp=0.74`). Not a validation.
- `sealed_go_7027afe.txt`: ten held-out `go` builds (chr2, chr3, chr4, chr5, chr8, chr9, chr10, chr11, chr11b,
  chr21b), the twin before the freeze, pooled costs, one variant.
- `sealed_kgp_388c964.txt`: 1000 Genomes builds (`kg_chrN_sq`, 22 genomes of 6,404 haplotypes), the final
  square kernel, frozen models (`../frozen/`): `PRED` = twin, `PRED_LANE` = lane model (fit5 = `--build sdk210bo`),
  `PRED_FP` = the constants' fingerprint. Appended in tranches as builds finish; every tranche is
  committed and pushed before the launch list names its builds, and a committed line never changes.
  `unseen=`: paths the 400k pool has no cost for.
- `sealed_abl_388c964.txt`: the ablation ladder's model columns,
  written before any ladder launch. `ABL_PRED,<rung>,<model>,<cycles>,<bound P>,<note>`; `ABL_FP` = the constants.
  Byte-offset rungs: lane model with the frozen set (fit5 = `lane_fit.py --build sdk210bo`), P from the floors
  calibrated on the byte-offset logs (`../frozen/bo_floors.json`). Element-index rungs (base, merge, pk: the older
  tree): lane set `sdk210`, floors `cs3`. So the pk -> bo step changes the constant set AND the floor set: the model
  column does not attribute that step (it says bo slower than pk on chr1, 327,526 against 324,307, and P rises on
  both genomes); the ladder reports the MEASURED delta there (apply-cost changes by chip A/B).
  The lane model has no term for merge, pk or the go start (equal predictions), and no form for DOWN, fused or
  stored-once rungs (`no lane form`). v1: `predict_trsv.py`.
- `sealed_g1m_388c964.txt`: the 1M sealed test (`g1_chrN_sq`, 22 genomes of 500k samples = 1M haplotypes), the final
  square kernel, frozen models, same line formats and tranche rule as the 1000G file. The two models disagree here by 1.0-11.9 %
  (median 7.3 %, twin above the lane model on all 22), against -1.4 to +5.9 % on the 16 400k builds: recorded before any 1M launch.
- `sealed_gen_eb31605.txt` / `sealed_gen_eb31605_b.txt`: the nine general-factor wafer cases (`studies/general/gen_pred.py`): lane model (sdk210bo, fitted on binary kernels: an extrapolation for valued factors) and bound P.
  `sealed_gen_eb31605_c.txt` = `_b` + `gn_lap300g` (lap2d rebuilt with `--go-start 65535`; the same prediction, copied after the first run was known: see its header).
  The first file takes the host launch's stagger; the builds start aligned (`--go-start` / `--align`), so `_b` (`lane_pred.py --stagger 0,0`, before any `gn_*` job ran) is the one the jobs are scored against; the first file's totals are its `lane_hostlaunch` field.
- `sealed_pca_g1m_382af16_<batch>.txt`: single-step predictions of the 1M stored-once builds (`g1_chrN_mir`, the frozen
  PCA / Lanczos kernel; the step model with `pca_step_fit_382af16.json` and the
  second-sample term of `pca_smp_fit_382af16.json`): E[step] = cycles a `pca:30` / `lz:8` / `lz:64` / `lz:120`
  launch adds to the operator launch of the same build. Sealed in batches as the builds finish (each batch committed
  before its jobs are launched; the launch list names the builds): `_a` = chr11 (CHUNK 768),
  chr21 (CHUNK 1024).
  `_b` = the 20 other builds, sealed AHEAD of the builds: the step model gives one number
  per step for every build with two samples per PE (it has no term in the matrix; `_a`'s two builds differ in
  nothing), so the lines are `_a`'s with `max_x=2` as the condition (`try=ahead`, `npc=build`). A build is launched
  under this seal only if its `artifact_path.json` has MAX_X = 2 (the launch loop checks; another
  value is logged and not launched). The loop launches each build's two jobs when the build finishes.
- `sealed_cohort_<batch>.txt`: the chr1 haplotype sweep (the sweep's prediction step, copied
  verbatim): `PRED_LANE,coh<k>k_sq` = the lane model's total of the square (frozen sdk210bo
  constants, the build's own schedule) and `PRED_STEP,coh<k>k_mir` = the single-step terms of the stored-once build
  (400k terms + the second-sample term by MAX_X, as `sealed_pca_g1m`). Committed before any cohort launch;
  the launch list then names the builds and the e2e jobs (`coh<k>k_mir_e2e`, and `g1_chr1f_mir_e2e` for the 1M
  point, whose square and steps are sealed in the g1m files). `_a` = 700k (CHUNK 1024 square,
  stored once at CHUNK 768, MAX_X 2); `_b` = 100k and 400k (CHUNK 1024 squares, lane
  54,488 / 80,784 cycles; stored once on their own schedules, MAX_X 1, so the step terms are the 400k terms);
  `_c` = 200k (CHUNK 1024 square, lane 57,134 cycles; stored once, MAX_X 1), committed before its launch.
