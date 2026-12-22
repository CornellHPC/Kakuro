# Kakuro: Results on the CS-3

These are the CS-3 results of the final kernels, condensed. Each number names the committed file it comes from, so every number can be recomputed. The commands that produce each result are in [`REPRODUCE.md`](REPRODUCE.md).

Unless a full path is given, `first10/` stands for `trsv/dld/studies/first10/` and `studies/` for `trsv/dld/studies/`.

## Contents

- [Conventions](#conventions)
- [Inputs](#inputs)
- [1. Upward Solve (Kernel)](#1-upward-solve-kernel)
- [2. Complete Solves Across the Host Link](#2-complete-solves-across-the-host-link)
- [3. The PCA Operator G D Gᵀ](#3-the-pca-operator-g-d-gᵀ)
- [4. 30 Principal Components (Lanczos on the Wafer)](#4-30-principal-components-lanczos-on-the-wafer)
- [5. General Sparse Triangular Solves](#5-general-sparse-triangular-solves)
- [6. Performance Models](#6-performance-models)
- [7. Materialized SpMV and the Hypersparse Reference](#7-materialized-spmv-and-the-hypersparse-reference)
- [8. Host Preparation of a New Graph](#8-host-preparation-of-a-new-graph)

## Conventions

- **Hardware:** The Neocortex CS-3 (WSE-3) at PSC, a 755 × 755 PE grid, 16 `memcpy` channels.
- **Software:** The SDK is 2.10, with the appliance `cbcore` 2.10.0 or the SDK 2.10.1 container `cslc`. On one DLD build compared across the two, the loadable ELF sections were byte-identical.
- **Trials:** Every timing is over the **first ten trials** of its job.
  - Cycles are medians.
  - Complete-solve times are means, except in the prior-map and operator tables, which use medians.
  - The tables are `first10/*.tsv`, made by `t10_first10.py` from the committed trial blocks.
  - A solve or operator job ran 12 timed repetitions of each sequence (a queued sequence of 8 is 12 batches), and a PCA job 10 runs. The committed records hold every trial. The tables, like the paper, use the first ten trials of each job, so that every measurement has the same count. `trsv/dld/twin/diag/final/t10_stats.py` gives the statistics over all trials.
- **Cycles to Time:** Convert at **750 MHz** (the standard power profile). The drivers' `tsc_ms` field assumes 850 MHz, so recompute it from cycles.
- **Kernel Versions:** The final kernels are the square/fused/DOWN kernel and the PCA/Lanczos kernel. With default flags, the kernel sources in this tree build the same ELFs as the runs (`trsv/dld/twin/frozen/README.md`).
- **Start of a Solve:**
  - A single solve starts on the wafer, with a timed start that every PE meets (`--go-start 16384`).
  - The operator and PCA runs start on the host's launch.
- **Validation:** The driver of every solve checks every output against a float64 reference, and every result here passed. `trsv/grg_rhs.py --check` checks the GRG inputs and right-hand sides against pygrgl at every node.
  - Against pygrgl's own per-node values: the final square builds of chr21 400k, chr1 400k and 1000 Genomes chr1, relaunched with `--rhs` (b = Sᵀw from `grg_rhs.py`), every node, error relative to max(1, |reference|) (`RESULT_GRG`, `nodes_max_rel`). With w = ones every node is exact (integer sums below 2²⁴). With w ~ N(0, 1) (seed 7) the largest error is 1.632e-4 on chr21 (2,933,975 nodes), 3.133e-4 on chr1 (14,362,628) and 2.609e-5 on 1000 Genomes chr1 (4,348,718 nodes, 5,759,060 mutations): float32 accumulation along the solve, smaller with 6,404 haplotypes than with 400,000. These three jobs' logs are not in this tree.

## Inputs

| Graph | Haplotypes | Rows after reduction | Stored nonzeros | Rounds |
|---|---:|---:|---:|---:|
| Simulated chr21 (stdpopsim OutOfAfrica_4J17, msprime) | 400,000 | 2,933,975 | 158,200,755 | 10 |
| Simulated chr1 | 400,000 | 14,362,628 | 684,794,718 | 12 |
| Simulated chr1, operator and PCA builds (fill 64, cut 10) | 400,000 | 15,926,618 | 543,271,310 | 12 |
| Simulated chr1 | 1,000,000 | 20,158,656 | 965,585,372 | 13 |
| 1000 Genomes chr1 | 6,404 | 4,348,718 | 199,559,563 | 6 |

The cohort sets are the 22 simulated chromosomes at 1,000,000 haplotypes and all 22 1000 Genomes chromosomes. The sizes are taken from the build records (`artifact_path.json`) of the builds named below.

## 1. Upward Solve (Kernel)

**Files:** `first10/ablation__t10_ablgo_stats.tsv` and `first10/kgp_chr1__runs_2026-12-14__t10_kgsq_stats.tsv` (`bar` sequence, `cycles`). A second job of each build agrees within 0.1 %.

| Graph | Build | Cycles | Time at 750 MHz |
|---|---|---:|---:|
| chr21 400k | `abl21_go` | 44,130 | 0.059 ms |
| chr1 400k | `abl_chr1f_go` | 126,818 | 0.169 ms |
| 1000 Genomes chr1 | `kg_chr1_sq` | 46,316 | 0.062 ms |

### Ablation Ladder

**Files:** `first10/ladder_ten.tsv`, made by `first10/ladder_ten.py` from the jobs' records `studies/ablation/ladder_blocks.txt`.

Each rung adds one group of changes to the rung before it. Every rung was built with SDK 2.10, and they ran on the same day. The cycles are medians of ten solves, except `v1`: its driver records the cycles of one solve. Its 12 timed repetitions printed the same kernel time to the driver's precision (0.405 ms for chr21 and 0.781 ms for chr1, TSC at 850 MHz to three decimals, ±0.0005 ms = ±425 cycles).

| Rung | Adds | chr21 400k | chr1 400k |
|---|---|---:|---:|
| `v1` | 2D-cyclic block solve, one level per round, unreduced graph (kernel `trsv/`, CHUNK 2048) | 344,220 | 663,639 |
| `base` | Two-phase row reduce and pieces, cyclic classes, unreduced graph (chr21: 50 rounds) | 177,261 | 336,817 |
| `merge` | Stream merging, double buffering, auto zero (`--combine 1 --colbuf 2 --autozero 1`) | 159,932 | 307,690 |
| `pk` | Packed index tables (`--packnz 1`) | 159,039 | 305,915 |
| `bo` | Byte-offset `@map` | 158,672 | 305,122 |
| `fill` | Exact graph reduction, fill 128 | 83,383 | 159,125 |
| `coll` | Level collapse | 69,331 | 148,373 |
| `place` | Placement | 48,168 | 138,017 |
| `win` | Wider placement window (chr1 only) | n/a | 129,861 |
| `align` | Aligned start | 45,297 | 126,685 |
| `go` | Wafer start (`--go-start`), the final build | 44,124 | 126,781 |

`v1` is the first kernel (`trsv/`). The rungs from `base` to `pk` were built from the element-index kernel (`trsv/dld/ablation_element_index/`). The rest were built from the final kernel.

Overall, `v1` to `go` is 7.80× on chr21 and 5.23× on chr1, and `v1` to `base` is 1.94× and 1.97×.

### Level-Set Mapping (Prior Work, Mikado) Against Kakuro

**Files:** `first10/ablation__cmp_pg_stats.tsv`.

The prior mapping is the level-set mapping of Mikado ([preprint](https://doi.org/10.64898/2026.09.10.750583), [GitHub](https://github.com/CornellHPC/Mikado)). Both builds use the final kernel and SDK and start on the wafer. The two jobs of each pair were launched together.

| Graph | Prior map, cycles | Kakuro, cycles | Ratio | Complete solve, prior / Kakuro |
|---|---:|---:|---:|---:|
| chr21 400k | 154,867 | 44,154 | 3.5× | 4.11 / 4.05 ms |
| chr1 400k | 303,234 | 126,608 | 2.4× | 10.06 / 10.15 ms |
| 1000 Genomes chr1 | 121,458 | 46,299 | 2.6× | 5.56 / 5.62 ms |

On the other ten 400k chromosomes (chr2–chr11) Kakuro is 2.43–3.79× faster (`first10/ablation__prior_b_stats.tsv`).

## 2. Complete Solves Across the Host Link

The complete time runs from a host vector in the solver's row order to the host outputs in that order (field `complete_ms` of the `nbr1` / `nbr8` sequences). It includes host packing, H2D, the kernel, D2H and unpacking, but not the gather between the GRG's own node orders and the solver's: the complete single products in the GRG's own orders are the query jobs in `trsv/dld/studies/cmp_queries/`.

| Set | Kernel cycles (median per graph) | Complete, one at a time (mean) | Complete, 8 queued (per solve) |
|---|---:|---:|---:|
| chr21 400k UP | 44,130 | 2.37 ms | 1.72 ms |
| chr1 400k UP | 126,818 | 8.15 ms | 7.15 ms |
| 22 × 1M UP | 57,730 – 163,794 | 6.25 ms (3.33 – 11.23) | 4.98 ms |
| 22 × 1000 Genomes UP | 20,902 – 48,066 | 2.07 ms (1.29 – 3.25) | 1.65 ms |
| 22 × 1M DOWN | 65,584 – 178,396 | 7.31 ms (3.41 – 12.56) | 5.62 ms |
| 22 × 1000 Genomes DOWN | 23,190 – 47,957 | 2.61 ms (1.53 – 4.51) | 1.65 ms |

**Files:**

| Set | File |
|---|---|
| chr21 400k UP, chr1 400k UP | `first10/ablation__t10_ablgo_stats.tsv` |
| 22 × 1M UP | `first10/g500k__runs_2026-12-14__t10_g1sq_stats.tsv` |
| 22 × 1000 Genomes UP | `first10/kgp_chr1__runs_2026-12-14__t10_kgsq_stats.tsv` |
| 22 × 1M DOWN | `first10/g500k__runs_2026-12-15__dnp_g1dn_stats.tsv` |
| 22 × 1000 Genomes DOWN | `first10/kgp_chr1__runs_2026-12-15__dnp_kg_stats.tsv` |

Over the 44 UP graphs (1M and 1000 Genomes) the complete solve averages 4.16 ms one at a time and 3.31 ms queued. The kernel takes 0.094 ms on average. A single solve is therefore bound by the link.

**Link Model:** The model (`experiments/io_roofline/io_roofline.py`, `docs/io_roofline.md`) fits CS-3 transfers as transfer = A₁ + bytes / B, with A₁ = 0.262 ms and B = 8.88 GB/s at 16 channels.

## 3. The PCA Operator G D Gᵀ

**Files:** `first10/ablation__t10_op_stats_all.tsv` and `first10/mrhs__t10_mrhs_stats.tsv` (medians of ten).

Every row is on chr21 400k. *Sample order*: the vectors go in and come out in sample order, and the time includes packing and unpacking on the host. *Device layout*: the vectors stay in the device's layout between applications, and only the transfers and the launch are timed (`itr`: the start vector is packed before the timer; the last result is read back). The paper's operator figure has the three groups below without the two queued rows (`plr:8`, `btr:8`); those are in its appendix.

| Form | Build, mode | Vectors | Per application | Kernel cycles |
|---|---|---|---:|---:|
| Two solves, UP then DOWN, one at a time | `op21_up` + `op21_dn`, `nbr:1` | Sample order | 2.43 + 2.77 = 5.2 ms | 45,295 + 50,480 |
| Fused: one launch, both directions | `op21_fused`, `nbr:1` | Sample order | 1.33 ms | 105,892 |
| Graph stored once | `qT_c21mir_e2e`, `nbr:1` | Sample order | 1.22 ms | 92,806 |
| Stored once, 8 applications queued | `qT_c21mir_e2e`, `plr:8` | Sample order | 0.418 ms | |
| Batches of 4, 8 batches queued | `mr21_mb4`, `btr:8` | Sample order | 0.309 ms | |
| Stored once, one at a time | `qT_c21mir_e2e`, `opr:1` | Device layout | 0.787 ms | |
| 4 dependent applications per launch | `mr21_mb4`, `itr:4` | Device layout | 0.288 ms | |
| 16 per launch | `mr21_mb64`, `itr:16` | Device layout | 0.161 ms | |
| 64 per launch | `mr21_mb64`, `itr:64` | Device layout | 0.131 ms | |
| Kernel of one application (750 MHz) | `mr21_mb64`, `bar` | | 0.120 ms | 90,218 |

The modes are described in `trsv/dld/run_mirror.py`. On chr1 400k the stored-once operator takes 1.50 ms one at a time and 0.506 ms with 8 queued (both in sample order), against 271,413 kernel cycles (`qT_chr1r64mir_e2e`).

## 4. 30 Principal Components (Lanczos on the Wafer)

**Files:** `studies/pca_final/t10_pca_stats.tsv` (400k and 1000 Genomes) and `studies/pca_final/g1m_pca_stats.tsv` (1M).

Each run computes 30 components of C G D Gᵀ C, with D_kk = 1/[2 p_k (1 − p_k)] (standardized weights). The time runs from the start vector to 30 components in host memory.

| Graph | Build | Lanczos steps | Lanczos, mean of 10 | Power iteration, mean of 10 | Ratio |
|---|---|---:|---:|---:|---:|
| chr21 400k | `pc21_std` | 96 | 35.8 ms | 0.890 s | 25× |
| chr1 400k | `pc1_std` | 96 | 58.8 ms | 1.99 s | 34× |
| 1000 Genomes chr1 | `pkg1_std` | 256–288 | 98.4 ms | 1.71 s | 17× |
| chr1 1M | `p1m1_std` | 96 | 92.9 ms | | |

Of the 92.9 ms on chr1 1M, 28 ms forms the Ritz vectors.

- **Convergence:** The 550 Lanczos runs in the two tables all converged and passed their checks.
- **Accuracy:** Each run is checked in float64 against an ARPACK reference (`dld_pca.py ref`). The largest relative eigenvalue error at 400k is 2.8e-7.
- **Cohort at 1M:** Over the 22 chromosomes at 1M haplotypes, the per-chromosome medians range from 68 to 135 ms (overall median 96 ms).
- **Cohort Size Sweep:** The sweep over chr1 cohort sizes (100k–1M) is in `studies/cohort/results/`.

### Fixed-Start Runs for the GPU Comparison

The fixed-start runs (`pfs_*`, `--lanczos-seed 2024`) use the same start vector as the GPU baseline.

| Graph | Lanczos, fixed start |
|---|---:|
| chr21 400k | 36.7 ms |
| chr1 400k | 59.7 ms |
| 1000 Genomes chr1 | 93.3 ms |

The [GH200 reproduction scripts](experiments/gpu_baselines/gh200/) use the same fixed start. Run them as described in [REPRODUCE.md §10](REPRODUCE.md#10-gpu-and-cpu-baselines). Raw GPU runs are excluded. The A100 baselines are in [`experiments/gpu_baselines/RESULTS.md`](experiments/gpu_baselines/RESULTS.md).

## 5. General Sparse Triangular Solves

**Files:** `first10/general__runs_2026-12-14__t10_gn_stats.tsv` (median cycles).

These are IC(0) factors of five SuiteSparse matrices and the SuperLU factor of a 300 × 300 2D Laplacian. They run on the final square kernel with wafer start, and every output is checked against float64.

| Case | Build | Ordering, class map | Cycles |
|---|---|---|---:|
| parabolic_fem | `gn_pf_place` | natural, placement | 18,136 |
| apache2 | `gn_apa_mc` | multicolor, tail | 24,280 |
| ecology2 | `gn_eco_mc` | multicolor, tail | 25,701 |
| G3_circuit | `gn_g3_mc` | multicolor, tail | 27,021 |
| thermal2 | `gn_thm_mc` | multicolor, tail | 34,946 |
| parabolic_fem | `gn_pf_tail` | natural, tail | 36,633 |
| apache2 | `gn_apa_place` | natural, placement | 648,670 |
| thermal2 | `gn_thm_tail` | natural, tail | 1,283,116 |
| lap2d 300 × 300 | `gn_lap300g` | SuperLU, cyclic, 3,180 rounds | 2,767,610 |

## 6. Performance Models

**Files:** Per-graph table in `trsv/dld/studies/first10/model_errors_first10.tsv`.

The kernel cycles of the first launches `fN_*` (among them chr21b and chr11b, which have no rerun) are in `first10/fN_first10.tsv`, and those of the bounds table's aligned solves (`c21_al`, `c1_al`) in `first10/bounds_solves_first10.tsv`. `first10/usernode_first10.py fn|bounds` makes both from the jobs' records `first10/kernel_solves_blocks.txt`.

Each model is scored against the median of the first ten trials. The predictions for the 44 held-out graphs were committed before those graphs ran, in `trsv/dld/twin/pred/sealed_g1m_388c964.txt` (1M) and `sealed_kgp_388c964.txt` (1000 Genomes).

| Model | Error reported | 1M cohort (22) | 1000 Genomes (22) | 400k builds (14) |
|---|---|---:|---:|---:|
| PE-level (`trsv/dld/twin/`, constants frozen in `twin/frozen/`) | mean / max | 0.55 % / 1.16 % | 0.56 % / 1.45 % | 0.38 % / 1.60 % |
| Lane (`trsv/dld/lane_fit.py`) | signed mean / max | −7.0 % / 10.9 % | +3.5 % / 5.4 % | −2.5 % / 5.7 % |

Of the 14 builds at 400k, 4 are fit or diagnostic builds and 10 are unfitted.

- `trsv/dld/twin/diag/final/g1m_score.py` scores a set.
- `studies/g500k/runs_2026-12-15/first_g1dn_g1m_score.md` has the same scoring on twelve-trial medians (0.58 % mean).
- `studies/pca_final/g1m_pca_step_score.md` is the PCA-step version.

## 7. Materialized SpMV and the Hypersparse Reference

### Binary SpMV

**Files:** `cerebras/` and `testing/`, with the model in `testing/predict.py`. The codegen study and the two `RESULT` lines are in `experiments/sdk_map_codegen/README.md`.

The builds use byte-offset `@map` (`RCB = 1`, the default) and SDK 2.10.1. The local scatter-add costs 15 × max_nnz + 37 cycles on the CS-3.

| Configuration | max_nnz | Local cycles | Total cycles |
|---|---:|---:|---:|
| 8 × 8 grid | 856 | 12,877 | 13,415 |
| Full wafer, weak scaling (755 × 1170 PEs, 1.94 billion nonzeros) | 2,389 | 35,872 | **43,470** |

On the full wafer, the element-index kernel took 50,648 total cycles on the same SDK.

### Materialized Genotype Matrix

**Files:** `experiments/io_eval/results/cs3-product-timings.jsonl` (`branch: merged`).

These are complete Gv / Gᵀw products with the packed streaming kernel `spmv_stream2/` at 400k haplotypes. Each time is the median of three checked vectors.

| Chromosome | Product | Mode | CS-3 |
|---|---|---|---:|
| 21 | Gv | `trim-prefetch` | 69.82 s |
| 21 | Gᵀw | `trim-zstd-prefetch` | 67.20 s |
| 1 | Gv | `trim-native-prefetch` | 801.41 s |
| 1 | Gᵀw | `trim-native-prefetch` | 571.90 s |

Almost all of the time is reading, packing and uploading the matrix (chr1 Gv: 592 s pack/read, 198 s matrix H2D).

### Cerebras `spmv-hypersparse`

The comparison against Cerebras' `spmv-hypersparse` (SDK v1.4.0 example, WSE-3 port, Apache-2.0) on the same matrices is in `experiments/spmv_compare/`.

## 8. Host Preparation of a New Graph

**Files:** `trsv/dld/studies/place_timing/README.md`.

The measurements are from one exclusive Perlmutter CPU node, on the 400k graphs.

| Graph | `grg_to_adj.py` | Full configuration search (reduce + autofill) | Total | Peak memory |
|---|---:|---:|---:|---:|
| chr21 | 38 s | 4,442 s | 74.7 min | 14.7 GB |
| chr1 | 170 s | 19,362 s | 5.43 h | 64.5 GB |

A known configuration needs only one reduction, one collapse and one placement.
