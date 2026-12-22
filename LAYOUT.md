# Repository Layout

A map of every directory in this tree: what it holds, which part of the work it serves, and where its own README
is. File counts are of tracked files (1,007 in all; 354 of them are the build records in
`experiments/matched_inputs/runs/builds/`). [`README.md`](README.md) is the overview,
[`RESULTS.md`](RESULTS.md) has the numbers, and [`REPRODUCE.md`](REPRODUCE.md) has the commands.

## Top Level

| Path | Files | What |
|---|---:|---|
| `README.md`, `RESULTS.md`, `REPRODUCE.md`, `LAYOUT.md` | 4 | Overview, CS-3 results (each number names its file), commands, this map |
| `LICENSE`, `requirements.txt`, `.gitignore` | 3 | MIT license, Python dependencies, ignored data patterns |
| `trsv/` | 411 | **Everything on the triangular solve**: the solver of the paper (`trsv/dld/`), the first 2D-cyclic solver, GRG conversion, SDK helpers, microbenchmarks |
| `cerebras/`, `testing/` | 2 + 44 | Binary SpMV y = A·x: the CSL kernel (`cerebras/`) and its host pipeline, drivers and sweeps (`testing/`, [README](testing/README.md)) |
| `spmv_stream/`, `spmv_stream2/` | 3 + 3 | SpMV with x streamed in and y out (the second with packed A), for matrices larger than the wafer's memory |
| `experiments/` | 171 | Comparisons and baselines outside the solver: see below |
| `docs/` | 7 | `design/` (the solver's final design and the proofs the code uses: see below) and the host-link write-ups `io_optimization.md` (every I/O layout measured on the CS-3) and `io_roofline.md` (link model and roofline) |

`trsv/` holds the whole solver stack. The solver of
the paper is `trsv/dld/` ("diagonal-rooted line dataflow").

## `trsv/` (415)

| Path | Files | What |
|---|---:|---|
| `trsv/*.py`, `*.sh`, `*.csl` (root) | 24 | The **v1 2D-cyclic solver** (`layout.csl`, `pe_program.csl`, `compile_trsv.py`, `run_trsv_test.py`, `predict_trsv.py`, `test_host.py`; [README](trsv/README.md)) and the **shared tools**: `fetch_grgs.sh` (download of the simulated-cohort GRGs), `grg_to_adj.py` (.grg → level-ordered adjacency), `grg_rhs.py` (real right-hand sides + pygrgl reference), `grg_reduce.py` (exact reduction ladder), `grg_export.py` (genotype matrix as CSR), `sdk_compile.py` (one compile call for every kernel), `launch_wd.sh` (launch watchdog), `product_output.py` |
| `trsv/dld/` (root) | 59 | **The solver** ([README](trsv/dld/README.md)): CSL kernel (`layout*.csl`, `pe_program*.csl`), planner (`dld_plan.py`, `dld_matrix.py`), build search (`dld_autofill.py`, `dld_place.py`, `down_place.py`, `dld_collapse.py`, `fused_gate.py`), build (`compile_dld.py`), launch (`launch_dld.py`, `hw_io.sh`, `hw_pca.sh`), drivers (`run_dld_test.py` solve, `run_mirror.py` operator, `run_pca.py` PCA / Lanczos), host I/O (`dld_io.py`, `io_native.c`, `io_model.py`), PCA host side (`dld_pca.py`, `dld_mirror.py`), counts (`mut_counts.py`), models (`lane_fit.py`, `bound_study.py`, `sched_study.py`, `model_refit.py`), profiling (`prof_cp.py`, `prof_dld.py`, `root_cmp.py`), host tests (`test_*_host.py`), simulator checks (`sim_*.sh`) |
| `trsv/dld/ablation_element_index/` | 9 | The element-index kernel of the ablation rungs `base`, `merge` and `pk` ([README](trsv/dld/ablation_element_index/README.md)) |
| `trsv/dld/lane_fit_runs/` | 6 | Run lists and fits of the lane model ([README](trsv/dld/lane_fit_runs/README.md)) |
| `trsv/dld/twin/` | 81 | The **PE-level twin** (a cycle model of every PE: `twin.py`, `twin_sim.c`, `twin_logic.h`, `twin_replay.*`, `start_model.py`) and its records |
| `trsv/dld/twin/frozen/` | 11 | The final kernels and model constants: their commits and how this tree builds them ([README](trsv/dld/twin/frozen/README.md)) |
| `trsv/dld/twin/pred/` | 21 | Model predictions committed before each chip run ([README](trsv/dld/twin/pred/README.md)) |
| `trsv/dld/twin/stats/` | 18 | Graph-statistics model of the cycle count and its fits |
| `trsv/dld/twin/pca/` | 6 | Step model of the PCA / Lanczos launches |
| `trsv/dld/twin/diag/final/` | 9 | Collectors and tables of the final campaign (`t10_stats.py`, `abl_collect.py`, `pca_collect.py`, …) |
| `trsv/dld/twin_mir/` | 28 | The twin for the stored-once operator (UP, then DOWN on UP's tables) ([README](trsv/dld/twin_mir/README.md)) |
| `trsv/dld/studies/` | 157 | **Result records of the final campaign** (below) |
| `trsv/sdk_tools/` | 11 | Local `cslc` builds, packaging an artifact for a CS-3 job, off-queue builds, the SDK 1.4.0 container on Perlmutter ([README](trsv/sdk_tools/README.md)) |
| `trsv/hopbench/`, `opbench/`, `iobench/`, `abbench/`, `streambench/` | 8, 7, 7, 6, 12 | Microbenchmarks: one fabric hop, the solver's DSD operations, raw memcpy, memcpy of the real tables, the host link (copy, streams, the direct link `streambench/dl/`) |

### `trsv/dld/studies/` (157): where the RESULTS.md numbers come from

| Path | What |
|---|---|
| `first10/` | **The statistics of record**: the first 10 trials of every job, one TSV per study (`<study>__<runs dir>__<name>_stats.tsv`). RESULTS.md cites these. `ladder_ten.py` and `usernode_first10.py` make the ladder, first-launch and bounds tables from job records (`../ablation/ladder_blocks.txt`, `kernel_solves_blocks.txt`) |
| `ablation/` | The ablation ladder (one optimization at a time; `ladder_blocks.txt`: every rung's job records), the operator ladder, the prior-map pairs |
| `kgp_chr1/` | 1000 Genomes: 22 chromosomes, UP and DOWN ([README](trsv/dld/studies/kgp_chr1/README.md)) |
| `g500k/` | The 22 × 1M-haplotype graphs, UP and DOWN |
| `cohort/` | chr1 at 100k–1M haplotypes |
| `general/` | General sparse triangular factors (SuiteSparse IC(0), lap2d): prep, wafer runs, and the CPU / GPU baselines (`base_pm.py`, `cpu.py`) |
| `pca_final/`, `pca_alloc/`, `mixed_precision/`, `mrhs/` | PCA / Lanczos runs, the same build over several jobs (allocations), f32 numerics against float64, several right-hand sides |
| `cmp_queries/` | Complete single products in the GRG's own orders (the compared query jobs) |
| `place_timing/` | Host preprocessing time and memory of a new graph ([README](trsv/dld/studies/place_timing/README.md)) |
| `sdk210_ab/` | The placer's two constant sets on the chip ([README](trsv/dld/studies/sdk210_ab/README.md)) |
| `reproducibility/` | RESULT lines of the final checks run from the main tree's own checkout |
| `*.py` (root) | Small studies: `fused_overlap.py`, `half_lanes.py`, `lane_rounds.py`, `mk_refit_runs_210.py` |

In a study directory, `*_blocks.txt` / `*_result_lines.txt` are the RESULT lines of the jobs, verbatim, and
`*_stats.tsv` / `*_stats.md` the statistics over their trials (made by `twin/diag/final/t10_stats.py`; the query
tables `cmp_q_stats`, `dnp400_q_stats` and `dnp_kg_q_stats` by a script not in this tree, from the same blocks;
`first10/` by `studies/first10/t10_first10.py`).

## `experiments/` (526)

| Path | Files | What |
|---|---:|---|
| `spmv_compare/` | 26 | Our SpMV against Cerebras' `spmv-hypersparse` on the same matrix; `hypersparse_wse3/` is their kernel ported to WSE-3 (Apache-2.0, [PORT.md](experiments/spmv_compare/hypersparse_wse3/PORT.md); [README](experiments/spmv_compare/README.md)) |
| `io_eval/` | 75 | Complete products on materialized genotype matrices, the query and PCA CPU baselines (`benchmark_grg_query_cpu.py`, `benchmark_pca_cpu.py`), and checks of every stage of that path |
| `gpu_baselines/` | 22 | **GPU baselines** with Mikado's operator, results in [RESULTS.md](experiments/gpu_baselines/RESULTS.md). `a100/` (Perlmutter A100): our Lanczos and power iteration, four GPUs, Mikado's own PCA, single products, operator checks, energy. `gh200/` (DeltaAI): Mikado's graph products with the matched Lanczos driver (PCA to convergence and fixed 96 steps, single products host to host and device-resident, FP32 / FP64 precision controls), one Slurm job per graph (`deltaai.sh`; its results are not in this tree); REPRODUCE §10 |
| `io_roofline/` | 1 | `io_roofline.py`: the host-link model, tables and figures of `docs/io_roofline.md` |
| `matched_inputs/` | 386 | The identical inputs (graph, weights, start vector, query vectors) of the wafer, GPU and CPU runs, with digests (and those of every CS-3 run's inputs) ([README](experiments/matched_inputs/README.md)) |
| `sdk_map_codegen/` | 16 | Why SDK 1.4.0 and 2.10 compile the `@map` scatter to different cycle counts ([README](experiments/sdk_map_codegen/README.md)) |

## `docs/design/` (5): the final design

The solver as the frozen kernel and the default tools implement it, and the proofs the code and tests use (code
comments cite these files by section, theorem and proposition number; `test_place_host.py` and `test_lane_host.py`
check the claims numerically).

| File | What |
|---|---|
| `solver.md` | The DLD solver: the layout lemma, prescaling, data per PE, rounds and pieces, the two-phase row reduce, the column multicast, deadlock freedom |
| `placement.md` | How `dld_place.py` places rows on PEs: the problem, what is proved, the algorithm |
| `placement_proofs.md` | Statements and proofs used by the placement, the lane model and their tests |
| `schedule.md` | The host-side schedule: the start, the reduction ladder and the collapse, the lane model and its constants, memory, the defaults of `compile_dld.py` and `dld_autofill.py` |
| `latency_bounds.md` | Lower bounds of a solve, the stored-once operator, a power step and a Lanczos step (`bound_study.py`) |

## GPU and CPU Code

- `experiments/gpu_baselines/gh200/`: the GH200 (DeltaAI) PCA and single-product baselines of the paper's comparison,
  checked against the same start vector and query digests as the CS-3 runs.
- `experiments/gpu_baselines/a100/`: the GPU (A100, CuPy + Mikado's cuSPARSE operator) Lanczos, power iteration and
  checks; results in `experiments/gpu_baselines/RESULTS.md`.
- `trsv/dld/studies/general/`: cuSPARSE SpSM, CuPy, and serial / level-scheduled C solves of the general factors.
- `experiments/io_eval/`: CPU query and PCA benchmarks (pygrgl).
- Not in this tree: the raw GH200 run outputs, and the Perlmutter job scripts of the A100 / EPYC runs.

## Not in This Tree

- Input data (`.grg` files and everything made from them): see README "Input Data" and REPRODUCE §1.
- Raw CS-3 job logs, GPU job records and the campaign launch scripts: the RESULT lines and statistics that the
  results use are in `trsv/dld/studies/`; REPRODUCE.md has the commands with the paths left to you.
- Paper text.
