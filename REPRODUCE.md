# Kakuro: Reproducing the Experiments

This file gives the commands that produce each result in [`RESULTS.md`](RESULTS.md). The flags are copied from the scripts that built and launched the CS-3 runs of record (SDK 2.10). Every path here is a variable you set.

The commands are a transcription and have not been re-executed in this form. For a result that depends on an exact flag, compare against the build record that every build writes (`artifact_path.json`, holding the matrix, plan, kernel parameters and `cslc` arguments).

## Contents

- [0. Requirements](#0-requirements)
- [1. Inputs](#1-inputs)
- [2. From a GRG to a Build (Every Graph)](#2-from-a-grg-to-a-build-every-graph)
- [3. Upward Solve Gᵀw (Kernel and Complete Solve)](#3-upward-solve-gᵀw-kernel-and-complete-solve)
- [4. Downward Solve Gv](#4-downward-solve-gv)
- [5. The PCA Operator G D Gᵀ](#5-the-pca-operator-g-d-gᵀ)
- [6. 30 Principal Components (Lanczos on the Wafer)](#6-30-principal-components-lanczos-on-the-wafer)
- [7. General Sparse Triangular Solves](#7-general-sparse-triangular-solves)
- [8. SpMV](#8-spmv)
- [9. Models and Bounds](#9-models-and-bounds)
- [10. GPU and CPU Baselines](#10-gpu-and-cpu-baselines)

## 0. Requirements

| Need | Used For |
|---|---|
| Python 3.11+, numpy, scipy (`requirements.txt`) | Everything on the host: conversion, planning, models, host tests |
| zstandard (Python) | Only the materialized products' `trim-zstd-prefetch` mode and `experiments/io_eval/test_archive_comparison.py` |
| pygrgl (the GRGL Python package) | Reading `.grg` files (`trsv/grg_to_adj.py`, `trsv/grg_rhs.py`, `experiments/matched_inputs/`) |
| matplotlib | Figures only: `experiments/io_roofline/io_roofline.py`, `testing/plot_scaling.py` |
| The GPU and CPU baselines' own stacks (CuPy, PyTorch, Mikado) | §10: the GH200 environment there, the A100 one in `experiments/gpu_baselines/RESULTS.md` |
| Cerebras SDK 2.10 | Building and running CSL |
| A CS-3 (appliance mode, `cerebras_appliance` / `cerebras_sdk` 2.10.0 client) | Hardware runs |

**About the SDK:**

- The runs of record used the SDK 2.10.1 container's `cslc` and its fabric simulator. The appliance's compile jobs (`cbcore` 2.10.0) also work. On one DLD build compared across the two, the loadable ELF sections were byte-identical.
- Hardware builds must target the full wafer with `--fabric-dims=762,1172 --fabric-offsets=4,1`. The build scripts set this.
- The hypersparse reference is the one exception. It needs SDK 1.4.0 (§8).

**Variables Used Below:**

```bash
export REPO=$PWD                         # this checkout
export DATA=/path/to/data                # GRGs and the arrays derived from them (tens of GB per chromosome)
export WORK=/path/to/work                # builds (one directory per build)
export CSLC=/path/to/cslc                # wrapper around the SDK container's cslc
export CS_PYTHON=/path/to/cs_python      # wrapper around the SDK container's cs_python (simulator runs)
export IO_WORK=$WORK/hw PCA_WORK=$WORK/hw
```

`trsv/dld/hw_io.sh` and `trsv/dld/hw_pca.sh` activate `$SDK_VENV` (the appliance client) and write their logs to `$LOGS`. Create that venv, or a link to yours, before using them.

### Host Checks First (No SDK, Minutes)

```bash
cd $REPO/trsv && python3 test_host.py
cd $REPO/trsv/dld && for t in test_*_host.py test_genotype_query.py; do python3 $t || echo "FAIL $t"; done
cd $REPO/testing && python3 test_stream_host.py
```

### Simulator (SDK Container, S = 8 to 16)

Run these with numpy and scipy on the path. Each case compiles a synthetic GRG, runs it on the fabric simulator, and checks every output. The first solve is checked bit for bit against the host emulator. `sim_io.sh` checks the later solves (right-hand sides scaled by 1, 2, 0, 0.5, 4) bit for bit against the first one times the factor; `sim_mirror.sh` and `sim_pca.sh` check them against float64. Each script takes a case filter.

```bash
cd $REPO/trsv/dld
SIM_OUT=$WORK/sim/io  bash sim_io.sh '^(sq_all|sq_pack|sq_down|sq_fused|sq_same|sq_iter)$'   # solve, DOWN, fused, same homes, dld_iter
SIM_OUT=$WORK/sim/mir bash sim_mirror.sh '^m8$'                                            # graph stored once
SIM_OUT=$WORK/sim/pca bash sim_pca.sh pca12s                                               # PCA on the wafer
```

Timings on the Neocortex usernode:

| Cases | Time |
|---|---:|
| Six `sim_io.sh` cases (three at a time) | 19 min |
| `m8` | 3 min |
| `pca12s` | 12 min |

## 1. Inputs

- **Simulated Cohorts:**
  - Demographic model `OutOfAfrica_4J17` (stdpopsim)
  - CEU, CHB, JPT and YRI individuals in equal numbers
  - Entire GRCh38 chromosomes, simulated with msprime
  - 400,000 haplotypes for chromosomes 1–11 and 21, 1,000,000 haplotypes for chromosomes 1–22
  - GRGs built from the simulated VCF/IGD with the GRGL tools
  - **Download:** NERSC's public portal holds one `chrN.merged.igd.final.grg` per chromosome, in
    `https://portal.nersc.gov/cfs/m4341/mikado/grg/200k/` (200,000 individuals = 400,000 haplotypes) and
    `https://portal.nersc.gov/cfs/m4341/mikado/grg/500k/` (500,000 individuals = 1,000,000 haplotypes).
    `bash trsv/fetch_grgs.sh $DATA [400k|1m|kgp|all] [N ...]` downloads the ones used here (400k: 12.5 GB, 1M: 27.2 GB, 1000 Genomes: 4.9 GB) and
    checks each file's size, and its SHA-256 where `experiments/matched_inputs/README.md` §1 gives one. The 400k files
    go to `$DATA/`, the 1M files to `$DATA/500k/`, with the link `$DATA/chr1.merged.igd.final_500k.grg` that the GH200
    and matched-input tools use.
- **1000 Genomes:** The public high-coverage panel (3,202 individuals = 6,404 haplotypes), chromosomes 1–22, as GRGs.
  - **Download:** `https://portal.nersc.gov/cfs/m4341/mikado/grg/1000genome/` holds one
    `1kGP_high_coverage_Illumina.chrN.filtered.SNV_INDEL_SV_phased_panel.igd.final.grg` per chromosome.
    `bash trsv/fetch_grgs.sh $DATA kgp [N ...]` downloads them to `$DATA/1000genome/`, checks them as above, and adds
    the links `$DATA/kgp_chrN.grg` that the GH200 and matched-input tools use.
- **General Factors:** Five SuiteSparse matrices, downloaded by `trsv/dld/studies/general/fetch_ss.sh` (parabolic_fem, apache2, ecology2, thermal2 and G3_circuit).

The input files are not in this repository. Results that need only synthetic inputs (the host tests, the simulator cases, the SpMV synthetic sweeps) run without them.

## 2. From a GRG to a Build (Every Graph)

```bash
G=$DATA/chr21.merged.igd.final            # prefix of <G>.grg
python3 $REPO/trsv/grg_to_adj.py $G.grg --out $G   # -> <G>_A.npz, _cutoffs.npy, _meta.npz (GRG adjacency)
python3 -c "import numpy as np, sys; m = np.load(sys.argv[1]); u = np.unique(m['mut_node_new']); np.save(sys.argv[2], u[u >= 0].astype(np.int64))" \
    ${G}_meta.npz ${G}_outputs.npy             # its outputs (the mutation nodes): for unreduced builds
python3 $REPO/trsv/grg_rhs.py $G.grg --prefix $G --check      # -> <G>_rhs.npz: b = Sᵀw and a pygrgl reference
python3 $REPO/trsv/grg_reduce.py --prefix $G --fill 8,16,32,64,128 --out $DATA/auto/red   # exact reduction ladder: red<F>_{A,cutoffs,outputs,rhs,map}
cd $REPO/trsv/dld && python3 dld_autofill.py --base $DATA/auto/red --fills 8,16,32,64,128 \
    --out $DATA/auto/sched.npz --work $DATA/auto --build sdk210
```

`dld_autofill.py` chooses the build with the lane model. It picks the reduction rung (fill F), the level collapse (cut c), the placement window and CHUNK. It writes the schedule `sched.npz`, and its last line (`CHOICE: ...`) names the matrix to build from.

- For a collapsed choice, the matrix is `$DATA/auto/autofill_F<F>_c<c>_{A.npz,cutoffs.npy}`. It keeps the rows of its rung, so its outputs and right-hand side are the rung's files (`grg_reduce.py` wrote `red<F>_{A.npz,cutoffs.npy,outputs.npy,rhs.npz}`).
- The build scripts read `<M>_A.npz`, `<M>_cutoffs.npy` and `<M>_outputs.npy`.

```bash
F=128; C=8                                     # from the CHOICE line (chr21 400k)
R=$DATA/auto/red$F                             # the rung: outputs and right-hand side
M=$DATA/auto/autofill_F${F}_c$C                # the matrix to build (M=$R when the choice is not collapsed)
ln -sf ${R}_outputs.npy ${M}_outputs.npy
```

**Choices of Record:**

| Graph | Rung | Cut | Window | CHUNK |
|---|---|---:|---|---:|
| chr21 400k | fill 128 | 8 | λ 0.5 | 1024 |
| chr1 400k | fill 128 | 10 | λ 4 | 1024 |
| chr1 1M | fill 128 | 11 | λ 4 | 1024 |
| 1000 Genomes chr1 | fill 128 | 4 | λ 0.5 | 1024 |

Host time and memory of these steps are in `trsv/dld/studies/place_timing/README.md` ([RESULTS §8](RESULTS.md#8-host-preparation-of-a-new-graph)). The full search on chr1 400k peaked at 64.5 GB.

## 3. Upward Solve Gᵀw (Kernel and Complete Solve)

**Produces:** [RESULTS §1](RESULTS.md#1-upward-solve-kernel) and [§2](RESULTS.md#2-complete-solves-across-the-host-link).

**Final Flags (Wafer Start):**

```bash
GO="--G 27 --channels 16 --go-start 16384 --align 2.27,2.18 --fifo-pad"
cd $REPO/trsv/dld
IO_BUILD_ONLY=1 bash hw_io.sh c21_up $M $DATA/auto/sched.npz ${R}_rhs.npz "$GO"          # build (local cslc)
IO_LAUNCH_ONLY=1 IO_SOLVES=12 IO_MODES=bar,nbr:1,nbr:8,probe IO_ARGS="--save-times --launch-gap-ms 1" \
    bash hw_io.sh c21_up x x - ""                                                         # CS-3 job
```

- **Common Flags:** `hw_io.sh` adds the common flags of the kernel of record, `--S 755 --b-sources --combine 1 --autozero 1 --colbuf 2 --chunk 1024 --packnz 1`.
- **Large Graphs:** At 1M samples, set `DLD_LAUNCH_MEM_GB=96`, the worker memory for the driver (140 for chr1 and chr2).
- **Statistics:** `trsv/dld/twin/diag/final/t10_stats.py` (all trials, two warm-ups dropped). Its first-ten-trials variant is `trsv/dld/studies/first10/t10_first10.py`, the paper's rule. Run either on the job's log.

**Modes:**

| Mode | Times |
|---|---|
| `bar` | The kernel cycles, taken after a barrier (a 1-word read from every PE between H2D and launch) |
| `nbr:1` | A complete solve, one at a time |
| `nbr:8` | Eight solves queued |
| `probe` | A solve split into H2D, launch and D2H |

### Ablation Ladder

Each rung adds one change to the rung before it. The flags below come from each rung's build record (`artifact_path.json`).

| Rung | Matrix | Flags |
|---|---|---|
| `v1` | Unreduced | The first kernel, `trsv/`: `compile_trsv.py --S 755 --chunk 2048 --channels 16` (commands below) |
| `base` | Unreduced | `--G 27 --channels 16 --classes cyclic --combine 0 --autozero 0 --colbuf 1 --packnz 0` |
| `merge` | Unreduced | `… --combine 1 --autozero 1 --colbuf 2 --packnz 0` |
| `pk` | Unreduced | `… --packnz 1` |
| `bo` | Unreduced | As above, on the final kernel (byte-offset `@map`) |
| `fill` | `grg_reduce.py --fill 128` | As above |
| `coll` | `dld_collapse.py --cut 8` (chr21) / `10` (chr1) | As above |
| `place` | As above | `--schedule` from `dld_place.py` (`--lam 0.5` chr21; chr1 `win`: `--lam 4`) |
| `align` | As above | `--align 2.5625,2.125` (the host-start alignment, as `$OPC`'s 2.55,2.14) |
| `go` | As above | `$GO` (adds `--go-start 16384 --fifo-pad`, and the wafer-start alignment `--align 2.27,2.18`) |

The rungs up to `pk` use the element-index kernel in `trsv/dld/ablation_element_index/` (its README has the build). The rungs from `bo` on use `trsv/dld/` itself.

The `v1` rung (chr21; chr1 the same with `$DATA/chr1.merged.igd.final`):

```bash
U=$DATA/chr21.merged.igd.final                       # unreduced matrix prefix
mkdir -p $WORK/abl21_v1 && cd $WORK/abl21_v1
python3 $REPO/trsv/compile_trsv.py --S 755 --file ${U}_A.npz --cutoffs ${U}_cutoffs.npy --chunk 2048 --channels 16 --local-hw
python3 $REPO/trsv/sdk_tools/package_artifact.py --work . --src $REPO/trsv --no-recurse
bash $REPO/trsv/launch_wd.sh 604800 python3 $REPO/trsv/launch_trsv.py --solves 12 --barrier    # CS-3 job
```

Its driver (`run_trsv_test.py`) prints the cycles of its first solve (`RESULT` `cycles_max`) and the kernel time of the 12 timed solves in ms. The ladder's records are `trsv/dld/studies/ablation/ladder_blocks.txt`; `trsv/dld/studies/first10/ladder_ten.py` makes `ladder_ten.tsv` from them ([RESULTS §1](RESULTS.md#ablation-ladder)).

### Level-Set Mapping (Prior Work, Mikado)

The prior mapping is the level-set mapping of Mikado ([preprint](https://doi.org/10.64898/2026.09.10.750583), [GitHub](https://github.com/CornellHPC/Mikado)).

```bash
IO_BUILD_ONLY=1 bash hw_io.sh c21_prior $DATA/chr21.merged.igd.final - - \
    "--G 27 --channels 16 --classes cyclic --rounds level --chunk 0 --go-start 16384 --align 2.27,2.18 --fifo-pad"
```

This is the unreduced matrix with no schedule file, with rows in level order dealt cyclically, one level per round. `--chunk 0` halves CHUNK from 1024 until the build fits.

## 4. Downward Solve Gv

**Produces:** [RESULTS §2](RESULTS.md#2-complete-solves-across-the-host-link).

```bash
B=$IO_WORK/dld_S755_c21_up                                   # the UP build of §3
python3 down_place.py --S 755 --build $B --work $WORK/c21_dn --place-args "--lam 1.0,2.0"   # 1000 Genomes: 0.5,1.0,2.0
IO_BUILD_ONLY=1 bash hw_io.sh c21_dn $M $WORK/c21_dn/down_schedule.npz - "$GO --down --chunk 1024"   # the UP build's CHUNK
IO_LAUNCH_ONLY=1 IO_SOLVES=12 IO_MODES=bar,nbr:1,nbr:8,probe IO_ARGS="--save-times --launch-gap-ms 1" \
    bash hw_io.sh c21_dn x x - ""
```

## 5. The PCA Operator G D Gᵀ

**Produces:** [RESULTS §3](RESULTS.md#3-the-pca-operator-g-d-gᵀ).

These runs start on the host, with `OPC="--G 27 --channels 16 --align 2.55,2.14"`.

### Weights

- `D = counts` is the number of mutations per GRG node. `mut_counts.py` writes it from the rung's map (`${R}_map.npz`).
- `D = std` is D_kk = 1/[2 p_k (1 − p_k)]. `dld_pca.py weights` writes it from the counts.

```bash
python3 mut_counts.py $M $R .                                   # -> counts.npy
python3 dld_pca.py weights --file ${M}_A.npz --cutoffs ${M}_cutoffs.npy --outputs ${M}_outputs.npy --counts counts.npy --out std.npy
```

These two steps made the weights of every operator and PCA build of record. For chr21 and chr1 at 400k, the standardized weights recomputed from these counts equal the builds' own weights exactly.

### Two Solves

Run §3 and §4 with `$OPC` in place of `$GO`. The chr1 400k operator runs (two solves, fused) use the fill 64 /
cut 10 rung (`chr1_red64_c10`).

### Fused

Both directions run in one launch, with two copies of the graph.

```bash
python3 fused_gate.py --S 755 --build <UP build> --down-schedule $WORK/c21_dn/down_schedule.npz --same-homes \
    --chunks 1024 --fused-chunks 0 --work $WORK/c21_fused
IO_BUILD_ONLY=1 bash hw_io.sh c21_fused $M $WORK/c21_fused/fused_schedule.npz - \
    "$OPC --fused --same-homes --fused-scale std.npy --valp 1"       # chr1 400k: add --rp16 1 --chunk 512
```

### Graph Stored Once

These are the PCA builds. `--mirror` sets the role-specific queue binding (QROLE 1) itself.

```bash
PCA_MIRROR=1 PCA_BUILD_ONLY=1 bash hw_pca.sh c21_mir $M $DATA/auto/sched.npz \
    "--fused-scale std.npy --valp 1 --pca 136 --channels 16 --align 2.55,2.14" ""
# operator applications (run_mirror.py): kernel, one at a time, device layout, 8 queued
PCA_MIRROR=1 PCA_DRIVER=mirror PCA_LAUNCH_ONLY=1 bash hw_pca.sh c21_mir x x "" "--solves 12 --modes bar,nbr:1,opr:1,plr:8"
```

- The 400k chr1 build of record used the fill 64 / cut 10 rung at CHUNK 768.
- 1000 Genomes used `--pca 320`.
- 1M builds use CHUNK 512 when 768 does not fit.

### Several Right-Hand Sides

`mr21_mb64` is a stored-once build without `--pca`, with `--batch 64`.

```bash
PCA_MIRROR=1 PCA_BUILD_ONLY=1 bash hw_pca.sh c21_mb64 $M $DATA/auto/sched.npz \
    "--fused-scale std.npy --valp 1 --channels 16 --align 2.55,2.14 --batch 64" ""
PCA_MIRROR=1 PCA_DRIVER=mirror PCA_LAUNCH_ONLY=1 bash hw_pca.sh c21_mb64 x x "" \
    "--solves 12 --modes bar,nbr:1,opr:1,btr:4,itr:8,itr:16,itr:32,itr:64"
```

- `itr:m` is m dependent applications in one launch.
- `btr:4` is batches of 64 right-hand sides, 4 queued.

## 6. 30 Principal Components (Lanczos on the Wafer)

**Produces:** [RESULTS §4](RESULTS.md#4-30-principal-components-lanczos-on-the-wafer).

On a stored-once build of §5:

```bash
python3 dld_pca.py ref --build $PCA_WORK/dld_S755_c21_mir --mirror --k 32 --out ref_std.npz   # float64 ARPACK reference (weights from the build)
RUNS=$(printf '3000:1e-6,%.0s' $(seq 10)); RUNS=${RUNS%,}                   # ten power-iteration runs
LZ=$(printf '135:1e-6:32,%.0s' $(seq 10)); LZ=${LZ%,}                       # ten Lanczos runs (cap 135 steps, check every 32)
PCA_MIRROR=1 PCA_LAUNCH_ONLY=1 bash hw_pca.sh c21_mir x x "" \
    "--npc 30 --runs $RUNS --lanczos $LZ --check --ref ref_std.npz --time-iters 256 --resid-runs last"
```

- The Lanczos cap is 135 steps (`--pca 136` builds) at 400k and on 16 of the 22 1M genomes (four ran with 160, two
  with 200: the `run=lz0:<cap>` field of their `RESULT_LANCZOS` lines), and 319 for 1000 Genomes (`--pca 320`).
- `--lanczos-seed 2024` gives the fixed start used against the GPU baseline.
- To switch a build's weights without rebuilding, run `trsv/dld/twin/diag/final/pca_set_weights.py <artifact_path.json> <weights.npy|none>`.

## 7. General Sparse Triangular Solves

**Produces:** [RESULTS §5](RESULTS.md#5-general-sparse-triangular-solves).

The host side is in one script (download, factor, plan, model, CPU baseline). It writes to `$GEN_WORK`.

```bash
cd $REPO/trsv/dld/studies/general && GEN_WORK=$WORK/gen GEN_SS=$DATA/ss bash run_all.sh
```

The nine CS-3 cases, with the class map from the gate:

| Case | Factor | Class Map |
|---|---|---|
| `gn_pf_tail` | parabolic_fem | tail |
| `gn_pf_place` | parabolic_fem | place |
| `gn_eco_mc` | ecology2+mc | tail |
| `gn_apa_mc` | apache2+mc | tail |
| `gn_thm_mc` | thermal2+mc | tail |
| `gn_g3_mc` | G3_circuit+mc | tail |
| `gn_thm_tail` | thermal2 | tail |
| `gn_apa_place` | apache2 | place |
| `gn_lap300g` | lap2d_300 | cyclic, with `--go-start 65535` |

- `+mc` is IC(0) of the multicolor-reordered matrix.
- `gn_lap300g` needs a longer wafer-start delay (65535, the kernel parameter's u16 maximum). Arming its 3,180 rounds takes about 61,500 cycles, more than the 16384 of the other builds.

Each case is built with the command below.

```bash
compile_dld.py --S 755 --file <factor>_A.npz --cutoffs <factor>_cutoffs.npy --combine 1 --autozero 1 --colbuf 2 --packnz 1 --schedule <gate schedule> --chunk <gate CHUNK> $GO
```

Unlike `hw_io.sh`, these builds have no `--b-sources` and no outputs, because b and the outputs are every row. The launch is `hw_io.sh` with `IO_SOLVES=12`.

## 8. SpMV

**Produces:** [RESULTS §7](RESULTS.md#7-materialized-spmv-and-the-hypersparse-reference).

### Binary SpMV

The materialized matrix on a W × H grid.

```bash
cd $REPO/testing
./run.sh W H num_rows num_cols sparsity [seed] [--dist grg --balance-cols --balance-rows --K k]   # compile + CS-3 run
python3 predict.py W H num_rows num_cols sparsity                                                 # model: 15·max_nnz + 37
```

### Complete Materialized Genotype Products

These use `spmv_stream2/`, with the `testing/*direct*` tools.

1. Run `scan_direct_csr.py` on the genotype CSR, written by `trsv/grg_export.py`, with the grid and tile sizes and `--generate-inputs both`.
2. Get the build's parameters from `size_direct_build.py`. Compile with `trsv/sdk_tools/compile_from_json.py`.
3. Pack the matrix into a compact archive with `stage_binary_csr.py`. `archive_direct_bands.py` writes device words instead.
4. Run the products with `launch_direct_tiled.py --mode <mode> --prefetch 4 ...`, checked against float64 on three vectors.

**Modes of Record:**

| Product | Mode |
|---|---|
| chr21 Gv | `trim-prefetch` |
| chr21 Gᵀw | `trim-zstd-prefetch` |
| chr1 | `trim-native-prefetch` with `--native-library native_pack.so` |

Build the native library with `cc -O3 -fPIC -shared -o native_pack.so native_pack.c`.

The result records are in `experiments/io_eval/results/`. Each tool documents its options in its docstring.

### Cerebras `spmv-hypersparse`

The comparison on the same matrices is in `experiments/spmv_compare/` (run `fetch_sdk_examples.sh v1.4.0`, then `run_compare.sh`). Its WSE-3 port runs only under SDK 1.4.0 (`trsv/sdk_tools/`, podman-hpc).

## 9. Models and Bounds

**Produces:** [RESULTS §6](RESULTS.md#6-performance-models).

- **Lane Model:** `python3 trsv/dld/lane_fit.py predict <A.npz> <cutoffs.npy> filer:<build>/schedule.npz --chunk <CHUNK> --build sdk210bo` (add `--stagger 0,0` for an aligned start). `--build sdk210bo` selects the SDK 2.10 byte-offset constants frozen in `trsv/dld/twin/frozen/consts_fit5.txt`.
- **PE-Level Model:** `trsv/dld/twin/twin.py`, run on a build's tables (`twin/dump_tables.py`) with the frozen cost pool `twin/frozen/costs_pool.npz`. The stored-once operator has its own version in `trsv/dld/twin_mir/`. The predictions were sealed before the runs (`twin/pred/sealed_*.txt`).
- **Latency Bounds:** `python3 trsv/dld/bound_study.py ...`. The definitions are in `docs/design/latency_bounds.md`.
- **Host Link Model:** `python3 experiments/io_roofline/io_roofline.py`. The write-up is `docs/io_roofline.md`.

**Microbenchmarks Behind the Constants:**

| Directory | Measures |
|---|---|
| `trsv/hopbench/` | Per-hop latency |
| `trsv/opbench/` | Stream and `@map` rates |
| `trsv/iobench/`, `trsv/streambench/`, `trsv/abbench/` | Host link |

## 10. GPU and CPU Baselines

- **A100 / EPYC (Perlmutter):** The baselines with Mikado's operator and our Lanczos are in `experiments/gpu_baselines/a100/`, with the results in `experiments/gpu_baselines/RESULTS.md`.
- **CPU Query and PCA:** The baselines on identical inputs are in `experiments/io_eval/` and `experiments/matched_inputs/` (`query_inputs.py` writes the same vectors the wafer runs used).
- **GH200 (DeltaAI)** uses [Mikado graph products and the matched Lanczos driver](experiments/gpu_baselines/gh200/).

### DeltaAI GH200

Run from the repository root. The [input contract](experiments/matched_inputs/README.md) defines the haplotype order, weights and seed. The following checks use Python 3.11+ and NumPy alone. They regenerate the starts and signed vectors, test Lanczos on a small matrix and check the residual verifier.

```bash
python3 experiments/gpu_baselines/gh200/test_gh200.py
python3 experiments/gpu_baselines/gh200/benchmark.py kgp_chr1 preflight
```

**Environment.** Set `WORK` to an absolute, writable directory outside the checkout, visible to compute nodes. For a fresh environment on DeltaAI, use the Mikado submodule and CUDA package versions below. If already installed, export `PANEL_VENV` pointing to that environment.

```bash
module load python/3.11.9 cuda/13.1.1
mkdir -p "$WORK"
git clone https://github.com/CornellHPC/Mikado.git "$WORK/mikado"
git -C "$WORK/mikado" checkout --detach 9ac07e2e74d3b0c58905115abd5b346ff20110ce
git -C "$WORK/mikado" -c url.https://github.com/.insteadOf=git@github.com: submodule update --init grg-spmv
export PANEL_VENV="$WORK/gh200-venv"
python3 -m venv "$PANEL_VENV"
source "$PANEL_VENV/bin/activate"
python -m pip install --index-url https://download.pytorch.org/whl/cu130 'torch==2.10.0+cu130'
python -m pip install 'numpy==1.26.4' 'scipy==1.15.3' 'pygrgl==2.10' \
  'cupy-cuda13x==13.6.0' 'triton==3.6.0' "$WORK/mikado/grg-spmv[gpu]"
```

**Input.** Supply one original `.grg` or one of the measured `.grg_spmv` files. For the public runs of record the input was a directory of unreduced, level-ordered exports named `<graph>_A.npz` and `<graph>_meta.npz`, plus `ref_std.npz` for public chr1. [prepare.py](experiments/gpu_baselines/gh200/prepare.py) accepts this directory directly and verifies the source hashes, carrier counts and sample order. The numerical reconstruction omits variant annotations. A fresh GRG conversion can produce a different layout. Graphs and reference arrays are external inputs.

| Graph tag | Source GRG | Default modes |
|---|---|---|
| `chr21_400k` | `chr21.merged.igd.final.grg` | converge, fixed, queries, resident |
| `chr1_400k` | `chr1.merged.igd.final.grg` | converge, fixed, queries, resident |
| `chr1_1M` | `chr1.merged.igd.final_500k.grg` | converge, fixed |
| `kgp_chr1` | `kgp_chr1.grg` | converge |
| `kgp_chr21` | `kgp_chr21.grg` | queries, resident |

**One job per graph.** Set `ACCOUNT` to your DeltaAI allocation and `DATA` to the input directory. The example runs the default modes for simulated chr21. Change the graph tag and input together. Append explicit modes to select a subset. Each job requests one GH200, ten CPU cores and 30 minutes. Increase the time limit if graph conversion or CPU validation needs longer.

```bash
mkdir -p "$WORK/results"
sbatch -A "$ACCOUNT" --output="$WORK/results/gh200-%j.out" \
  experiments/gpu_baselines/gh200/deltaai.sh chr21_400k "$DATA/chr21.merged.igd.final.grg" "$WORK/results"
```

**Reading the output.** Each job writes a fresh `$WORK/results/<graph>-<job>/` directory. Times are in seconds. For the paper use the mean and sample standard deviation across ten trials, multiplied by 1,000 for ms.

- `converge.summary.json` covers upload of the seed-2024 start through delivery of 30 components to host memory. Graph setup, one warm-up and CPU verification are excluded. FP32 graph and vector operations use an FP64 host tridiagonal solve. The estimated relative residual is checked every 32 steps and at the cap (135 simulated, 319 public). The independent CPU check evaluates all 300 residuals in FP64. An estimate below 1e−6 does not guarantee the delivered residual meets that threshold.
- `fixed.summary.json` uses exactly 96 steps on simulated graphs. The additional synchronized phase profiles in `fixed.jsonl` are separate from the timed trials. The optional `setup` mode measures ten fresh process loads on PCA graphs. NVML energy, when available, covers only the assigned GPU.
- `queries.jsonl` measures complete host-to-host UP and DOWN. `resident.jsonl` measures CUDA events with device-resident vectors. Use each direction's `round_summary` across ten rounds of three signed vectors. Both paths check outputs against [reference digests](experiments/gpu_baselines/gh200/query_digests.json) from `experiments/matched_inputs/query_inputs.py`.
- Optional `precision` mode on `kgp_chr1` runs the separate FP32/FP64, assembly, product and longer-iteration controls. Provide the original `ref_std.npz` in the input directory or export `PCA_REFERENCE` to its absolute path for a file input. Keep `precision/summary.json` separate from the main FP32 comparison.
