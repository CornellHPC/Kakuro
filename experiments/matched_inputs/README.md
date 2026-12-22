# Matched inputs for wafer / GPU / CPU PCA comparisons

Every PCA comparison in the paper must run on the same graph, weights, start vector and stopping rule. This folder
defines each input once and gives its SHA-256, so every side regenerates it and checks the digest; no data files are
exchanged. Values: [`manifest.json`](manifest.json). Script: [`matched_inputs.py`](matched_inputs.py) (numpy; the `grg`
command also needs `pygrgl`).

## 0. Start here: the GPU / CPU side of a compared run

Everything a GPU or CPU run needs is the graph, the input, the math settings and the clock below; the wafer's own
settings (placement, schedule, CHUNK, homes, channels, start mode) change only the wafer's speed and float32 summing
order.

| comparison | graphs (digests: section 1) | make the input with | settings | wafer side |
|---|---|---|---|---|
| Lanczos PCA, 30 PCs, std weights | chr21 400k, chr1 400k, chr1 1M, 1000G chr1 | `matched_inputs.py start --n N --seed 2024` (digest: section 3); weights `matched_inputs.py grg <file.grg>` (section 2) | section 4 (basis cap 135; 319 for 1000G chr1), clock section 4 | `t10_pca__pfs_c21_std` 0.0367 s, `pfs_c1_std` 0.0597 s, `pfs_kg1_std` 0.0933 s per Lanczos run (mean of 10; `trsv/dld/studies/pca_final/t10_pca_stats.md`); `pfs_1m1_std`: `trsv/dld/studies/pca_alloc/c1_1m_stats.md` |
| single UP (Gᵀw) and DOWN (Gv), complete | chr21 400k, chr1 400k, 1000G chr21 | [`query_inputs.py`](query_inputs.py) `<file.grg> <tag> <out>`: 3 int8 vectors per direction (seed 2024, GRG sample / mutation order) and the float64 pygrgl reference; digests in `runs/*_query_inputs.json`. `query_inputs.py bench <out> <tag> runs/<graph>_query_inputs.json` checks them against that record and writes the float32 archives `experiments/io_eval/benchmark_grg_query_cpu.py` reads | FP32; entries −1, 0, 1, so every product is exact: tolerance 0. Clock host to host with the graph resident: section 4b | `cmp__q21_up` / `q21_dn` 2.832 / 3.250 ms, `cmp__q1f_up` / `q1f_dn` 8.935 / 20.668 ms (DOWN with the pack-timed host: `dnp__q1f_dnp` 14.033), `cmp__qkg21_up` / `qkg21_dn` 1.423 / 2.446 ms (`dnp__qkg21_dnp` 1.573); every product equal to the reference (`trsv/dld/studies/cmp_queries/`; `dnp__qkg21_dnp`: `trsv/dld/studies/kgp_chr1/runs_2026-12-15/dnp_kg_q_stats.md`) |
| general factors (IC(0) of 5 SuiteSparse matrices, lap2d) | factor digests `runs/gen_factor_files.json` | the wafer run's own vector in L's original order: `trsv/dld/studies/general/base_pm.py` / `cpu.py --rhs wafer` (default; recipe `gen_lib.wafer_rhs`: b[perm] = d · b~, b~ = the wafer's float32 seed-1 ±U(0,1) in level order); digests `runs/gen_matched_rhs.json`, checked by `matched_rhs.py` (8 of 8: factor files, b~ = the run's `b x1` digest, the two systems' solutions within 2.6e-15) | cuSPARSE SpSM / serial and level-scheduled CPU, f64 and f32 (an f32 run casts b: one rounding from b~) | `gen__gn_*`, `t10__gn_*` |

Limits of these comparisons:
- Lanczos: the GPU (A100, GH200) and CPU (PyGRGL) runs use this start (seed 2024, the digest of section 3).
  1000G chr1 has GPU timings and no CPU run.
- Single products: no GPU / CPU run on these vectors is on record; the GH200's chr1 5.108 / 6.320 ms used inputs
  that are not in these records.
- General factors: the A100 / EPYC 7763 baselines ran on seed 3, not on the wafer's vector.

Report one JSON line per timed run (section 5). Section 7 (the input digests of every wafer run, in the solver's
row order) is an audit record and is not needed by the GPU / CPU side.

## 1. Graphs

| graph | GRG file | bytes | file SHA-256 | samples N | mutations M | variable | zero carriers | all carry |
|---|---|---:|---|---:|---:|---:|---:|---:|
| chr21 400k | `chr21.merged.igd.final.grg` | 320,858,701 | `6b998c5c372155c75f756d1943ae7846b0d7ca8f0f88f8221c20611210bc8fee` | 400,000 | 2,502,559 | 2,502,532 | 24 | 3 |
| chr1 400k | `chr1.merged.igd.final.grg` | 1,539,379,644 | `c585793baf6d31c5683f62c88d04be20ac4233afa6afe07ae01d3236e0c1a5e3` | 400,000 | 17,083,232 | 17,083,113 | 99 | 20 |
| chr1 1M | `chr1.merged.igd.final_500k.grg` | 2,174,737,144 | `2081e4c4280df35b4acf0f8176f5b6335027f2079820586bf705ec2902029dc2` | 1,000,000 | 20,769,289 | 20,769,167 | 109 | 13 |
| 1000G chr1 | `kgp_chr1.grg` | 400,145,836 | `34b380c764e98def2452c4bcf74cfec93ee35998f7e2fdcfeff22a47df2ae6fe` | 6,404 | 5,759,060 | 5,759,060 | 0 | 0 |

The 1000G files
are the 1000 Genomes high-coverage GRGs (`1kGP_high_coverage_Illumina.chrN.filtered.SNV_INDEL_SV_phased_panel.igd.final.grg`).
Order: samples by GRG sample id, mutations by GRG mutation id. On the wafer, sample s is matrix
row s in all four graphs (`sample_new_ids` is the identity), and the PCA driver's x order is rows 0..N−1.

The single-product comparisons also use 1000G chr21 (`kgp_chr21.grg`, 77,003,895 bytes, SHA-256
`eb2eb81cdbd93119f9543bc0ee14c0afec51be8273bcdc2a6546f43815c14797`, 6,404 samples, 1,002,752 mutations, all variable;
carriers SHA-256 `1deecea639cb586c041760c9117d541ddce8d6e55fd019ed87f4816e6e642f9e`, Σ c_m 286,008,074; std D SHA-256
`df5642a6016873b2e747f97f536985d49a7706e4b8e9f84d1fa1d6d2dca34c97`; pygrgl 2.12).

## 2. Weights (the operator K = P G D Gᵀ P, P = I − 11ᵀ/N)

- Carriers c_m: UP traversal of all-ones over the GRG (exact integers).
- Standardized ("std"): D_m = 1 / (2 p (1 − p)), p = c_m / N, in float64 and in this order; D_m = 0 where c_m is 0 or N.
- Count ("cnt"): D_m = 1 for every mutation.
- The wafer stores one weight per graph node (the sum of D_m over the node's mutations, `dld_pca.py std_weights`).
  Cross-check: the float64 `fsum` of the wafer's weights file equals `fsum(D_m)` from the GRG to every printed digit on
  all four graphs, and the wafer's count file sums to M − (zero-carrier mutations).

| graph | carriers SHA-256 (int64 LE) | Σ c_m | std D SHA-256 (float64 LE) | fsum(D) | wafer std file fsum |
|---|---|---:|---|---:|---:|
| chr21 400k | `abcf869a53eebfc42e52e79e5205e23f7ff52f10b0b939e7580e3717b1cff6bc` | 10,550,430,891 | `61b0c9284ac88eca2157aa240298235f256b6f3db98c87458590743a0da37f3f` | 171135054403.10205 | same |
| chr1 400k | `ba2ac6df90515d9d9ef1046f9f774929e2021545bd7d9e98d34d3d350fa16253` | 65,107,933,981 | `f756a679d4b662c46cd212f47f0c233ee601f7c184150de5b6fd8b38a9c482d5` | 1171079071044.6858 | same |
| chr1 1M | `1d6b25d9ad150caaf0a4f46cc68a73e8e248f5b18f0a40f0472829e26fbfefd6` | 160,891,704,908 | `16e1f0958ec2e253a5d21a9f99698fa1c02e0ef87eb4698b4337cb450315ca5c` | 3197976527568.6104 | same |
| 1000G chr1 | `c1716bb36a7cef28a0b6cf2b75975ed2e3b64a869d3b650f47f030e9b0e2d41a` | 1,595,942,776 | `4495d56bebf936e74371078a6045e247a9a48ef3c0e8f2cf67f8406db5f666af` | 4011333809.5857854 | same |

Σ c_m for chr21 and chr1 400k equals the nonzero count of the explicit genotype tables (checked against the explicit tables).

## 3. Start vector

`numpy.random.default_rng(2024).standard_normal(N).astype(float32)`, index = GRG sample id. Digest = SHA-256 of the N
float32 values, little-endian. Same digest with numpy 1.25.0 (the SDK container's `cs_python`), 1.26.4 and 2.5.5.

| N | SHA-256 | first 3 values |
|---:|---|---|
| 400,000 | `f796f431cd8d4499b8bde91e648b2a65717fb32576a887069f3b9d1893824563` | 1.0288569, 1.6419201, 1.1467196 |
| 1,000,000 | `3ca8b6ccbab971682e1fef797726bbfadddbbfe912c6333c57cf0d18419390bf` | same |
| 6,404 | `682f328ca1c711e1e4b57a86350675849fae70c548a67d0697e3cde235811e7b` | same |

Wafer: `run_pca.py --lanczos-seed 2024` uses exactly this vector for every Lanczos run of the job and prints
`LANCZOS_START,run=...,seed=2024,sha256=<digest>`; the job must show the digest above.

## 4. Solver settings (the same on every side)

- 30 components. Start demeaned, then normalized.
- Step: y = K q_j; first projection on q_{j−1}, q_j; second classical Gram-Schmidt pass on every q_i; mean removed in
  both passes; β from the second pass. Reference code: `experiments/gpu_baselines/a100/gpu_lanczos.py` `lanczos()`
  (= `trsv/dld/dld_pca.py lanczos_host` reorth 6 = the wafer kernel). The GPU code and its
  results are in `experiments/gpu_baselines/` (`RESULTS.md`); `lanczos_host` is the same algorithm in numpy on
  the host.
- Stop: est_i = |β_m S[m−1, i]| / |θ_i| ≤ 1e-6 for the top 30 Ritz values of T_m (host float64 `numpy.linalg.eigh`),
  checked every 32 steps once m ≥ 30. Basis cap 135 (400k and 1M), 319 (1000G chr1).
- Ritz vectors V = S[:, top 30]ᵀ Q.
- Precision: wafer FP32 graph and vector arithmetic, FP64 host tridiagonal solve. A GPU run that claims to match uses
  FP32 the same way; FP64 runs are reported as a separate, more accurate configuration.
- Acceptance: float64 relative residual ‖PKPv − θv‖ / (|θ| ‖v‖) ≤ 1e-6 per component, with an independent float64 operator.
- Clock: wafer from the start's upload to 30 components in SDK-worker host memory; GPU from the start in host memory
  to 30 Ritz vectors in host memory. Graph and program loads are excluded on both sides and reported separately.

## 4b. Single products (UP Gᵀw, DOWN Gv): clock and report

The rule of the paper's `tab:chr1-resident-queries` and `tab:public-chr21-a100` and of the wafer's `cmp__q*` jobs:

- **Clock, host to host.** Starts with the FP32 input vector in GRG order in host memory (pinned memory allowed) and
  ends when the FP32 product, in GRG order (mutation id for UP, sample id for DOWN), is in host memory. Every
  host-device copy, every reordering into or out of the device's layout, and the kernel are inside the clock. The
  graph is resident on the device: its load, conversion and any one-time plan are outside, reported separately.
  Wafer: pack, H2D, launch, D2H, gather (manifest `query.what`; `haplotype_to_mutation_ms` /
  `mutation_to_haplotype_ms`).
- **Calls.** The first call is reported on its own; then 30 timed calls per direction cycling the 3 vectors (the
  wafer's `solves=30`), every call reported; the median is the headline. The GH200's 5.108 / 6.320 ms in the paper
  are medians of 3 checked calls: the same clock, fewer calls than this rule asks.
- **Check.** Every product equal to the float64 reference (tolerance 0). Report `vectors_float32_sha256` and
  `expected_float64_sha256` (the CPU benchmark prints them as `vectors_sha256` / `expected_sha256`).
- **Device-resident time** (vectors already on the device, no host copy) is another quantity: report it separately
  and compare it only with the wafer's kernel time, never with a host-to-host time. Wafer kernel time = the
  `on-chip solve` cycles (`kernel_cycles_lines`) of the end-to-end job on the build the query job copied
  (the build each query job copied: UP `abl21_go`, `abl_chr1f_go`, `kg_chr21_sq`; DOWN `op21_dn_go`,
  `op_chr1f_dn_go`, `kg_chr21_dn`) at 750 MHz, medians of 12: chr21 400k UP 44,130 cycles = 0.059 ms, DOWN 49,530 =
  0.066 ms; chr1 400k UP 126,904 = 0.169 ms, DOWN 126,142 = 0.168 ms; 1000 Genomes chr21 UP 21,607 = 0.029 ms,
  DOWN 23,943 = 0.032 ms.
- **CPU.** `experiments/io_eval/benchmark_grg_query_cpu.py <graph.grg> <tag>_<up|down>_query.npz --solves 30`
  already times this clock (host vector in, GRG-order host result out, first call apart, exact check):

```bash
python3 query_inputs.py <graph.grg> <tag> <dir>                                # needs pygrgl
python3 query_inputs.py bench <dir> <tag> runs/<graph>_query_inputs.json        # digests = the CS-3's inputs
python3 ../io_eval/benchmark_grg_query_cpu.py <graph.grg> <dir>/<tag>_up_query.npz --solves 30
```

Checked (pygrgl 2.12, 1000 Genomes chr21, file SHA-256 as in section 1): the regenerated inputs
equal `runs/kgp_chr21_query_inputs.json`, `bench` wrote both archives, and the benchmark accepted them with every
product exact and its printed digests equal to the record; `bench` against another graph's record writes nothing.

## 5. Procedure for a GPU or CPU run

```bash
sha256sum chr1.merged.igd.final.grg                                   # = section 1
python3 matched_inputs.py grg chr1.merged.igd.final.grg              # carriers + std D digests = section 2
python3 matched_inputs.py start --n 400000 --seed 2024 --out start.npy  # sha256 = section 3
```

If the implementation computes its own carriers (e.g. Mikado's UP of ones), digest them as int64 and compare with
section 2 before timing. Report one JSON line per timed run: graph, GRG digest, carriers digest, start digest,
precision, steps, components meeting 1e-6, max residual, seconds, device, software versions.

## 7. Input vectors of every CS-3 run

Every input vector a SpTRSV, operator, PCA or Lanczos run sent to the wafer, with its SHA-256:
a table of one row per run and input role, [`runs/input_digests.tsv`](runs/input_digests.tsv) (3.6 MB; `input_digests.py`
rebuilds it from the run logs and build directories; summary `input_check/digest_summary.md`, checks
`input_check/digest_check.txt`). Scope: the 440 finished
hardware runs since the kernel freeze, 91 matrix files, 354 build directories, 21,846 vectors.
The runs did not print these digests: they are recomputed by
[`input_digests.py`](input_digests.py) from what fixes each vector. Every driver makes its inputs on the host before
the launch from a seed, the build's system and the command line, with a fixed number of draws per run (no draw
depends on a chip result), so no chip run is needed. Each row also carries the run's command line (`cmd`), its artifact
(`cs_<sha256>.tar.gz`) and the name of its build configuration (`build_config`: a copy of the build's
`artifact_path.json`, i.e. compile parameters, matrix files and settings, plan, written by `input_digests.py configs`;
the 354 files are in [`runs/builds/`](runs/builds)). Paths are given as `$WORK` (build and job directories), `$DATA`
(matrix files) and `$CSLC` (the SDK container's `cslc`). Vectors are hashed in the order the driver packs them
(ascending solver rows, samples for the operator / PCA): not GRG node order; the build's plan maps one to the other.

| driver | input (float32, in the order the driver packs it) | rows per run |
|---|---|---|
| `run_dld_test.py` (UP, DOWN, fused, general) | b~ = U(0,1) from `default_rng(seed + 1)` = seed 1 (±U for valued systems), on the build's b rows (UP: the sample rows; DOWN: the mutation rows; general: all rows), ascending solver rows (the driver divides by diag(L) only for `general` / `val_seed` systems: no run in the table, the general factors are prescaled files); solve k packs b~ × (1, 2, 0, 0.5, 4)[k mod 5] | one per copy the run used (`b x1` …) |
| `run_dld_test.py --rhs` | pygrgl w on the sample rows, per label of the `_rhs.npz` file | one per label |
| `run_dld_test.py --up-queries / --down-queries` | the archive's (3 × n) vectors, genotype order | one (= `runs/*_query_inputs.json`) |
| `run_mirror.py` | seed 5: the tables' first x U(0,1), then b N(0,1) on the samples, and its copies | `b0`, `b x1` … |
| `run_pca.py` | one generator, seed 2024, in the driver's order: `--check` (the n × 2 draw before its QR, two x0), power iteration one start per component per run (the row hashes the run's starts concatenated), Lanczos start and replay start per run (`--lanczos-seed`: one vector), `--orth` (seed 77), `--time-iters`, `--prof-steps` | one per role |

Checks (column `checks`, every run): K against the artifact and the log (440 of 440), the b rows and the seed against
the log's `rhs:` line (339 of 339), the samples against the log (89 of 89), the printed `LANCZOS_START` hashes (5 jobs,
equal), the query vectors against the recorded digests (9 of 9), no matrix or outputs file modified after its run,
and for PCA / operator / fused runs the weights file and its SHA-256 (the operator's D, not an input vector).

Checked on the simulator (`input_check/`, SDK 2.10.1): [`draw_log.py`](draw_log.py) runs an unmodified driver and
hashes every draw and every vector it packs for the device. On five small builds (UP, DOWN, a valued general factor
(lap2d 30, a prescaled file: the ± signs), a
stored-once PCA job with `--check`, 2 power runs, 2 Lanczos runs, `--orth`, `--time-iters`, `--prof-steps`, and the
operator) every packed vector equals `input_digests.py expect`, the PCA job's 18 in order. The one extra pack (DOWN,
`run_dld_test.py:189`) is the host-only thread calibration (`default_rng(0)` into a host buffer, never sent).

Limits:
- Generator: the drivers ran in the worker's `cs_python`, the recompute in the SDK 2.10.1 container
  (numpy 1.25.0). The N(0,1) stream is confirmed by the five `LANCZOS_START` hashes printed on the worker; the
  U(0,1) stream (solves, operator) has no worker-printed hash (numpy's algorithm unchanged since 1.17).
- Not inputs: the vectors after the first in iterate modes (`opr`, `itr`, power and Lanczos steps) are wafer outputs.
- The two `--check` vectors after numpy's QR are hashed as their raw draw (LAPACK bits can depend on the CPU).
- No simulator case for `--rhs` (3 runs: the `_rhs.npz` file's labels; every copy of each file
  has the same md5) or for fused systems through `run_dld_test.py` (8 runs: the same U(0,1) and ± draws on the
  fused system's b rows, checked against the log's `rhs:` line).
- Runs before the freeze are not in the table; a new run is added by
  `input_digests.py scan` + `digest`.

```bash
$CS_PYTHON input_digests.py scan --logs <launch logs dir> --since 20261213 --roots <build dirs ...> --out runs.jsonl
$CS_PYTHON input_digests.py digest --runs runs.jsonl --tree <tree>/trsv/dld --out input_digests.tsv
$CS_PYTHON input_digests.py configs --runs runs.jsonl --out builds
```
