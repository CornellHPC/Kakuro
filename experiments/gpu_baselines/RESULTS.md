# GPU baselines

Mikado's GPU operator on one Perlmutter node (A100-SXM4-40GB), against the wafer: single products, operator
correctness, 30-PC PCA with the wafer's Lanczos and power iteration, four GPUs, Mikado's own PCA, energy and
preprocessing. Scripts in [`a100/`](a100/). The GH200 (DeltaAI) scripts are in [`gh200/`](gh200/) (REPRODUCE.md §10);
their results are not in this tree.

Every number below is from a job log or record (the raw records are not in this tree).
Times are wall-clock on the stated node. Nothing here is a wafer measurement; wafer figures come from the CS-3
records and are labeled as such (§ Wafer constants used). GPU jobs ran on one `gpu&hbm40g` node, one GPU in use except the
4-GPU runs.

## Summary

- **Single products.** Mikado v0.2 (grg-spmv `98e9cc2`) on an A100-SXM4-40GB
  with `evaluate.py` defaults (A resident, CUDA-graph capture, vectors on the GPU) takes **12.83 ms** for one chr1 400k
  UP product in FP64 with CUDA 13.2's cuSPARSE (3 runs × 10 sweeps, run means 12.82–12.85 ms), **9.21 ms** in FP32.
  CUDA 13.0's cuSPARSE: 12.18 ms; the newest cuSPARSE (12.9.8.2): 13.74 ms. Other paths: host-vector
  modes 49–52 ms, cuSPARSE SpSV 30.0 ms, k = 2 (`--force-spmm`) 64.5–75.0 ms.
  Where the 12.8 ms goes on a 63-level graph: 427 dependent cuSPARSE calls (one per non-empty level block) plus 62 output gathers
  per product. The GPU is busy ≈ 98 % of the sweep: ≈ 76 % SpMV, ≈ 24 % writing the 17.1 M mutation outputs. One sweep
  moves 8.87 GB of DRAM traffic (≈ 45 % of peak bandwidth averaged over the sweep). The large blocks run at ≈ 50 % of
  DRAM peak; the 189 tiny blocks and the 427 partition kernels are latency-bound. Not launch-bound (capture removed the
  gaps). 12.83 ms ÷ the wafer's 0.169 ms kernel = **76×** (FP32: 54×); ÷ the wafer's 8.15 ms complete solve in solver order
  = **1.57×** (FP32: 1.13×).
- **FP32 products.** chr1 400k UP 9.21 ms vs 12.83 ms FP64 (−28 %); DOWN 11.87 vs 16.06; chr21 UP 3.02 vs 3.67;
  chr1 1M UP 12.61 vs 16.94 (CUDA 13.2).
- **Input shape (k = 1).** Mikado accepts only a 2-D (k, n_in) input (a 1-D
  input raises ValueError in both its paths); its (1, n_in) k = 1 product runs cuSPARSE's SpMV kernels
  (`csrmv_v3_kernel` / `_transpose_kernel`) under every plan preset and takes 11.4–14.3 ms UP, 15–19 ms DOWN (chr1 400k
  FP64, CUDA 13.2 and 13.0), float64 check passes. Mikado's eager copy-mode path: UP 52.9 / DOWN 28.4 ms (same SpMV
  kernels + 137 MB of UP results to the host per call); device-resident: UP 11.8 / DOWN 15.5 ms.
- **Operator correctness (affects any GPU Lanczos number): Mikado's k = 1 cuSPARSE operator now and then returns a wrong
  product inside an iterative loop**, depending on the cuSPARSE version. CUDA 13.0's 12.6.2.49: 7–11 of 128
  Lanczos steps on chr21 (up to 3.8e-4 relative), residuals stall at 1e-6…1e-4. CUDA 13.2's 12.7.10.1: none on chr21;
  on chr1 one step in 4 of 6 runs (≤ 3.3e-6). 12.9.8.2 (PyPI wheel): none in 9 runs on two graphs. Isolated calls
  were always right. It persists on Mikado's eager path without CUDA graphs (13.0: 8 and 9 of 128 steps, up to 8.8e-6),
  so it is not the graph capture; cuSPARSE itself vs how Mikado drives it (shared workspace, streams) is not separated.
  Mikado's README already warns ("cuSparse precision error" before CUDA 13.3.1); its `--force-spmm` (k = 2) avoids it
  at 5–6× the time. The Lanczos and energy times use 13.2 (fastest; each set's last timed run verified in float64) and are repeated
  with 12.9.8.2. 12.9.8.2 is 3–54 % slower per product and 4–36 % per PCA here (run with the CUDA 13.0 toolkit
  and the venv's nvJitLink around it), so its slowdown may not be the library's own.
- **Lanczos PCA: 30 PCs on the GPU with the wafer's algorithm and stopping rule** (Ritz estimate ≤ 1e-6, checked every 32
  steps; every run stops at **96 steps, as on the wafer**; boundary = host start vector → 30 Ritz vectors in host
  memory, as the wafer's; operator load excluded). GPU mean of 3 timed runs, CUDA 13.2 (fastest) / 12.9.8.2 (no wrong
  product seen), against the wafer's runs from the same start (mean of 10):
  chr21 **0.76 / 0.90 s FP64, 0.65 / 0.68 s FP32** vs wafer 36.7 ms (FP64 GPU 20.8× / 24.4×);
  chr1 400k **2.71 / 3.67 s FP64, 1.88 / 2.43 s FP32** vs 59.7 ms (45.4× / 61.5×);
  chr1 1M **3.82 / 5.19 s FP64, 2.62 / 3.35 s FP32** vs 95.2 ms (40.1× / 54.5×).
  FP64: all 30 pairs at relative residual ≤ 1e-6 (float64 check). FP32: chr1 400k 30/30, chr21 10/30 (max 4.5e-6),
  chr1 1M 21–22/30 (max 3.0e-6); all pass the wafer's own gate (1e-5).
- **FP32 orthogonality (wafer's CGS2 Lanczos, 96 steps, no restart).** With tree-ordered FP32 sums on the GPU, max
  |QᵀQ − I| stays ≤ 2.1e-7 on all three graphs; with sequential FP32 dots (host emulation) 2.2e-6 (chr21), 3.1e-6
  (chr1), 1.7e-5 (chr1 1M). Either way it is set mostly within the first 32 steps and grows by at most 1.33× from step 32 to step 96. Ritz values agree with
  float64 to 1e-7–1.5e-6 relative from step 64–80 on; residuals at 96 steps are 8e-7–5e-6. The wafer's summation order
  differs from both variants, so these do not reproduce its rounding.
- **GPU power-iteration PCA (the wafer's algorithm and settings, Mikado's operator, 1 A100, CUDA 13.2):** all 30
  components converge; FP64 32.6 s (4,256 steps) / 104.5 s (3,784) / 124.2 s (3,192) against the wafer's mean of 10
  runs 0.889 s (3,480–5,392 steps) / 1.995 s (3,520–5,632) / 2.334 s (3,216–3,872): **36.7× / 52.4× / 53.2×** (FP32
  29.8× / 36.4× / 35.9×); per step, where the step counts do not enter, **37× / 61× / 58×** FP64 (FP32 31× / 43× / 40×);
  residuals ~1e-3 on both, set by the stopping rule; chr21 and chr1 400k each found one near-degenerate pair
  in swapped order (matched λ error <= 1.3e-4).
- **4 A100s (one node), 30-PC Lanczos:** four independent PCAs at once run at their 1-GPU speed (−0.6 … 0.0 %): no
  faster PCA, 4× the throughput. Node energy per FP64 PCA with all four busy: 187 / 777 / 1,121 J (chr21 / chr1 400k /
  chr1 1M); the wafer at its maximum rated 27 kW (not measured) uses 5.3× / 2.1× / 2.3× that.
- **Mikado's own PCA (defaults + its `--tol-record` procedure, FP64, 1 GPU):** 1.47 / 4.72 / 6.45 s for 30
  components, residuals <= 6.4e-8, all 30 at 1e-6; 40× / 79× / 68× the wafer's Lanczos, on the diploid-
  individual problem and a much tighter tolerance. Each timed run is its own process (evaluate.py). `--force-spmm` 3.6–3.9× slower. FP32 not run (Mikado's PCA asserts float64; its products run FP32).
- **What Mikado supports.** Several GPUs = whole chromosomes on separate GPUs (`--device-map`), summed into one
  genome-wide operator; one chromosome never spans two GPUs. Its PCA = grapp `PCs`: `eigsh` (cupyx thick-restart
  Lanczos on the GPU with `--native`, SciPy ARPACK on the host otherwise) on the standardized X X^T of diploid
  individuals, float64 only (the PCA; its products also run FP32); LOBPCG and ProPCA also in the code. Its README blames the k = 1 errors on cuSPARSE and
  recommends `--force-spmm` below CUDA 13.3.1.
- **Energy (GPU measured: node by `pm_counters`, the busy GPU by `pm_counters` and NVML; wafer = 27 kW maximum
  rated system power × the wafer's times, NOT measured).** Per 30-PC PCA, CUDA 13.2, FP64 / FP32: chr1 400k A100 node 1,567 / 1,132 J, board
  alone 661 / 477 J, wafer at rated power 1,611 J; chr1 1M node 2,099 / 1,510 J, board 1,002 / 697 J, wafer
  2,569 J; chr21 node 478 / 397 J, board 156 / 122 J, wafer 992 J. **At its rated 27 kW the CS-3 uses about
  as much energy per PCA as one A100 node on chr1 400k (1.03× the FP64 node) and more on chr21 (2.1×) and chr1 1M
  (1.2×)**; against the FP32 node 1.4–2.5× (chr1 400k 1.42×, chr21 2.50×, chr1 1M 1.70×); against the FP64 GPU board
  alone 2.4–6.4×. It breaks even with the FP64 node at 26 kW (chr1 400k), 22 kW (1M), 13 kW (chr21). With 12.9.8.2
  (slower GPU) the node uses more: chr1 400k 2,097 J (wafer 0.77×).
  Per UP product: wafer kernel 4.6 J (chr1) vs node 6.3 J / board 2.7 J; the wafer's complete query (host link
  included, genotype order) is 241 J.
- **Preprocessing payoff** (computed: wafer prep times from the CS-3 records, GPU conversion
  measured here; wafer build and per-launch plan excluded). Mikado's own conversion: chr21 226 s, chr1 400k 1,318 s,
  chr1 1M 1,789 s (EPYC 7763). Wafer extra prep over that: chr21 516 s (recipe known) / 4,254 s (full search); chr1 400k ≈ 1,430 s
  (recipe known, an estimate) / 18,214 s. Break even in 30-PC PCA runs, GPU FP64 on 13.2 / 12.9.8.2: chr21 711 /
  600 (recipe), 5,862 / 4,945 (search); chr1 400k 540 / 396 (recipe), 6,874 /
  5,049 (search); chr1 1M 892 / 653 (recipe; Mikado conversion 1,789 s). In resident UP products
  (13.2 FP64): chr21 1.4 × 10⁵ / 1.2 × 10⁶; chr1 1.1 × 10⁵ / 1.4 × 10⁶.

## Environment

| item | value | source |
|---|---|---|
| GPU nodes | Perlmutter `gpu&hbm40g`, 4 × NVIDIA A100-SXM4-40GB, driver 580.196.11, power limit 400 W, SM max 1410 MHz; one GPU used per job | |
| CPU nodes | Perlmutter `cpu`, 2 × AMD EPYC 7763 (the conversion of § Preprocessing; CSR build), shared | |
| Mikado | the Mikado repository (read-only), HEAD `dfb659a`; submodules grg-spmv `98e9cc2` (Mikado v0.2), grgl `2f54604`, grapp `c49cc2e`; **no source change** | `git submodule status` |
| Python stack | NERSC `python/3.13-26.11.0` venv: numpy 2.5.4, scipy 1.18.1, cupy-cuda13x 14.2.0, torch 2.14.1+cu130 (Mikado's capture path needs torch), pygrgl 2.10 (PyPI), nvidia-ml-py | job headers |
| CUDA / cuSPARSE | three libraries, each confirmed from `/proc/self/maps`: **12.6.2.49** (`cudatoolkit/13.0`, HPC SDK 25.9), **12.7.10.1** (`cudatoolkit/13.2`, HPC SDK 26.5), **12.9.8.2** (PyPI `nvidia-cusparse` wheel, newest; loaded through a `CUDA_HOME` that holds only it, with `cudatoolkit/13.0` and the venv's nvJitLink around it). Mikado's ffi resolves `libcusparse` from `CUDA_HOME` first. torch's own cuSPARSE 12.6.3.3 is also mapped but not called by Mikado | `CUSPARSE_LOADED` lines of the glitch jobs' logs |
| inputs | Mikado's `{chr1,chr21}.grg_spmv` artifacts of the 400,000-haplotype graphs and `chr1.grg_spmv` of the 1,000,000-haplotype graph (1,000,000; 4,263,470,469 B; the same graph as the wafer's 1M runs: 46,026,894 nodes, 468,916,211 edges, 20,769,289 mutations) | |

Deviations from the Mikado Docker image (`docker_images/mikado/Dockerfile`): the image uses CUDA 13.3.1, Ubuntu 26.04,
Mikado `054a0af`, pygrgl built from `2f54604`. Here: CUDA 13.0 / 13.2 toolkits and the 12.9.8.2 wheel (13.3.1 is not
on Perlmutter), PyPI pygrgl 2.10, torch 2.14.1+cu130.

Graph shapes from the artifact headers (`scan_grg_spmv`):

| graph | haplotypes | mutations | nodes | edges | levels | non-empty level blocks (= cuSPARSE calls per product) |
|---|---:|---:|---:|---:|---:|---:|
| chr21 400k | 400,000 | 2,502,559 | 6,088,637 | 91,467,812 | 50 | 305 |
| chr1 400k | 400,000 | 17,083,232 | 32,951,213 | 309,717,578 | 63 | 427 |
| chr1 1M | 1,000,000 | 20,769,289 | 46,026,894 | 468,916,211 | 66 | 470 |

## What Mikado supports (read from its source, no run)

Source: Mikado's source tree (grapp, grg-spmv 98e9cc2, `benchmark/`).

- **Several GPUs = one chromosome per GPU, summed into one genome-wide operator.** `load_grg_spmv_multi` loads one
  `.grg_spmv` file per chromosome; `_load_cusparse_multi` groups the files by the device the `--device-map` JSON gives
  each chromosome (`benchmark/configs/device_map_{1,2,4}.json`: chromosome -> `cuda_device`), one lock per device
  (products of chromosomes on one GPU serialize). `MultiCuPyStdXXTOperator._matmat` (grapp `linalg/ops_cupy.py`)
  submits each chromosome's product to a gated thread pool (`GRGGatedSched`, `threads` workers), so chromosomes on
  different GPUs run at the same time, then sums the parts on the first GPU. One chromosome's graph is never split
  across GPUs; the README: "Always use `device_map_1.json` when only a single chromosome is used". So for one
  chromosome (every graph here) Mikado uses one GPU.
- **Mikado's own PCA** = grapp `linalg.PCs` (`benchmark/examples/pca/grapp_cusparse.py`, `evaluate.py -a pca -b
  cusparse`): eigensolver `eigsh` on the standardized `X X^T` of **diploid individuals** (`haploid=False`: n/2
  rows, dosages 0/1/2), `which="LM"`, default 10 components, `tol=0`. With `--native` (the evaluate.py default, with
  `--capture`) it is cupyx `eigsh` = thick-restart Lanczos on the GPU (cupy 14.2.0: `ncv = min(max(2k, k+32), n-1)`,
  `maxiter = 10 n`, `tol=0` -> machine epsilon on the absolute residual estimate); without `--native` it is SciPy's
  ARPACK `eigsh` on the host with GPU products (`tol=0` = relative machine precision). The README's procedure for a
  native run passes `--tol-record <a non-native run's record>`, so the GPU stops at eps x lambda_1. Other solvers in the
  code: `-a pca_lobpcg` (LOBPCG, `--maxiter`), `PCs(use_pro_pca=True)` (ProPCA). It asserts float64 eigenvectors.
- **README on the k = 1 error:** "`--force-spmm` ... use k=2 even when computing k=1 cases, to remedy the cuSparse
  precision error. **For CUDA >= 13.3.1 it should be turned off.**" (`evaluate.py` default: off). That is the
  authors' own attribution of the wrong k = 1 products in § Operator correctness to cuSPARSE, fixed in CUDA 13.3.1 by
  their account; for CUDA 13.2 it implies `--force-spmm` on.

## Single products (k = 1)

### Mikado `evaluate.py` defaults, three cuSPARSE versions (k = 1, 3 warmup + 10 timed sweeps per run)

Command (per cell): `python evaluate.py -a kernel -b cusparse -d <grg_spmv> --device-map configs/device_map_1.json
--runs 3 --record <jsonl> -- --direction <up|down> --k <1|2> --dtype <float64|float32>`. Cells: mean of the run
means (ms); range of run means in parentheses where 3 runs were taken.

| graph | dir. | dtype | 12.6.2.49 (CUDA 13.0) | **12.7.10.1 (CUDA 13.2)** | 12.9.8.2 (wheel) |
|---|---|---|---:|---:|---:|
| chr21 400k | UP | FP64 | 3.424 (1 run) | **3.672** (3.625–3.712) | 3.793 (3.781–3.814) |
| chr21 400k | UP | FP32 | 3.049 (1 run) | **3.020** (2.991–3.037) | 3.161 (3.137–3.175) |
| chr21 400k | DOWN | FP64 | — | **4.322** (4.313–4.328) | 5.498 (5.463–5.550) |
| chr21 400k | DOWN | FP32 | — | **3.599** (3.596–3.602) | 4.090 (3.917–4.220) |
| chr1 400k | UP | FP64 | 12.18 (12.07–12.35) | **12.832** (12.816–12.846) | 13.736 (13.346–14.162) |
| chr1 400k | UP | FP32 | 9.03 (8.87–9.18) | **9.212** (9.192–9.240) | 10.043 (10.003–10.067) |
| chr1 400k | DOWN | FP64 | 16.00 (1 run) | **16.058** (15.703–16.650) | 24.517 (24.344–24.835) |
| chr1 400k | DOWN | FP32 | 12.04 (1 run) | **11.872** (11.714–12.023) | 16.571 (16.508–16.661) |
| chr1 1M | UP | FP64 | 16.19 (1 run) | **16.943** (16.292–17.712) | 18.631 (18.256–18.945) |
| chr1 1M | UP | FP32 | 12.17 (1 run) | **12.614** (12.193–12.825) | 13.625 (13.024–13.927) |
| chr1 1M | DOWN | FP64 | — | **22.609** (22.466–22.692) | 34.850 (34.585–35.117) |
| chr1 1M | DOWN | FP32 | — | **16.224** (15.637–16.630) | 22.859 (22.766–22.985) |
| chr1 400k | UP, k = 2 (`--force-spmm`) | FP64 | 64.47 (64.34–64.69) | 75.04 (1 run) | 74.92 (1 run) |
| chr1 400k | UP, k = 2 | FP32 | — | 60.73 (1 run) | 60.06 (1 run) |

Another node gave chr1 UP FP64
12.82 ms on 13.2 (run means 12.80–12.84) and 13.95 ms on the wheel (13.79–14.15; FP32 10.11). Different nodes per
job; chr1 UP FP64 on 13.0 varied 12.07–12.35 ms across jobs.

### FP32 (no code change)

Mikado's kernel benchmark has a `--dtype float32` path (`examples/kernel/cusparse.py`); no change was needed.
CUDA 13.2: chr1 400k UP FP32 9.21 ms vs FP64 12.83 ms (−28 %); DOWN 11.87 vs 16.06 (−26 %); chr21 UP 3.02 vs 3.67;
chr1 1M UP 12.61 vs 16.94 (table above). Lanczos in FP32: −14 % (chr21) to −32 % (chr1 1M) of the FP64 time (§ Lanczos PCA).

### Input shape and cuSPARSE plan presets (k = 1)

`rhs_shape_test.py` on one A100-SXM4-40GB, chr1 400k, FP64, k = 1,
the protocol of the version table (3 runs x (3 warmup + 10 timed sweeps)); kernel summaries from nsys.

- **Mikado accepts only the 2-D shape.** A 1-D (n_in,) input raises in both of its paths: captured + GPU-native
  ("ValueError: matmul(): input (input) shape mismatch: expected k <= 1 with trailing dims (400000,), got
  (400000,)") and eager ("ValueError: matmul() only supports two-dimensional numpy arrays as input."). (1, n_in) is
  its k = 1 input, and the one the 12.8 ms above already used (`examples/kernel/cusparse.py` draws `(k, cols)`).
- **Routine:** Mikado's ffi binds only `cusparseSpMM`; with one dense column cuSPARSE runs its SpMV kernels,
  `csrmv_v3_kernel` (UP) and `csrmv_v3_transpose_kernel` (DOWN), 427 calls per product (+ `csr_partition_kernel`,
  `vector_scalar_multiply_kernel`), for every plan preset of grg-spmv (dense operand ROW or COL, op_b N or T), on
  CUDA 13.2 and 13.0. No SpMM kernel at k = 1 in any of the 12 traces.
- **Float64 check passes for every shape that runs:** each plan's output against Mikado's default plan on the same
  random input, max relative difference <= 3.3e-16 (UP) / <= 1.04e-15 (DOWN); UP and DOWN of ones are exact integers
  and identical across plans (sum 65,107,933,981 both ways).

| chr1 400k, FP64, k = 1, input (1, n_in) | UP (ms) | DOWN (ms) |
|---|---:|---:|
| Mikado `matmul`, captured + GPU-native (evaluate.py defaults), CUDA 13.2 | 11.76 (11.40–12.46) | 15.47 (15.05–16.27) |
| Mikado `matmul`, eager, host (numpy) vectors, CUDA 13.2 | 52.92 (52.78–53.07) | 28.42 (28.31–28.55) |
| grg-spmv runtime (`prepare_matmul_cuda`, device-resident), plan `shared-csr` (= Mikado's), CUDA 13.2 | 13.34 (13.11–13.80) | 18.23 (17.70–19.13) |
| same, plan `exhaustive-best` (dense operand COL), 13.2 | 13.52 (13.15–14.26) | 17.86 (17.67–18.26) |
| same, plan `shared-csr-reinterpret` (op_b T), 13.2 | 13.48 (13.13–14.17) | 18.25 (17.85–19.00) |
| same, `shared-csr` / `exhaustive-best` / `reinterpret`, CUDA 13.0 | 13.16 / 13.32 / 13.34 | 17.21 / 17.56 / 17.64 |

Mean of the 3 run means (range of run means). Timers: `matmul` rows time the call plus a device synchronize; runtime
rows time the input copy, the product and a synchronize (`scripts/bench/run.py`).

Where the eager copy-mode time goes (nsys, 13 calls each = 3 warmup + 10 timed;
per-call copies from the CUPTI memcpy table):
the same SpMV kernels as the captured path (`csrmv_v3_kernel` / `csrmv_v3_transpose_kernel`, 427 per call), and per
call one copy of the 17.08 M-value mutation vector: UP its 136.7 MB result device-to-host (13 copies, 16.5 ms each),
DOWN its 136.7 MB input host-to-device (6.6 ms each); the 3.2 MB sample vector goes the other way (UP 0.15 ms, DOWN
0.22 ms). Everything else in the trace (2.0 GB host-to-device, 1,198 `cudaMalloc`, 24 `cudaHostAlloc`) is the one-time
matrix load. Under nsys: UP 51.78 ms, DOWN 29.87 ms per call (captured, device-resident: 11.76 / 15.47 ms); the UP
copy explains 16.5 of the ≈ 40 ms difference; the eager path (no graph capture) runs 1,281 kernel launches per call.

In Mikado the (1, n_in) RHS is the only k = 1 shape it accepts; it
runs the SpMV kernels and takes 11.4–14.3 ms UP on this A100 whatever the dense layout.

### Launch modes (chr1 400k UP, CUDA 13.0)

| mode | flags | FP64 mean (ms) | FP32 mean (ms) |
|---|---|---:|---:|
| evaluate.py default: capture + GPU-native vectors | (none) | 12.18 (3 runs) | 9.03 (3 runs) |
| capture, host (numpy) vectors | `--no-native` | 51.81 | — |
| eager cuSPARSE, host vectors (= `cusparse.py` run directly without flags) | `--no-capture` | 49.15 | 29.12 |

Other paths (chr1 400k UP unless noted):

| path | FP64 (ms) | FP32 (ms) |
| --- | ---: | ---: |
| Mikado's pure cuSPARSE SpSV on M = I − A (`-a kernel -b trsv`, k = 1, CUDA 13.0), all 32.95 M node values; UP | 30.05 | 25.02 |
| same, DOWN | 23.14 | 19.11 |
| same, chr21 UP / DOWN | 10.69 / 3.60 | 8.70 / 2.66 |

SpSV: mean of 3 runs × 10 solves (run means: chr1 UP FP64 29.87–30.33); one-time analysis 163 ms (chr1 UP) /
268 ms (DOWN), buffer 6.09 GB (FP64); CSR built in 193 s, 20.4 GB peak (4.24 GB file).
The binary's residual check printed 0.

**All configurations:** device-resident level-blocked SpMM 12.2–13.7 ms (by library); SpSV 30.0 ms; host-vector
modes 49–52 ms; k = 2 60–75 ms (input shapes: the test above).

### Where the 12.8 ms goes (nsys, default mode; traced times are not quoted as results)

From the nsys GPU trace of chr1 UP FP64 (CUDA 13.0; the 13.2 and wheel traces have the same kernels per call):
- One UP product = 427 cuSPARSE SpMM(k=1) calls, each three kernels (`csr_partition_kernel`, `vector_scalar_multiply`,
  `csrmv_v3_kernel`), plus 62 `cupy_take` + 62 `cupy_scatter_update` (mutation selector per level) and one copy:
  1,407 kernels in 12.08 ms on 44 streams.
- **The GPU is never idle:** kernels cover 11.84 of the 12.08 ms (union of kernel intervals; idle 0.24 ms). Per sweep,
  GPU busy (union) 11.87 ms on 13.0, 12.35 ms on 13.2, 13.60 ms on the wheel; partition kernels 7.27 / 7.06 / 8.15 ms
  summed, scaling 2.19 / 2.31 / 4.06 ms, csrmv 19.70 / 19.60 / 20.26 ms.
- Summed kernel time is 31.9 ms (2.6 kernels in flight on average, ≥ 2 kernels 44 % of the time, up to 29):
  csrmv 19.7 ms, csr_partition 7.3 ms (recomputed on every call), scaling 2.3 ms.
- Every csrmv kernel maps to its block exactly (grid = ⌈nnz / 384⌉ for all 427 calls).
  Traced csrmv duration ≈ 30.8 µs per call + 21.1 µs per million nonzeros (fit over 427 calls, corr 0.91; concurrent
  kernels, so not isolated times). The largest block (dst level 1, 49.97 M nonzeros) takes 0.961 ms; the 80 blocks of
  ≥ 1 M nonzeros (89 % of the edges) 10.4 ms of summed csrmv time, the other 347 calls 9.3 ms for 11 % of the edges.
- **Two phases** (kernels attributed to levels):
  - 0 → 9.23 ms: the 427 SpMMs (with their partition and scaling kernels), GPU busy 9.21 ms of it. Levels 25–62
    (≤ 4,313 nonzeros each) run as a serial chain of 2.6–5 µs kernels, ≈ 7 µs per level.
  - 9.23 → 12.08 ms: writing the mutation outputs — 62 `cupy_take` + 62 `cupy_scatter_update` (one pair per level,
    serial) + one copy: 2.85 ms, of which scatter 1.96 ms, take 0.48 ms, copy 0.19 ms (17.08 M FP64 outputs).
- So the sweep is ≈ 76 % sparse products (each call also runs its own partition kernel, 7.3 ms summed) and ≈ 24 %
  output selection; launch gaps ≈ 2 %.
- **DRAM traffic** (Nsight Compute 2025.3, eager mode, one chr1 UP FP64 sweep, CUDA 13.0;
  ncu runs each kernel
  alone, so these are isolated-kernel times; DCGM profiling paused for the job):

  | kernels | n | summed time (ms) | DRAM read + write (GB) | GB/s | DRAM % of peak (time-weighted) |
  |---|---:|---:|---:|---:|---:|
  | csrmv (SpMV) | 427 | 14.93 | 6.71 + 0.59 | 489 | 31.5 |
  |   of which blocks ≥ 1 M nonzeros | 80 | 7.73 | 6.07 | **785** | **50.5** |
  |   of which blocks < 3,840 nonzeros | 189 | 16.6 µs each | — | — | 0.2 |
  | csr_partition | 427 | 4.78 (11.2 µs each) | 0.16 | 34 | 2.2 |
  | vector scale | 427 | 2.17 | ≈ 0 | — | 0.1 |
  | mutation output take / scatter | 62 / 62 | 0.67 / 2.07 | 0.31 / 1.10 | 458 / 530 | 30 / 34 |
  | all | 1,405 | 24.62 | **8.87** | 360 | 23.2 |

  One sweep moves 8.87 GB; over the 12.8-ms sweep that is ≈ 690 GB/s, 45 % of the A100-40GB's 1,555 GB/s. The big
  blocks are bandwidth-bound at ≈ 50 % of peak (gather-heavy: 21.9 B per nonzero); the 189 tiny blocks and the 427
  partition kernels are latency-bound. At full peak bandwidth the 8.87 GB alone would take 5.7 ms.
- **Summary:** chr1 has 63 levels and 427 non-empty level
  blocks, i.e. 427 dependent cuSPARSE calls plus 62 output gathers per product. The GPU is busy ≈ 98 % of the sweep;
  ≈ 76 % is SpMV (the large blocks at ≈ 50 % of DRAM peak, the many small ones latency-bound, each call with its own
  partition kernel), ≈ 24 % writing the 17.1 M mutation outputs. It is neither launch-bound (graph capture removed
  the gaps) nor at the DRAM roofline.

## Operator correctness and the k = 1 glitch

`check_ops.py`: Mikado's k = 1 graph (twice), its k = 2 graph
(the `--force-spmm` remedy), against pygrgl 2.10's float64 CPU traversal of the `.grg`, for normal, all-ones and
small-integer inputs.

| graph | toolkit | dtype | UP rel. error (k=1 / k=2) | DOWN rel. error (k=1 / k=2) | integer inputs |
|---|---|---|---|---|---|
| chr21 | 13.0 | FP64 | 1.0e-15 / 1.0e-15 | 6.8e-16 / 7.0e-16 | exact |
| chr21 | 13.0 | FP32 | 2.1e-7 / 2.1e-7 | 3.8e-7 / 2.6e-7 | exact |
| chr21 | 13.2 | FP64 | 1.0e-15 / 1.0e-15 | 7.7e-16 / 7.2e-16 | exact |
| chr21 | 13.2 | FP32 | 2.1e-7 / 2.0e-7 | 4.6e-7 / 3.1e-7 | exact |
| chr1 | 13.0 | FP64 | 7.7e-16 / 7.7e-16 | 6.1e-16 / 6.1e-16 | exact |

Repeated k = 1 calls differ only at rounding level (max 1.4e-12 absolute; summation order is not deterministic).
pygrgl's CPU product (one call, FP64): chr21 0.8–0.9 s, chr1 3.6–3.7 s.

Repeated calls (`repeat_test.py`, chr21, CUDA 13.0, standardized operator K = G D Gᵀ):

| k | dtype | K x, same x, vs CPU FP64 (calls, max rel.) | Gᵀ x, same x, vs CPU (calls, max) | K x twice on 150 / 80 fresh inputs (max rel. diff) |
|---|---|---|---|---|
| 1 | FP64 | 300, 6.7e-15 | 300, 1.1e-15 | 4.8e-15 |
| 2 | FP64 | 300, 1.5e-14 | 300, 1.1e-15 | 6.5e-15 |
| 1 | FP32 | 150, 1.9e-6 | 150, 2.3e-7 | 3.0e-6 |
| 2 | FP32 | 150, 3.3e-6 | 150, 2.6e-7 | 2.7e-6 |

No call returned a wrong result in this pattern.

**But inside a Lanczos loop the captured k = 1 operator is intermittently wrong** (`glitch_test.py`,
chr21, FP64, CUDA 13.0 cuSPARSE 12.6.2.49):
- Mode `double` (each step calls K twice on the same input): **9 of 128 steps** gave two results that differ, by
  1.4e-7 to **3.8e-4** relative (steps 10, 48, 64, 71, 72, 88, 89, 96, 109). In isolation (above) 0 of 450 pairs did.
- Every mode shows the effect: the recurrence, recomputed afterwards with fresh (correct) products, holds to
  ≈ 3e-8 absolute until one step, then carries a fixed coefficient of 1–650 along that step's basis vector at every
  later step (`along_basis_max`). First bad step: 3 / 10 / 7 / 27 / 5 in five runs of the same seed (plain, double,
  device-synchronized with a fresh input copy, host-side float64 arithmetic with the GPU operator, plain again).
- Consequence: the Ritz pairs' true residuals stall at 1e-6…1e-4 (max over 30: 8.5e-6, 2.6e-5, 1.0e-4, 1.2e-5,
  2.5e-5 at 96 steps) although the Lanczos estimates say ≤ 6e-10, and the floor differs from run to run. The basis
  stays orthonormal (max |QᵀQ − I| = 3e-15), and fresh K q_j on the GPU equals pygrgl's CPU product to 6–9e-16
  (`lanczos_diag.py`), so the error is in some calls, not in the algorithm or the stored basis.
- Mikado's eager path (no CUDA graph), the same 13.0 chr21 test:
  **it persists without graphs**: eager `double` runs had 8 and 9 of 128 steps with differing results (max
  8.8e-6, 5.1e-6 relative), true residuals at 96 steps 1.6e-6, 5.4e-7, 1.7e-6 (plain run); the captured control in
  the same job: 11 and 7 steps (max 2.1e-5, 1.8e-4), residuals 3.0e-6, 1.9e-6, 7.5e-6.
  So it is not the CUDA-graph capture. Whether it is cuSPARSE 12.6.2.49 itself or how Mikado drives it (one shared
  runtime / workspace per device, streams) is not separated; the version dependence (table below) points at the library.
- Mikado's README: "`--force-spmm` … use k=2 even when computing k=1 cases, to remedy the cuSparse precision error.
  For CUDA >= 13.3.1 it should be turned off."

**By library** (`glitch_test.py`, FP64, 128 steps, captured graphs; the loaded library read from `/proc/self/maps`;
"double" runs call K twice per step and count steps whose two results differ by > 1e-13 relative):

| cuSPARSE | k | graph | runs | steps with differing results, per run (max rel.) | max true resid. of 30 at 96 steps |
| --- | --- | --- | --- | --- | --- |
| 12.6.2.49 (13.0) | 1 | chr21 | 5 + 3 | 9; 7, 8 (max 3.8e-4); every run corrupted | 3.3e-6 … 1.0e-4 |
| 12.6.2.49 (13.0) | 2 (`--force-spmm`) | chr21 | 3 | 0, 0 (max 4.0e-15) | 5.8e-10 |
| 12.7.10.1 (13.2) | 1 | chr21 | 3 | 0, 0 (max 1.1e-15) | 5.8e-10 |
| 12.7.10.1 (13.2) | 1 | chr1 | 3 | 1, 1, 1 (4.4e-7, 3.3e-6, 1.3e-7) | 1.1e-7, 8.5e-7, 4.1e-13 |
| 12.7.10.1 (13.2) | 1 | chr1, after 500 FP32 products in the process | 3 | 0, 1, 0 (7.6e-8) | 2.5e-8, 3.7e-9, 4.1e-13 |
| 12.9.8.2 (wheel) | 1 | chr21 | 3 | 0, 0 (max 1.2e-15) | 5.8e-10 |
| 12.9.8.2 (wheel) | 1 | chr1 | 3 + 3 (with the FP32 preload) | 0 in all 6 (max 1.1e-15) | 4.1e-13 |

With a correct operator the true residuals equal the Lanczos estimates (chr21 5.8e-10, chr1 4.1e-13 at 96 steps).
The one other sign of the 13.2 glitch in the timed runs of § Lanczos PCA: the float64 reference Lanczos inside the chr1 FP32 process
reached only 2.9e-7 (other processes: 4.1e-13); the FP32 runs of that process passed regardless.

## Lanczos PCA (30 PCs, the wafer's algorithm)

`gpu_lanczos.py` runs the wafer's algorithm (`trsv/dld/dld_pca.lanczos_host` reorth 6: first projection on q_{j−1},
q_j, second on every q_i, mean removed in both passes, β by Pythagoras), checks every 32 steps (as the wafer's
32-step launches), stops when the Ritz estimate β_k|e_kᵀs_i|/θ_i ≤ 1e-6 for the top 30, basis cap 135, host float64
tridiagonal solve, Ritz vectors V = Q S copied to host memory. Operator P G D Gᵀ P on haplotypes (P = centering) with
D = 1/(2p(1−p)) per mutation (standardized, as in the wafer's runs; p from one FP64 UP of ones). Start vector: seed
2024, normal. Port check against `dld_pca.lanczos_host(reorth=6, f32ops=True)` (n = 800 synthetic
operator, 64 steps): alpha identical, beta within 9.4e-7 on values up to 30 (sqrt in float32 here, float64 there),
Ritz values within 1e-8.

Per row: 1 untimed + 3 timed runs in one process (`--reps 3 --warmup 1`); the last timed run is verified in float64:
relative residual ‖K v − θ v‖ / (|θ| ‖v‖) of each pair with Mikado's FP64 operator, and eigenvalues against a float64
reference Lanczos (tol 1e-10). Timing boundary: host start vector → 30 Ritz vectors in host numpy (the wafer's
`pca_s` in `trsv/dld/run_pca.py` `lanczos_run` covers the same span). Loading the operator (`load_grg_spmv_multi` + capture) is excluded: chr21 5–12 s, chr1 8–10 s,
chr1 1M 10–19 s (`load64_s` of the twelve processes in the table), plus 1.2–7.1 s (`load32_s`) in the processes that also load the FP32
operator. The first run in each process is listed too (the chr21 FP32
13.2 one includes CUDA JIT). Table generated by
`make_tables.py lanczos` from the jobs' records.

| graph | cuSPARSE | dtype | steps | total s (3 timed runs) | mean s | first run in process (s, untimed) | ms/step | Ritz + readout s | max resid. (last run) | ≤ 1e-6 | max λ rel. vs FP64 ref. | wafer 96 steps (s) | GPU / wafer |
| --- | --- | --- | ---: | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | --- | --- |
| chr21 400k | 13.2 (12.7.10.1) | FP64 | 96 | 0.7665 / 0.7643 / 0.7565 | **0.762** | 0.7777 | 7.66–7.73 | 0.021–0.024 | 5.80e-10 | 30/30 | 2.0e-15 | 0.0367 | 20.8× |
| chr21 400k | 13.2 (12.7.10.1) | FP32 | 96 | 0.7003 / 0.6364 / 0.6260 | **0.654** | 3.2582 | 6.39–7.16 | 0.012–0.013 | 4.39e-06 | 10/30 | 5.1e-07 | 0.0367 | 17.8× |
| chr21 400k | wheel 12.9.8.2 | FP64 | 96 | 0.9072 / 0.8933 / 0.8907 | **0.897** | 0.8989 | 9.05–9.18 | 0.022–0.026 | 5.80e-10 | 30/30 | 3.6e-15 | 0.0367 | 24.4× |
| chr21 400k | wheel 12.9.8.2 | FP32 | 96 | 0.6843 / 0.6809 / 0.6804 | **0.682** | 0.7664 | 6.98–7.00 | 0.010–0.012 | 4.46e-06 | 10/30 | 4.2e-07 | 0.0367 | 18.6× |
| chr1 400k | 13.2 (12.7.10.1) | FP64 | 96 | 2.7480 / 2.6940 / 2.6866 | **2.710** | 2.6875 | 27.73–28.36 | 0.024–0.025 | 4.07e-13 | 30/30 | 3.6e-15 | 0.0597 | 45.4× |
| chr1 400k | 13.2 (12.7.10.1) | FP32 | 96 | 1.8853 / 1.8795 / 1.8814 | **1.882** | 1.9375 | 19.45–19.49 | 0.010–0.014 | 8.08e-07 | 30/30 | 5.0e-07 | 0.0597 | 31.5× |
| chr1 400k | wheel 12.9.8.2 | FP64 | 96 | 3.6663 / 3.6666 / 3.6689 | **3.667** | 3.6650 | 37.96–38.01 | 0.020–0.022 | 4.07e-13 | 30/30 | 2.9e-15 | 0.0597 | 61.5× |
| chr1 400k | wheel 12.9.8.2 | FP32 | 96 | 2.4587 / 2.4259 / 2.4171 | **2.434** | 2.5151 | 25.05–25.48 | 0.012–0.013 | 8.99e-07 | 30/30 | 4.9e-07 | 0.0597 | 40.8× |
| chr1 1M | 13.2 (12.7.10.1) | FP64 | 96 | 3.8252 / 3.8134 / 3.8182 | **3.819** | 3.8522 | 39.22–39.33 | 0.048–0.050 | 4.38e-12 | 30/30 | 6.2e-15 | 0.0952 | 40.1× |
| chr1 1M | 13.2 (12.7.10.1) | FP32 | 96 | 2.6297 / 2.6071 / 2.6088 | **2.615** | 2.6912 | 26.91–27.14 | 0.024–0.025 | 2.74e-06 | 22/30 | 8.4e-07 | 0.0952 | 27.5× |
| chr1 1M | wheel 12.9.8.2 | FP64 | 96 | 5.1835 / 5.1847 / 5.1903 | **5.186** | 5.1983 | 53.54–53.62 | 0.042–0.045 | 4.38e-12 | 30/30 | 4.7e-15 | 0.0952 | 54.5× |
| chr1 1M | wheel 12.9.8.2 | FP32 | 96 | 3.3511 / 3.3451 / 3.3548 | **3.350** | 3.4170 | 34.61–34.70 | 0.022–0.024 | 2.97e-06 | 21/30 | 9.1e-07 | 0.0952 | 35.2× |

All runs stop at 96 steps (checks at 32 / 64 / 96), as every fixed-start wafer run does. Wafer times: the fixed-start
jobs' mean of 10 runs (§ Wafer constants used); their fastest runs (chr21 33.3 ms, chr1 400k 56.9 ms, chr1 1M
89.9 ms) would raise the ratios by 5–10 %. The FP32 rows miss 1e-6 on chr21
and chr1 1M; the cause is not separated. On chr21 it is the GPU's FP32 operator (K x vs float64 up to 1.9e-6;
the host variant of § FP32 orthogonality, which rounds an FP64 product to FP32, passes 30/30). On chr1 1M the host variant does
worse (7/30) than the GPU (19–22/30). All FP32 runs pass the wafer's own verdict gate (`--lz-gate`, 1e-5).

## FP32 orthogonality of the Lanczos basis (96 steps)

Same algorithm and start as § Lanczos PCA, fixed 96 steps, no restart, FP32 throughout, two arithmetic variants per graph
(`gpu_lanczos.py <graph> --tag <tag> --dtype float32 --fixed-steps 96 --ref-tol 1e-10 --host-emulation --reps 1
--warmup 0 --out <dir>`; one process runs both): **GPU** = cuSPARSE FP32 operator, CuPy/cuBLAS FP32 reductions (tree order);
**host** = Mikado's FP64 operator with its result rounded to FP32, then numpy FP32 vector arithmetic (sequential
`sdot` order). Per step: max |QᵀQ − I| over the basis so far, the 30 Ritz values' relative error against the float64
reference, and every 32 steps the true residuals (float64 operator). CUDA 13.2 rows below.
The 12.9.8.2 runs differ slightly (e.g. chr21 GPU max |QᵀQ − I| 1.89e-7 and 11/30 at 96 steps;
chr1 1M GPU 1.99e-7 and 22/30).

| graph | variant | max \|QᵀQ − I\| at basis size 1 / 8 / 32 / 96 / 97 | max rel. error of the 30 Ritz values at step 64 / 72 / 80 / 96 | true residuals at step 96: max, ≤ 1e-6 |
|---|---|---|---|---|
| chr21 | GPU | 3.98e-9 / 1.32e-7 / 1.36e-7 / 1.81e-7 / 1.81e-7 | 9.5e-2 / 6.0e-4 / 5.3e-7 / 5.3e-7 | 4.30e-6, 10/30 |
| chr21 | host | 1.15e-6 / 1.73e-6 / 1.96e-6 / 2.17e-6 / 2.17e-6 | 9.5e-2 / 6.0e-4 / 1.2e-7 / 1.2e-7 | 8.47e-7, 30/30 |
| chr1 400k | GPU | 3.98e-9 / 1.36e-7 / 1.52e-7 / 1.61e-7 / 1.61e-7 | 5.7e-3 / 2.2e-4 / 1.8e-7 / 1.8e-7 | 8.37e-7, 30/30 |
| chr1 400k | host | 1.15e-6 / 2.19e-6 / 3.08e-6 / 3.08e-6 / 3.08e-6 | 5.7e-3 / 2.2e-4 / 2.0e-7 / 2.0e-7 | 1.03e-6, 29/30 |
| chr1 1M | GPU | 1.85e-9 / 1.03e-7 / 1.88e-7 / 2.08e-7 / 2.08e-7 | 1.0e-6 / 1.0e-6 / 1.0e-6 / 1.0e-6 | 3.19e-6, 19/30 |
| chr1 1M | host | 2.93e-6 / 1.74e-5 / 1.74e-5 / 1.74e-5 / 1.74e-5 | 1.5e-6 / 1.5e-6 / 1.5e-6 / 1.5e-6 | 5.05e-6, 7/30 |

Float64 references: chr21 104 steps, max residual 7.7e-13; chr1 400k 96 steps, 4.1e-13; chr1 1M 96 steps, 4.5e-12.

Reading: with CGS2 the loss of orthogonality is at the level of one FP32 inner product over n entries (≈ 1e-7 with
tree sums, 1e-6–1e-5 with sequential sums over 4 × 10⁵–10⁶ entries); it is reached mostly within the first 32 steps
and grows by 1.0–1.33× from step 32 to step 96. The Ritz values reach 1e-7–1.5e-6 relative error by step 64–80. The residuals left at 96 steps
(8e-7–5e-6) differ between the variants in both directions (GPU better on chr1 1M, host better on chr21), so they
are not explained by orthogonality alone; operator rounding and summation order are not separated. **The wafer's
summation order differs from both variants** (per-PE partial sums, then row and column reductions on the fabric), so
these runs do not reproduce its rounding. The wafer's fixed-start runs: 96 steps, max residual 1.0e-6 (chr1 400k),
1.1e-6 (1M), 8.2e-7 (chr21); max λ error against the float64 reference 1.8e-7 / 9.7e-8 / 1.3e-7.

## The wafer's power-iteration PCA on one A100 (Mikado's operator)

`gpu_power.py`: the wafer's power iteration step by step (trsv/dld `run_pca.py` `pca_run`; kernel `pca_project` /
`dld_pca` / `pca_store` as `dld_pca.emulate_step` models them): 30 components one at a time, start = float32 normal
draws of one `numpy` Generator(2024) in order; each step y = K x, demean, deflate against the components found
(g_i = y . v_i, one pass), norm by subtraction (y.y − s·mean − Σ g_i²), Rayleigh quotient of the vector before the
update; convergence |rq_k − rq_k−1| <= 1e-6 |rq_k| tested per step but the loop leaves only at 8-step launch
boundaries (every step count is a multiple of 8), cap 3000 per component; λ = last rq. Timed like the wafer's `pca_s`:
from the first start vector to the last vector in host memory (draws, uploads, per-launch history reads, downloads
included). Mikado's captured operator, CUDA 13.2, one timed run per precision (each 26–124 s), node + GPU energy
around it. Checks in float64 (untimed): residual with the float64 operator, λ error and |cos| against a float64
Lanczos reference (to 1e-10). Wafer: the standardized stored-once fixed-start jobs (`pfs_c21_std`, `pfs_c1_std`, `pfs_1m1_std`), mean of the
first 10 runs; their one seed-2024 generator gives every run new starts (chr21 3,480–5,392 steps, 0.889 s; chr1 400k
3,520–5,632 steps, 1.995 s; chr1 1M 3,216–3,872 steps, 2.334 s; same settings `--npc 30 --m 8`, `3000:1e-6`). The GPU
run draws its starts from a fresh seed-2024 generator, so the time per step is the like-for-like figure.
Table by `python3 make_tables2.py power` from the jobs' records.

| graph | prec. | steps GPU (wafer) | GPU s (wafer s) | GPU ms/step (wafer) | GPU ÷ wafer | converged | max resid GPU (wafer) | max λ err GPU (wafer) | cos > 0.999 GPU (wafer) | node kJ GPU (wafer at 27 kW) | GPU board kJ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| chr21 400k | FP64 | 4,256 (3,480–5,392) | 32.62 (0.889) | 7.67 (0.205) | 36.7× | 30/30 | 1.14e-03 (1.19e-03) | 2.7e-03 (5.3e-03) | 17/30, min 0.114 (n/a) | 15.1 (24.0) | 7.0 |
| chr21 400k | FP32 | 4,160 (3,480–5,392) | 26.48 (0.889) | 6.37 (0.205) | 29.8× | 30/30 | 1.14e-03 (1.19e-03) | 2.7e-03 (5.3e-03) | 16/30, min 0.109 (n/a) | 12.2 (24.0) | 5.5 |
| chr1 400k | FP64 | 3,784 (3,520–5,632) | 104.47 (1.995) | 27.61 (0.450) | 52.4× | 30/30 | 1.16e-03 (1.13e-03) | 4.8e-03 (4.8e-03) | 20/30, min 0.080 (n/a) | 64.5 (53.9) | 25.9 |
| chr1 400k | FP32 | 3,736 (3,520–5,632) | 72.58 (1.995) | 19.43 (0.450) | 36.4× | 30/30 | 1.17e-03 (1.13e-03) | 4.8e-03 (4.8e-03) | 20/30, min 0.077 (n/a) | 45.5 (53.9) | 18.4 |
| chr1 1M | FP64 | 3,192 (3,216–3,872) | 124.18 (2.334) | 38.90 (0.673) | 53.2× | 30/30 | 9.95e-04 (1.22e-03) | 4.2e-05 (1.9e-04) | 26/30, min 0.997 (n/a) | 77.3 (63.0) | 31.4 |
| chr1 1M | FP32 | 3,136 (3,216–3,872) | 83.86 (2.334) | 26.74 (0.673) | 35.9× | 30/30 | 1.45e-03 (1.22e-03) | 4.4e-05 (1.9e-04) | 26/30, min 0.997 (n/a) | 53.5 (63.0) | 22.2 |

- Every component converged on the GPU in both precisions (no cap hit); step counts are 2–16 % below the wafer's
  mean over its 10 runs, inside their range on chr21 and chr1 400k and just below it on chr1 1M (the starts differ).
- **GPU ÷ wafer: 36.7× (chr21), 52.4× (chr1 400k), 53.2× (chr1 1M) in FP64; 29.8×, 36.4×, 35.9× in
  FP32.** Per step the GPU takes 7.67 / 27.61 / 38.90 ms FP64 against the wafer's 0.205 / 0.450 / 0.673 ms (37× / 61× /
  58×).
- Power iteration on the GPU is 33–43× slower than the GPU's own Lanczos (§ Lanczos PCA: 0.762 / 2.710 / 3.819 s FP64); on the
  wafer 24–33× (power-iteration times above ÷ its fixed-start Lanczos times).
- Residuals 1.0–1.5e-3 in both precisions, as on the wafer (1.13–1.22e-3): set by the stopping rule on the Rayleigh
  quotient, not by the precision. The low cosines and the λ errors in the table (chr21 2.7e-3, chr1 400k 4.8e-3,
  diagonal comparison) are one swapped pair each: components 27/28 (chr21, θ gap 0.27 %) and 13/14 (chr1 400k, gap
  0.48 %) were found in the other order (λ_27 ≈ θ_28 and λ_28 ≈ θ_27, likewise 13/14).
  Matched to the nearest reference eigenvalue, the λ error is 1.3e-4 / 1.2e-4 / 4.2e-5 FP64 (1.7e-4 / 1.3e-4 / 4.4e-5
  FP32), and the other 28 components have |cos| >= 0.984 / 0.980 / 0.997 (FP32 0.978 / 0.979 / 0.997). The wafer's
  records give no cosines; their largest λ error over the 10 runs is 5.3e-3 / 4.8e-3 / 1.9e-4 (medians 1.5e-3 / 1.3e-4 /
  1.7e-4), the size of the swapped pairs here.
- Energy per power-iteration PCA (one GPU busy, node): 15.1 / 64.5 / 77.3 kJ FP64; the wafer at its rated 27 kW × its
  mean time: 24.0 / 53.9 / 63.0 kJ.

## Four A100s at once (30-PC Lanczos, one node)

Mikado runs one chromosome per GPU (§ What Mikado supports), so this is the throughput setup: four
independent 1-GPU Lanczos processes (`gpu_multi.py`: the algorithm and boundary of § Lanczos PCA, Mikado's captured operator, CUDA
13.2, FP64 then FP32) on one node (4 x A100-SXM4-40GB), each pinned to its GPU's NUMA cores (`nvidia-smi
topo -m`: GPU0 48-63, GPU1 32-47, GPU2 16-31, GPU3 0-15, + SMT siblings), 8 BLAS threads. Every process loads and
warms up, then waits at a barrier; the orchestrator reads the node counters once per phase (no process charges itself
the node's energy). Solo = that GPU alone with the other three processes loaded and idle, same node, same job.
Sets: `mixed` (chr21, chr1 400k, chr1 1M, chr1 400k; reps 20 / 6 / 5 / 6) and `h_<graph>` (4 x the same graph).
Tables by `python3 make_tables2.py multi` from the job's records.
Every run stopped at 96 steps (all worker records).
The mixed set repeats chr1 400k on GPU 3.

Per job: solo (that GPU alone, the others loaded and idle) against all four at once; mean s per 30-PC PCA.

| set | rank: graph | FP64 solo | FP64 4 at once | slowdown | FP32 solo | FP32 4 at once | slowdown | check con64 / con32 (≤ 1e-6) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| h_chr1 | 0: chr1 | 2.686 | 2.678 | -0.3 % | 1.883 | 1.878 | -0.2 % | 30/30 / 30/30 |
| h_chr1 | 1: chr1 | — | 2.668 | — | — | 1.871 | — | 30/30 / 30/30 |
| h_chr1 | 2: chr1 | — | 2.675 | — | — | 1.871 | — | 30/30 / 30/30 |
| h_chr1 | 3: chr1 | — | 2.675 | — | — | 1.870 | — | 30/30 / 30/30 |
| h_chr1_1M | 0: chr1 1M | 3.811 | 3.801 | -0.3 % | 2.597 | 2.592 | -0.2 % | 30/30 / 20/30 |
| h_chr1_1M | 1: chr1 1M | — | 3.786 | — | — | 2.589 | — | 30/30 / 20/30 |
| h_chr1_1M | 2: chr1 1M | — | 3.791 | — | — | 2.591 | — | 30/30 / 22/30 |
| h_chr1_1M | 3: chr1 1M | — | 3.794 | — | — | 2.590 | — | 30/30 / 21/30 |
| h_chr21 | 0: chr21 | 0.741 | 0.738 | -0.4 % | 0.606 | 0.602 | -0.6 % | 30/30 / 10/30 |
| h_chr21 | 1: chr21 | — | 0.740 | — | — | 0.602 | — | 30/30 / 10/30 |
| h_chr21 | 2: chr21 | — | 0.738 | — | — | 0.604 | — | 30/30 / 10/30 |
| h_chr21 | 3: chr21 | — | 0.735 | — | — | 0.599 | — | 30/30 / 10/30 |
| mixed | 0: chr21 | 0.741 | 0.739 | -0.2 % | 0.608 | 0.605 | -0.6 % | 30/30 / 11/30 |
| mixed | 1: chr1 | 2.671 | 2.669 | -0.1 % | 1.879 | 1.879 | -0.0 % | 30/30 / 30/30 |
| mixed | 2: chr1 1M | 3.794 | 3.790 | -0.1 % | 2.597 | 2.589 | -0.3 % | 30/30 / 20/30 |
| mixed | 3: chr1 | 2.679 | 2.674 | -0.2 % | 1.880 | 1.879 | -0.0 % | 30/30 / 30/30 |

Node energy per phase (pm_counters, one window per phase):

| set | phase | window s | makespan s | PCAs | node kJ | node J / PCA | GPU boards J / PCA | CPU J / PCA |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| h_chr1 | idle, loaded | 3.22 | | | 1.18 (367 W) | | | |
| h_chr1 | solo64 [0] | 16.35 | 16.12 | 6 | 8.85 | 1475 | 1252 | 205 |
| h_chr1 | solo32 [0] | 11.40 | 11.30 | 6 | 6.36 | 1060 | 912 | 147 |
| h_chr1 | con64 [0, 1, 2, 3] | 16.29 | 16.07 | 24 | 18.65 | 777 | 667 | 56 |
| h_chr1 | con32 [0, 1, 2, 3] | 11.48 | 11.27 | 24 | 13.74 | 572 | 488 | 42 |
| h_chr1_1M | idle, loaded | 3.12 | | | 1.17 (374 W) | | | |
| h_chr1_1M | solo64 [0] | 19.28 | 19.06 | 5 | 10.68 | 2135 | 1805 | 291 |
| h_chr1_1M | solo32 [0] | 13.10 | 12.99 | 5 | 7.42 | 1484 | 1268 | 196 |
| h_chr1_1M | con64 [0, 1, 2, 3] | 19.23 | 19.01 | 20 | 22.42 | 1121 | 969 | 75 |
| h_chr1_1M | con32 [0, 1, 2, 3] | 13.17 | 12.97 | 20 | 16.35 | 818 | 698 | 53 |
| h_chr21 | idle, loaded | 3.12 | | | 1.16 (371 W) | | | |
| h_chr21 | solo64 [0] | 14.96 | 14.83 | 20 | 7.76 | 388 | 322 | 61 |
| h_chr21 | solo32 [0] | 12.34 | 12.13 | 20 | 6.35 | 318 | 262 | 51 |
| h_chr21 | con64 [0, 1, 2, 3] | 14.92 | 14.81 | 80 | 14.98 | 187 | 158 | 19 |
| h_chr21 | con32 [0, 1, 2, 3] | 12.30 | 12.09 | 80 | 12.14 | 152 | 128 | 17 |
| mixed | idle, loaded | 3.12 | | | 1.14 (366 W) | | | |
| mixed | solo64 [0] | 15.04 | 14.83 | 20 | 7.77 | 388 | 323 | 61 |
| mixed | solo64 [1] | 16.14 | 16.03 | 6 | 8.73 | 1455 | 1240 | 199 |
| mixed | solo64 [2] | 19.19 | 18.98 | 5 | 10.47 | 2094 | 1808 | 291 |
| mixed | solo64 [3] | 16.19 | 16.08 | 6 | 8.79 | 1464 | 1259 | 198 |
| mixed | solo32 [0] | 12.39 | 12.18 | 20 | 6.39 | 320 | 263 | 51 |
| mixed | solo32 [1] | 11.50 | 11.28 | 6 | 6.14 | 1023 | 873 | 146 |
| mixed | solo32 [2] | 13.10 | 12.99 | 5 | 7.28 | 1457 | 1258 | 197 |
| mixed | solo32 [3] | 11.39 | 11.28 | 6 | 6.27 | 1046 | 901 | 145 |
| mixed | con64 [0, 1, 2, 3] | 19.17 | 18.95 | 37 | 19.48 | 526 | 453 | 43 |
| mixed | con32 [0, 1, 2, 3] | 13.16 | 12.95 | 37 | 14.86 | 401 | 340 | 32 |

Throughput energy per 30-PC PCA, four of the same graph at once (node energy of the con window / PCAs), against the wafer at its maximum rated 27 kW × its Lanczos PCA time (fixed start, mean of 10):

| graph | node J / PCA FP64 (solo) | node J / PCA FP32 (solo) | wafer J (27 kW) | wafer ÷ GPU node FP64 | PCAs / s, node FP64 |
|---|---:|---:|---:|---:|---:|
| chr21 400k | 187 (388) | 152 (318) | 992 | 5.29 | 5.40 |
| chr1 400k | 777 (1475) | 572 (1060) | 1611 | 2.07 | 1.49 |
| chr1 1M | 1121 (2135) | 818 (1484) | 2569 | 2.29 | 1.05 |

- **No contention:** each job's mean time with all four GPUs busy is within −0.6 % … 0.0 % of its solo time (the
  operator is resident; the products do not touch the host or NVLink). The mixed set's makespan for one PCA each is
  the slowest job's own time (chr1 1M: 3.79 s FP64, 2.59 s FP32); for its reps, 18.95 s (FP64) / 12.95 s (FP32).
- **No latency gain:** one chromosome cannot use a second GPU in Mikado, so the time per 30-PC PCA is the 1-GPU time
  (§ Lanczos PCA). Four GPUs give four PCAs at once: node throughput 5.40 / 1.49 / 1.05 FP64 PCAs per second (chr21 / chr1 400k /
  chr1 1M).
- **Energy on the full-node basis:** with all four GPUs busy the node spends 187 / 777 / 1,121 J per FP64
  PCA (152 / 572 / 818 J FP32), about half of the one-GPU-busy figure (388 / 1,475 / 2,135 J; the idle loaded node
  draws 366–374 W). The wafer at its maximum rated 27 kW (not measured) × its Lanczos time (fixed start, mean of 10): 992 /
  1,611 / 2,569 J, i.e. **5.3× / 2.1× / 2.3× the GPU node's energy per FP64 PCA** (6.5× /
  2.8× / 3.1× per FP32 PCA, where FP32 passes 1e-6 for 10–11 / 30 / 20–22 of 30 components). The wafer is 18–61×
  faster per PCA (§ Lanczos PCA) but, at rated power, not more energy-efficient than a fully used 4-A100 node.
- Two one-GPU figures for chr21 FP64: § Energy 478 J per PCA (unpinned, default BLAS threads) and solo64 here
  388 J (pinned to GPU 0's NUMA cores, 8 BLAS threads). The difference is the CPU: 124.5 against 61.0 J per PCA (GPU
  boards and memory within 7 %). 388 J is the tuned, GPU-favourable figure for one busy A100 and 187 J the
  figure for a fully used node; the 478 J of § Energy is as measured with its setup.
- One FP64 check in `h_chr1_1M` (ranks 0 and 2) showed max residual 8.2e-9 / 1.5e-8 instead of 4.4e-12 (still 30/30 at
  1e-6), consistent with the rare k = 1 wrong product of CUDA 13.2 (§ Operator correctness).

## Mikado's own PCA, unchanged

`evaluate.py -a pca -b cusparse -d <grg_spmv> --device-map configs/device_map_1.json ... -- --pcs 30 --output <tsv>`
(grapp `PCs`, seed 0; one GPU: a single chromosome uses one GPU in Mikado, so there is no 4-GPU run of it), CUDA 13.2,
each graph: `nonnative` (`--no-native`: SciPy ARPACK `eigsh` on the host, products on the GPU, tol 0 = relative eps;
1 run), whose record sets the native runs' tolerance (README procedure, `--tol-record`: eps x lambda_1); `native` (the
evaluate.py defaults: `--capture --native --no-force-spmm`; cupyx thick-restart `eigsh` on the GPU; 1 warmup + 2
timed); `native_fspmm` (the same with `--force-spmm`, the README's advice below CUDA 13.3.1; 1 + 2); chr21 also
`native_tol0` (defaults without `--tol-record`, cut at 600 s; it stopped by itself). "compute" = Mikado's own timer
around `PCs` (allele frequencies, operator construction, eigsh, sorting, eigenvectors to the host); loading excluded.
Its problem is the standardized X X^T of **diploid individuals** (200,000 / 500,000), not the wafer's haplotypes; it
asserts float64, so **FP32 was not run**.
Check (`mikado_pca_check.py`, float64): Mikado's operator equals A (P K P) A^T (A sums each individual's two
haplotypes, P K P = the haplotype operator of § Lanczos PCA) to 1e-14 on a random vector; a float64 reference of its top 30
(the wafer's Lanczos on Mikado's operator, to 1e-10); for each run, each eigenvector's Rayleigh quotient, residual and
|cos| (the record prints eig_vals to 9 digits: 2.6e-9–4.8e-9 from the quotients, so they are not used). Table by
`make_tables2.py mpca` from the jobs' records.

| graph | run | compute s (each timed run) | load s | e2e s | effective tol | max resid | ≤ 1e-6 | max λ err | cos > 0.999 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| chr21 400k | nonnative | 5.90 | 3.68 | 9.67 | 6.54e-07 | 1.5e-14 | 30/30 | 7.0e-15 | 30/30 |
| chr21 400k | native | 1.47, 1.48 | 2.29 | 3.79 | 6.54e-07 | 1.7e-14 | 30/30 | 7.0e-15 | 30/30 |
| chr21 400k | native_fspmm | 5.30, 5.28 | 2.16 | 7.47 | 6.54e-07 | 4.4e-13 | 30/30 | 7.2e-15 | 30/30 |
| chr21 400k | native_tol0 | 7.97 | 2.21 | 10.20 | 2.22e-16 | 4.1e-13 | 30/30 | 7.2e-15 | 30/30 |
| chr21 400k | operator check | Mikado X X^T vs A (P K P) A^T: rel. diff 2.4e-15 | | | | | | | |
| chr1 400k | nonnative | 28.48 | 7.91 | 36.47 | 4.50e-06 | 6.9e-07 | 30/30 | 1.9e-09 | 30/30 |
| chr1 400k | native | 4.74, 4.70 | 6.56 | 11.30 | 4.50e-06 | 2.6e-14 | 30/30 | 1.1e-14 | 30/30 |
| chr1 400k | native_fspmm | 18.25, 18.16 | 6.49 | 24.78 | 4.50e-06 | 4.5e-14 | 30/30 | 1.1e-14 | 30/30 |
| chr1 400k | operator check | Mikado X X^T vs A (P K P) A^T: rel. diff 1.7e-15 | | | | | | | |
| chr1 1M | nonnative | 35.75 | 10.38 | 46.16 | 1.15e-05 | 4.2e-15 | 30/30 | 3.8e-15 | 30/30 |
| chr1 1M | native | 6.40, 6.51 | 8.36 | 14.84 | 1.15e-05 | 6.4e-08 | 30/30 | 4.4e-15 | 30/30 |
| chr1 1M | native_fspmm | 25.14, 25.13 | 8.55 | 33.72 | 1.15e-05 | 1.8e-13 | 30/30 | 7.0e-15 | 30/30 |
| chr1 1M | operator check | Mikado X X^T vs A (P K P) A^T: rel. diff 1.2e-14 | | | | | | | |

- **Status-quo GPU time for 30 components (Mikado's defaults + its tolerance procedure, FP64): 1.47 s (chr21),
  4.72 s (chr1 400k), 6.45 s (chr1 1M)** (mean of the two timed runs), to residuals 1.7e-14 / 2.6e-14 / 6.4e-8. Against
  the wafer's Lanczos (fixed start, means 36.7 / 59.7 / 95.2 ms): 40× / 79× / 68×; but on a
  different eigenproblem (individuals, not haplotypes) and to a far tighter tolerance than the wafer's 1e-6, and with
  a process start in every timed run, so this is Mikado's PCA as it ships, not a like-for-like algorithm comparison (that is § Lanczos PCA: 0.762 / 2.710 / 3.819 s FP64).
- `--force-spmm` (k = 2 products) costs 3.6× / 3.9× / 3.9× the time (5.29 / 18.21 / 25.14 s); host ARPACK
  (`--no-native`) 5.90 / 28.48 / 35.75 s. `evaluate.py` runs every warmup and every timed run as its own process
  (`subprocess.run`, `benchmark/evaluate.py` l. 368, 544–549), so each "compute" includes that process's cold start
  (cuSPARSE setup, operator construction, cupy kernels from the disk cache), unlike the in-process warmup of § Lanczos PCA. The
  warmup process was slower: chr21 19.68 s (the first cupy compile on this venv), chr1 4.95 s, chr1 1M 6.47 s.
- All runs: 30/30 components at residual <= 1e-6, eigenvalues within 2e-9 of the reference, |cos| 1.000000. The two
  residuals above 1e-12 (chr1 nonnative 6.9e-7, chr1 1M native 6.4e-8) are k = 1 runs; every `--force-spmm` run is
  <= 4.5e-13: consistent with the rare k = 1 wrong product of CUDA 13.2 (not separated here).

## Energy

Method: `/sys/cray/pm_counters` (node `energy`, `accel0..3_energy`, `cpu_energy`, `memory_energy`, J, read before and
after) and NVML `nvmlDeviceGetTotalEnergyConsumption` per GPU, around N back-to-back UP products (1,500 chr21 / 500
chr1, one device sync at the end) and around N complete 30-PC Lanczos runs (10 chr21 / 5 chr1), in the same process
as § Lanczos PCA. "node" = whole node (4 GPUs, CPU, memory; the 3 idle GPUs draw 51–60 W each); "GPU 0" = the one busy A100
board. Idle: 3 s of `pm_counters` before the loops. Back-to-back products overlap slightly: 3.08 ms per chr21 product
here vs 3.67 ms in `evaluate.py`'s synchronized sweeps. Table generated by `make_tables.py energy`; the wafer column is
27 kW × the wafer's Lanczos times (fixed start, mean of 10).

| graph | cuSPARSE | dtype | unit | units | s | per unit | node J / unit (W) | GPU 0 J / unit, pm_counters (W) | GPU 0 J / unit, NVML | idle node / GPU 0 W | wafer at 27 kW rated, J / unit (not measured) |
| --- | --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- |
| chr21 400k | 13.2 (12.7.10.1) | FP64 | UP product | 1500 | 4.627 | 3.084 ms | 1.51 (488) | 0.598 (194) | 0.623 | 387 / 74 | see text |
| chr21 400k | 13.2 (12.7.10.1) | FP64 | 30-PC PCA | 10 | 7.720 | 0.772 s | 478 (620) | 156 (202) | 156 | 387 / 74 | 992 |
| chr21 400k | 13.2 (12.7.10.1) | FP32 | UP product | 1500 | 3.963 | 2.642 ms | 1.34 (507) | 0.507 (192) | 0.533 | 382 / 72 | see text |
| chr21 400k | 13.2 (12.7.10.1) | FP32 | 30-PC PCA | 10 | 6.619 | 0.662 s | 397 (600) | 122 (184) | 125 | 382 / 72 | 992 |
| chr21 400k | wheel 12.9.8.2 | FP64 | UP product | 1500 | 4.867 | 3.245 ms | 1.61 (498) | 0.646 (199) | 0.675 | 388 / 71 | see text |
| chr21 400k | wheel 12.9.8.2 | FP64 | 30-PC PCA | 10 | 9.264 | 0.926 s | 530 (573) | 193 (208) | 199 | 388 / 71 | 992 |
| chr21 400k | wheel 12.9.8.2 | FP32 | UP product | 1500 | 3.981 | 2.654 ms | 1.4 (527) | 0.563 (212) | 0.574 | 385 / 72 | see text |
| chr21 400k | wheel 12.9.8.2 | FP32 | 30-PC PCA | 10 | 6.896 | 0.690 s | 447 (648) | 146 (211) | 146 | 385 / 72 | 992 |
| chr1 400k | 13.2 (12.7.10.1) | FP64 | UP product | 500 | 5.953 | 11.906 ms | 6.26 (526) | 2.73 (229) | 2.81 | 375 / 71 | see text |
| chr1 400k | 13.2 (12.7.10.1) | FP64 | 30-PC PCA | 5 | 13.747 | 2.749 s | 1,567 (570) | 661 (240) | 652 | 375 / 71 | 1,611 |
| chr1 400k | 13.2 (12.7.10.1) | FP32 | UP product | 500 | 4.237 | 8.474 ms | 4.73 (558) | 1.94 (229) | 2.09 | 368 / 70 | see text |
| chr1 400k | 13.2 (12.7.10.1) | FP32 | 30-PC PCA | 5 | 9.710 | 1.942 s | 1,132 (583) | 477 (245) | 472 | 368 / 70 | 1,611 |
| chr1 400k | wheel 12.9.8.2 | FP64 | UP product | 500 | 6.532 | 13.064 ms | 7.14 (546) | 3.18 (243) | 3.26 | 387 / 71 | see text |
| chr1 400k | wheel 12.9.8.2 | FP64 | 30-PC PCA | 5 | 18.409 | 3.682 s | 2,097 (570) | 946 (257) | 943 | 387 / 71 | 1,611 |
| chr1 400k | wheel 12.9.8.2 | FP32 | UP product | 500 | 4.549 | 9.098 ms | 5.02 (552) | 2.27 (250) | 2.38 | 371 / 69 | see text |
| chr1 400k | wheel 12.9.8.2 | FP32 | 30-PC PCA | 5 | 12.355 | 2.471 s | 1,449 (586) | 637 (258) | 642 | 371 / 69 | 1,611 |
| chr1 1M | 13.2 (12.7.10.1) | FP64 | UP product | 500 | 8.186 | 16.372 ms | 8.56 (523) | 4.05 (247) | 4.16 | 387 / 79 | see text |
| chr1 1M | 13.2 (12.7.10.1) | FP64 | 30-PC PCA | 5 | 19.202 | 3.840 s | 2,099 (547) | 1,002 (261) | 980 | 387 / 79 | 2,569 |
| chr1 1M | 13.2 (12.7.10.1) | FP32 | UP product | 500 | 5.744 | 11.488 ms | 6.2 (540) | 3.04 (264) | 3.2 | 347 / 69 | see text |
| chr1 1M | 13.2 (12.7.10.1) | FP32 | 30-PC PCA | 5 | 13.159 | 2.632 s | 1,510 (574) | 697 (265) | 702 | 347 / 69 | 2,569 |
| chr1 1M | wheel 12.9.8.2 | FP64 | UP product | 500 | 9.075 | 18.150 ms | 9.82 (541) | 4.51 (249) | 4.6 | 408 / 91 | see text |
| chr1 1M | wheel 12.9.8.2 | FP64 | 30-PC PCA | 5 | 26.055 | 5.211 s | 2,977 (571) | 1,363 (261) | 1,363 | 408 / 91 | 2,569 |
| chr1 1M | wheel 12.9.8.2 | FP32 | UP product | 500 | 6.370 | 12.741 ms | 7.37 (579) | 3.44 (270) | 3.46 | 396 / 73 | see text |
| chr1 1M | wheel 12.9.8.2 | FP32 | 30-PC PCA | 5 | 16.848 | 3.370 s | 1,999 (593) | 907 (269) | 924 | 396 / 73 | 2,569 |

**Wafer side (NOT measured):** CS-3 maximum rated system power 27 kW × the wafer's times (§ Wafer constants used). It covers the whole system at its rating; the
CS-3's actual draw during these runs is unknown, and the host that drives it is not counted.

| per | wafer time | wafer J at 27 kW | A100 node J, FP64 / FP32 (13.2) | A100 board J, FP64 / FP32 | wafer / node FP64 | wafer power at which wafer J = node J, FP64 / FP32 |
|---|---|---:|---|---|---:|---|
| chr21 UP product, resident kernel | 58.8 µs | 1.59 | 1.51 / 1.34 | 0.60 / 0.51 | 1.05 | 26 / 23 kW |
| chr1 400k UP product, resident kernel | 169.1 µs | 4.57 | 6.26 / 4.73 | 2.73 / 1.94 | 0.73 | 37 / 28 kW |
| chr21 complete query (host link, genotype order) | 2.868 ms | 77.4 | 1.51 / 1.34 | 0.60 / 0.51 | 51 | 0.53 / 0.47 kW |
| chr1 400k complete query | 8.939 ms | 241 | 6.26 / 4.73 | 2.73 / 1.94 | 39 | 0.70 / 0.53 kW |
| chr21 30-PC PCA | 36.7 ms | 992 | 478 / 397 | 156 / 122 | 2.07 | 13.0 / 10.8 kW |
| chr1 400k 30-PC PCA | 59.7 ms | 1,611 | 1,567 / 1,132 | 661 / 477 | 1.03 | 26.3 / 19.0 kW |
| chr1 1M 30-PC PCA | 95.2 ms | 2,569 | 2,099 / 1,510 | 1,002 / 697 | 1.22 | 22.1 / 15.9 kW |

With 12.9.8.2 (slower GPU runs, same table above): wafer / node FP64 = chr21 1.87, chr1 400k 0.77, chr1 1M
0.86. GPU per-product energy is the back-to-back loop's; the GPU's "complete query" would add host transfers, not
measured here.

## Preprocessing and break-even (computed, no wafer run)

### GPU side's own preprocessing (measured)

Mikado v0.2 `pygrgl_spmv.simple_convert(.grg → .grg_spmv)`, one Perlmutter CPU node (EPYC 7763, shared, regular
QOS), PyPI pygrgl 2.10, one process:

| graph | convert (s) | wall incl. Python start | peak RSS (GB) | output equals the archived artifact |
|---|---:|---:|---:|---|
| chr21 400k | 226.4 | 3:48.18 | 1.42 | yes (byte-identical, 645,814,573 B) |
| chr1 400k | 1,317.5 | 21:58.58 | 7.35 | yes (byte-identical, 3,080,650,611 B) |
| chr1 1M | 1,789.4 | 29:52.47 | 9.74 | yes (byte-identical, 4,263,470,469 B) |

Plus per process: loading the artifact onto the GPU (§ Lanczos PCA): 5–19 s.

### Wafer side's preprocessing (records, not re-run)

From the host preprocessing cost (`trsv/dld/studies/place_timing/`; Perlmutter exclusive EPYC
7763 node) and companion runs on a shared node (loaded):
- full configuration search (`grg_to_adj` + `grg_reduce` ladder + default `dld_autofill`): chr21 400k **4,480 s**,
  chr1 400k **19,532 s** (5.43 h, 64.5 GB peak); the same chr21 search on the node of the recipe runs: 5,494 s
  (reduction 519 s, autofill 4,951 s, `grg_to_adj` 24 s);
- recipe known (one reduction, one cut, one placer window): chr21 400k **717 s** measured + `grg_to_adj` 24 s = 742 s;
  chr1 1M (the final graph: fill 128, cut 11, placed at CHUNK 512 for the operator) **4,835 s** (reduction 3,600 s,
  collapse 187 s, placement 1,048 s; 75.9 GB peak) + conversion 277 s (on a separate workstation) = 5,112 s measured
  (the node was shared during the reduction, which reached the fill-64 point about 8 % later than an earlier run);
  chr1 400k ≈ **2,748 s** (170 + 1,927 + ≈ 567 + 84 s, an estimate from measured parts, not a run).
- Not counted on either side: the wafer build (chr1 1M 1,065 s = build-time plan 168 s + compile 897 s; 16.3–24.4 min
  over the 22 operator builds at 1M), the driver's host plan at each job start (chr1 1M 172 s, an upper bound: it also
  sets up the buffers and the reference solve) and the program load (chr1 1M 145 s; 138–147 s over the 22) vs the
  GPU's artifact load (5–19 s).

### Break-even (wafer extra prep ÷ time saved per unit)

PCA runs (GPU mean of § Lanczos PCA − the wafer's fixed-start time):

| graph | basis | wafer prep − GPU conversion | 30-PC PCA runs, GPU 13.2 FP64 / FP32 | 30-PC PCA runs, GPU 12.9.8.2 FP64 / FP32 |
|---|---|---:|---|---|
| chr21 400k | recipe known | 742 − 226 = 516 s | 711 / 836 | 600 / 800 |
| chr21 400k | full search | 4,480 − 226 = 4,254 s | 5,862 / 6,889 | 4,945 / 6,594 |
| chr1 400k | recipe known (estimate) | 2,748 − 1,318 ≈ 1,430 s | 540 / 785 | 396 / 602 |
| chr1 400k | full search | 19,532 − 1,318 = 18,214 s | 6,874 / 9,994 | 5,049 / 7,671 |
| chr1 1M | recipe known | 5,112 − 1,789 = 3,323 s | 892 / 1,319 | 653 / 1,021 |

UP products (GPU 13.2 FP64 / FP32 resident sweep − wafer; chr21 3.672 / 3.020 ms, chr1 12.832 / 9.212 ms):

| graph | basis | vs wafer resident kernel (chr21 0.0588, chr1 0.1691 ms) | vs wafer complete query (chr21 2.868, chr1 8.939 ms) |
|---|---|---|---|
| chr21 400k | recipe known | 1.4 × 10⁵ / 1.7 × 10⁵ | 6.4 × 10⁵ / 3.4 × 10⁶ |
| chr21 400k | full search | 1.2 × 10⁶ / 1.4 × 10⁶ | 5.3 × 10⁶ / 2.8 × 10⁷ |
| chr1 400k | recipe known (estimate) | 1.1 × 10⁵ / 1.6 × 10⁵ | 3.7 × 10⁵ / 5.2 × 10⁶ |
| chr1 400k | full search | 1.4 × 10⁶ / 2.0 × 10⁶ | 4.7 × 10⁶ / 6.7 × 10⁷ |

The two sides' prep ran on different machines (the GPU side's conversion and the full searches on EPYC 7763
nodes; the recipe rows on a shared node, chr1 1M's conversion on a separate workstation), each one process.

## Wafer constants used (not measured here)

| figure | value | source |
|---|---|---|
| resident UP kernel | chr21 44,130 cycles = 58.8 µs; chr1 400k 126,818 = 169.1 µs (750 MHz) | top-level RESULTS.md section 1 |
| complete query, genotype order (mean of 30) | chr21 2.868 ms; chr1 8.939 ms | `trsv/dld/studies/cmp_queries/` (`q21_up`, `q1f_up`) |
| complete solve, solver order (mean of 10) | chr21 2.37 ms; chr1 8.15 ms | top-level RESULTS.md section 2 |
| 30-PC Lanczos, 96 steps, start → readout, seed-2024 start | chr21 36.7 ms; chr1 400k 59.7 ms; chr1 1M 95.2 ms (mean of 10; fastest 33.3 / 56.9 / 89.9 ms) | `pfs_c21_std`, `pfs_c1_std` (top-level RESULTS.md section 4); `pfs_1m1_std` (`trsv/dld/studies/pca_alloc/c1_1m_stats.tsv`) |
| power-iteration PCA, 30 PCs, `3000:1e-6`, m = 8 | chr21 0.889 s (0.205 ms per step); chr1 400k 1.995 s (0.450); chr1 1M 2.334 s (0.673); mean of 10 | the same jobs (`trsv/dld/studies/pca_final/t10_pca_stats.tsv`, `pca_alloc/c1_1m_stats.tsv`) |
| CS-3 power | 27 kW maximum rated system power | rating (not measured), as in the paper |

## Code and scripts

No Mikado source was changed. Scripts, all in `experiments/gpu_baselines/a100/`:
- `gpu_lanczos.py`: the wafer's Lanczos (reorth 6) on Mikado's operator (`MikadoOp`), timed runs, float64
  verification, energy loops, the orthogonality mode (`--fixed-steps`, `--host-emulation`). `MikadoOp(kcap=2)` / `--kcap 2` captures a k = 2 graph and runs
  every product with a zero second column, i.e. Mikado's `--force-spmm` remedy, to test whether the glitch is
  k = 1-specific. `MikadoOp(capture=False)` uses Mikado's eager cuSPARSE path (host numpy I/O, copies
  through the host), to tell a cuSPARSE fault from a CUDA-graph fault.
- `check_ops.py` (operator vs pygrgl CPU), `repeat_test.py` (repeated / fresh-input calls), `lanczos_diag.py`
  (per-step recurrence error, along-basis coefficient, GPU vs CPU K q_j), `glitch_test.py` (double-call detector,
  modes plain / double / sync / host, `--preload-f32`, `--no-capture`, prints the loaded cuSPARSE), `make_tables.py`
  (`lanczos` / `energy` tables from the JSON records, wafer times as constants).
- `rhs_shape_test.py` (the input-shape test: Mikado `matmul` with 1-D vs (1, n_in) input, captured and eager;
  grg-spmv runtime per cuSPARSE plan preset; float64 cross-check; `--api-modes`), `gpu_power.py` (the wafer's
  power-iteration PCA, run_pca.py `pca_run` + the kernel's step, on Mikado's operator; float64 checks against a
  float64 Lanczos reference), `gpu_multi.py` (four 1-GPU Lanczos processes on one node: start barrier, solo phases,
  one outer pm_counters / NVML window per phase, CPU pinning to each GPU's NUMA cores, 8 BLAS threads),
  `mikado_pca_check.py` (Mikado's own PCA: its operator against A (P K P) A^T, float64 reference on its operator,
  residuals of its eigenvectors; λ = each vector's float64 Rayleigh quotient, because Mikado's record prints
  eig_vals to 9 digits), `make_tables2.py`
  (tables from the raw records: `power`, `multi`, `mpca`).
  Environment: Mikado's `grapp` 0.4 is installed from Mikado's own tree as its Dockerfile
  does (copy its `grapp` directory, then `pip install --no-deps .`), unchanged.
- Library selection without code change: the `cudatoolkit` module picks the toolkit; `CUDA_HOME=<dir>` points Mikado's ffi at a directory holding only
  the 12.9.8.2 wheel's `libcusparse.so`.
