# Binary SpMV on the WSE-3 (`cerebras/`, `testing/`)

Sparse Matrix–Vector multiplication (`y = A·x`) for a **binary** sparse matrix,
implemented in CSL for the Cerebras Wafer-Scale Engine 3 and run on the **Neocortex
CS-3** (appliance mode). Motivated by **GRG** (Genotype Representation Graph)
traversal — the incidence matrix of a genomic DAG: binary, ~99% sparse, with
**uniform rows and extremely heavy-tailed columns**.

---

## 1. The kernel

- The matrix is partitioned over a **W × H PE grid**: `W` splits columns, `H` splits rows.
- Each PE owns a **COO tile** (by default one `u32` per nonzero holding the byte offsets of its row and column,
  `compile.py --rcb 1`; `--rcb 0`: `row_indices`, `col_indices` as `i32`), a slice of `x`
  (`x_chunk`, `f32`), and a slice of `y` (`y_partial`, `f32`).
- Each PE runs a local **scatter-add** SpMV, then the partial `y` is **reduced east**
  along a nearest-neighbour chain across the `W` columns.
- Per-PE timing model (SDK 2.10, byte-offset `@map`, `RCB = 1`, the default; CS-3):

  ```
  T_total ≈ 15·max_nnz_per_PE + 37 + T_reduce
            └──── local SpMV ────┘   └ chain reduction (testing/predict.py) ┘
  ```

  With `--rcb 0` (one `i32` row and column index per nonzero) the local term is 18·max_nnz + 46.

Source: `cerebras/layout.csl`, `cerebras/pe_program.csl`. Copy-mode `memcpy` is **32-bit only**: with `RCB = 1`
each nonzero is one u32 (`row*4 | (col*4) << 16`).

---

## 2. Environment & setup (Neocortex usernode)

The appliance usernode is where you compile/launch; the kernel
runs on the appliance **worker** node; the compile is a remote cluster job (`SdkCompiler`),
or a local `cslc` from the SDK 2.10.1 container (`compile.py --local` / `--local-hw`).

```bash
# one-time: SDK venv (Python 3.11 — 2.10.0 has no 3.8 wheels)
python3.11 -m venv $SDK_VENV && source $SDK_VENV/bin/activate
pip install --upgrade pip
pip install cerebras_appliance==2.10.0 cerebras_sdk==2.10.0 numpy scipy
```

The cluster is newer than the public SDK; the `client 1.14.0 vs server 1.20.2` (later
1.24.0) warning is expected and handled by `disable_version_check=True` (already set).

---

## 3. How a run works

`run.sh` is the single entry point — it compiles for real hardware and launches on
the CS-3:

```bash
cd testing
./run.sh W H num_rows num_cols sparsity [seed] [extra flags...]
# e.g.
./run.sh 8 8 2000 10000 0.995 42
```

- **`compile.py`** generates/loads the matrix, computes `max_nnz`, and compiles via
  `SdkCompiler` with `--arch=wse3 --fabric-dims=762,1172 --fabric-offsets=4,1
  --memcpy --channels 1`. **Real hardware requires the full wafer dims `762,1172`**
  (a tight box compiles but fails at launch with *"All ingress tiles must be at the
  edge of the fabric"*).
- **`launch.py`** stages the host files, runs `run_test.py` on the appliance worker,
  and prints the results. Flags after `seed` are forwarded to both (e.g. `--file`,
  `--dist grg`, `--balance-cols`, `--balance-rows`, `--K`).
- **`run_test.py`** builds the per-PE buffers (vectorized, O(nnz)), runs the kernel,
  copies `y` back, and **verifies against scipy `A·x`**.

Add `--sim` to `compile.py` for a simulator run instead of hardware.

---

## 4. Methodology

**Matrices.** Synthetic matrices are generated to match the real GRG distribution:
- `--dist grg` (`grg_gen.generate_grg_like`): **uniform row degrees + heavy-tailed
  column degrees** (fit to the real matrix: ~65% empty columns, top 1% of columns
  hold ~64% of nnz), target density **0.0106 (98.94% sparse)**, the real matrix's; the generated
  matrices come out at 0.0113.
- `--dist uniform`: Erdős–Rényi (balanced) baseline.

**Load balancing (`--balance-cols`).** The heavy column tail means a naive
contiguous partition overflows PE SRAM (a few hot columns pile onto one PE-column).
`balanced_col_perm` sorts columns by degree and round-robins them across the `W·K`
column groups so per-PE `max_nnz ≈ average` (~1.05×), which random permutation cannot
reliably achieve (~1.2–1.3×; a contiguous split ~1.3–1.65×). `--balance-rows` is symmetric: a **no-op on the
synthetic proxy** (rows placed uniformly at random) but it **matters on the real
matrix**, where biological row-clustering leaves ~1.21× imbalance — scattering it
lowers the real run's largest per-pass `max_nnz` 2478→2294 (enabling K=3). GRG runs enable both.
`compile.py` and
`run_test.py` apply the *identical* deterministic permutation, so `max_nnz` always
matches.

**Column splitting (`--K`, for oversized matrices).** The real matrix (5.28 B nnz)
does not fit all-resident even on the full wafer. It is split into **K balanced
column blocks**; `y = A·x = Σₖ Aₖ·xₖ`. Each block runs as a normal SpMV and
self-verifies; **all blocks PASS ⇒ full result correct by linearity**, and the
**per-pass cycles are summed**.

**Scaling grids.** Grids scale proportionally to the real full-wafer grid
`α·(755, 1170)` for `α ∈ {0.25, 0.5, 0.75, 0.9, 1.0}`, so proxy tiles have the same
19.4:1 shape as the real run and the `α=1.0` point *is* the full wafer (883,350 PEs,
the hardware max = `762−7` × `1172−2`).

**Metrics.** Reported numbers are on-chip **TSC cycle counts** (hardware timestamp
counters), split into `T_local` / `T_reduce` / `T_total`, **max across PEs** = the
critical path. Wall-clock (job scheduling, ~20 s appliance load, H2D/D2H) is *not*
the kernel time. Correctness is an element-wise compare to scipy `A·x` (`atol=1e-3`).

---

## 5. Running the experiments

All from `testing/`, with `$SDK_VENV` activated, in `tmux` for the big ones.

### 5.0 Pre-generate the matrices (once)

```bash
python3 gen_matrices.py --list     # preview sizes
python3 gen_matrices.py            # strong proxy + 5 weak matrices -> $DATA/matrices/
```
Strong proxy: `32000×400000` (145.1 M nnz, reused across all strong grids). Weak: a
different matrix per α (constant `1940×100` tile per PE; `α=1.0` is 1.94 B nnz —
heavy).

### 5.1 Strong scaling (fixed proxy, vary the grid)

```bash
./run_grg_matrix.sh strong 0.25
./run_grg_matrix.sh strong 0.5
./run_grg_matrix.sh strong 0.75
./run_grg_matrix.sh strong 0.9
./run_grg_matrix.sh strong 1.0     # full wafer — longest
```

### 5.2 Weak scaling (constant work/PE, scale matrix with grid)

```bash
python3 gen_matrices.py --which weak   # if not already generated
./run_grg_matrix.sh weak 0.25
./run_grg_matrix.sh weak 0.5
# ... up to weak 1.0
```

### 5.3 Official real-matrix run (200,000 × 2,502,559, 5.28 B nnz)

```bash
tmux new -s official
OFFICIAL_K=3 ./run_official.sh     # K=3 (fits with row+col balancing); default is K=4
```
Splits the real matrix into `K` balanced blocks under `$DATA/matrices/official/K$K/`
(per-K subdir, so K=3 and K=4 splits coexist and switching K doesn't force a
re-split), runs each at the full wafer, and **sums the per-pass `T_total` max**
(K sequential passes' critical paths) = the WSE-3 SpMV time for the whole matrix.
K=3 needs `--balance-rows` to pull every pass's `max_nnz` under the 2431 memcpy limit (largest 2478→2294;
per pass 2474 / 2419 / 2478 with columns balanced, 2294 / 2236 / 2181 with rows too).

### 5.4 Unattended suites / single runs

```bash
python3 run_sweeps.py strong           # whole strong suite -> sweep_results.csv
python3 run_sweeps.py weak
./run.sh 8 8 2000 10000 0.995 42        # one ad-hoc run
./run.sh 8 8 2000 10000 0.995 42 --dist grg --balance-cols --K 1
```

### 5.5 Results

`run_grg_matrix.sh` / `run_official.sh` append to **`$LOGS/grg_results.csv`**
(timestamp, experiment, α, W, H, PEs, dims, sparsity, balance, seed, `max_nnz`,
`T_local/T_reduce/T_total` mean **and max**, status, logfile) and save full logs
under `$LOGS/`. Look for `PASS: y = A @ x verified.` in each run.

---

## 6. Script reference (`testing/`)

| File | Role |
|---|---|
| `run.sh` | Single run: `compile.py` → `launch.py` on the CS-3. |
| `compile.py` | Remote compile (full-wafer dims); computes `max_nnz`; matrix gen/load + balancing. |
| `launch.py` | Stage + run `run_test.py` on the appliance worker. |
| `run_test.py` | Build per-PE buffers (vectorized), run kernel, verify vs scipy `A·x`, print TSC. |
| `grg_gen.py` | GRG-representative generator + `balanced_col_perm` / `balanced_row_perm`. |
| `spmv_utils.py` | Sparse matrix gen, `compute_max_nnz`, file loading. |
| `gen_matrices.py` | Pre-generate strong/weak matrices to `$DATA/matrices/`. |
| `run_grg_matrix.sh` | Run one strong/weak experiment (or `official`); records to CSV. |
| `run_sweeps.py` | Run a whole strong/weak suite unattended. |
| `split_matrix.py` | Split a large matrix into K balanced column blocks. |
| `run_official.sh` | Split (per-K subdir) + run the real matrix, sum per-pass `T_total` max. |
| `predict.py` | Predict `T_total` from the timing model before running. |

---

## 7. Key facts

- **WSE-3 fabric:** 762 × 1172; usable program rectangle **755 × 1170 = 883,350 PEs**
  (offsets `4,1`; halo `+7` cols / `+2` rows). PE SRAM 48 KB.
- **Copy-mode memcpy is 32-bit only** → the default tile is one `u32` of byte offsets per nonzero
  (4 B/nnz; `--rcb 0`: two `i32` indices, 8 B/nnz). Each H2D buffer's element count,
  `max_nnz · W · H`, must stay < 2^31: at most 2,431 nonzeros per PE on the full 755 × 1170 grid.
- **Real matrix** (`chr21_200k.npz`, the first 200,000 haplotypes of chr21): 200,000 × 2,502,559, 5.28 B nnz, 98.94% sparse,
  uniform rows, columns 95× skewed → needs a K-way column split (K=3 with row+col
  balancing, or K=4) + balanced columns to fit SRAM and the 2^31 memcpy limit.
- **Version skew** (client 1.14.0 vs server 1.20.2, later 1.24.0) is expected; `disable_version_check`
  handles it. Public SDK tops out at 2.10.0.
