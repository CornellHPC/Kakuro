# Experiment 1 — our SpMV vs Cerebras `spmv-hypersparse`

Runs both kernels on the **same matrix and the same PE grid** and compares
on-chip cycles, memory per PE and the formulation.

## Formulation and code differences (from reading `sdk-examples/benchmarks/spmv-hypersparse`)

| | ours (`cerebras/`) | Cerebras `spmv-hypersparse` |
|---|---|---|
| partition | 2D **block** (contiguous `rows_per_PE × cols_per_PE` tiles) | 2D **block** (contiguous `by × bx` tiles) |
| local format | COO: one **u32** per nonzero with the byte offsets of its row and column (4 B/nnz; `--rcb 0`: `row_indices`/`col_indices` as i32, 8 B/nnz) | local **CSC**: `mat_col_idx/loc/len` (u16 per nonzero column), `mat_rows` (u16 position into a compressed touched-row list `y_rows`), `mat_vals` f32 → 6 B/nnz + 6 B/nz-col |
| values | none (binary) | f32 values (`--is_weight_one` fills 1s) |
| x delivery | host replicates the column block of `x` into every PE of the column (`memcpy_h2d`, W·H·cols_per_PE words) | `x` spread over the grid (one dense segment per PE); **north- and south-going "trains"** relay segments PE→PE through the fabric (`rx → mov32 → tx`, double-buffered); every PE computes on each passing segment |
| local compute | `@map` scatter-add over COO (15 cycles/nnz in the byte form with SDK 2.10; the compared runs: element indices with SDK 1.4.0, 16) | main-thread `while` loops over local CSC: `y_vals[y_idx] += x_val * mat_vals[...]` |
| row reduce | dense `fadds` **chain** east over all `rows_per_PE` entries (zeros included), result at the east edge | **sparse** east/west trains: each PE forwards only its touched rows as (u16 row, f32 value) pairs in a 3-segment protocol (len, rows, vals); final dense `y` segment per PE |
| y layout | PE column `W−1`, `rows_per_PE` per PE | spread over the grid (`local_out_vec_sz` per PE) |
| timing | per-PE TSC (start / after local / end); `max` over PEs | chip-wide sync via `allreduce2R1E`, tic/toc, reference clock corrected for propagation; `max(end) − min(start)`; **includes x distribution** |
| colors | 2 (parity chain) | 6 spmv + 2 allreduce; `prows ≥ 4` required |
| index limits | i32 (2³¹ elements per memcpy) | u16: block dims and local nnz < 65536 |
| memcpy | 32-bit copy mode | `MEMCPY_16BIT` copy mode with u32 host containers for u16 arrays |
| preprocessing | vectorised numpy, O(nnz) | pure-Python loops over nnz (minutes at 10⁷ nnz, impractical at 10⁹) |

What the comparison can and cannot say: the hypersparse timing window
includes moving `x` through the fabric, ours pre-places `x` by memcpy before
the timed region. `compare.py` therefore reports our kernel cycles alone and
with the `x` H2D wall time added.

## WSE-3 port of their kernel

The published spmv-hypersparse is WSE-2-only (it does not compile for WSE-3). `hypersparse_wse3/` is
their v1.4.0 kernel with only plumbing changed, so their strategy and structure stay the same:
queue IDs, explicit microthread IDs, output-queue color bindings, and Cerebras' own WSE-3 allreduce
library. `hypersparse_wse3/PORT.md` lists every change, and `port_vs_v1.4.0.diff` is the diff.
`run_hypersparse.py` uses the port; `--orig` selects the published kernel.

## End to end

Both drivers print `RESULT_E2E`: host wall clock with blocking copies for A on (once per matrix),
x on, init (ours: y zeroing; theirs: chip-wide sync), kernel launch, and y off. They also report
the first-solve total and the per-solve total over `--reps` repeats with A resident. Each repeat
is verified. `compare.py` prints both side by side.

Ours replicates x into every PE of a column (H× the x bytes) and reads back the whole
W×H×rows_per_PE y grid. Theirs spreads x and y over the grid, one segment per PE.

## Hardware runs (off-queue)

`offqueue_compare.sh` (Perlmutter, compute node) builds both kernels per config into
`trsv/offq/{spmv,hs}_<W>x<H>_ch<C>/`. Copy those to the usernode and run
`trsv/launch_offqueue.sh <dirs>`, with `REPS` set for the repeats.

## Files

| file | role |
|---|---|
| `fetch_sdk_examples.sh` | sparse clone of `Cerebras/sdk-examples` (benchmarks/spmv-hypersparse) into `sdk-examples/` |
| `gen_matrix.py` | one matrix for both kernels: GRG-like or uniform, optional balanced row/col permutation for the grid, saved as CSR `.npz` |
| `hypersparse_wse3/` | their kernel with WSE-3 plumbing edits (`PORT.md`, `port_vs_v1.4.0.diff`) |
| `run_hypersparse.py` | compile + launch of their kernel on that matrix (`--local`, `--local-hw` compile only, `--launch-only`, `--orig`); stages `hypersparse_worker.py` |
| `offqueue_compare.sh` | off-queue hardware builds of both kernels for the weak-scaling configs |
| `hypersparse_worker.py` | on-appliance driver: their `preprocess`, memcpy sequence, sync/tic/toc, verification, `RESULT,` line |
| `run_ours.sh` | our kernel on the same `.npz` via `testing/compile.py` + `testing/launch.py` |
| `compare.py` | parse both logs, print the comparison table |
| `run_compare.sh` | the whole thing: generate → ours → hypersparse → compare, logs under `$LOGS/` |

## Run (Neocortex, `$SDK_VENV`)

```bash
cd experiments/spmv_compare
./fetch_sdk_examples.sh                                    # once
./run_compare.sh 8 8 3000 24000 0.9995 grg --sim            # simulator smoke (51k nnz; 3000 48000 does not fit their kernel)
./run_compare.sh 16 16 8000 96000 0.9995 grg                # ~0.55M nnz, ~2.2k nnz/PE, 36 KB/PE for theirs
./run_compare.sh 32 32 16000 192000 0.9995 grg              # ~2.2M nnz
./run_compare.sh 64 64 32000 384000 0.9995 grg              # ~9M nnz (their preprocess ~4 min)
./run_compare.sh 32 32 16000 192000 0.9995 grg --channels 8 # more I/O channels for their kernel
```

Sizing rules: the hypersparse format costs 6 B/nnz + 6 B per touched local
column + 26 B per touched local row (four sparse y buffers) + x buffers, so by
their model (written for WSE-2) the ceiling with 500 rows per PE is ~2.5k nnz/PE (`gen_matrix.py` prints the exact
number and warns; on WSE-3 37.2 KB/PE by that model fails to link, 22.7 KB fits: `hypersparse_wse3/PORT.md`); `H ≥ 4`; their preprocessing is pure Python (~25 µs/nnz).
The real 5.28 B-nnz `G` is out of reach for their preprocessor and u16 limits;
our kernel's own ceiling at the full wafer is 2,431 nnz/PE (the memcpy element count).
