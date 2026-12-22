# 2D-cyclic block triangular solve on WSE-3 (`trsv/`)

Solves `y = (I - A)^{-1} x` for the GRG adjacency `A` (strictly lower
triangular in level-set order) entirely on chip, with a 2D-cyclic block
distribution. This is the core of
the Mikado formulation (`G^T w = M (T (S^T w))`, `T = (I-A)^{-1}`): the
selector products `S^T`, `M` are host-side scatters/gathers.

## What runs where

| Node | PE placement |
|---|---|
| `A[i, j]` | `PE(px = j mod S, py = i mod S)` |
| partial sums of row `i` | PE row `i mod S`, reduced to the diagonal `PE(p, p)` |
| finalized `y_j` | broadcast down PE column `j mod S` from the diagonal |
| `x_i` | PE `(cpos mod S, i mod S)` of `i`'s row chunk (K/S² values per PE) |
| `y_j` (output copy) | PE `(j mod S, cpos mod S)` of `j`'s column chunk |

Per level `m` (chunks of `CHUNK` nodes per residue): every PE row packs its
level-`m` accumulators into a dense chunk (zeros for untouched rows, plus the
`x` values it homes), reduces it along the row with an `fadds` chain into the
diagonal (west half eastbound, east half westbound), the diagonal multicasts
the finalized chunk down its column through the routers, and every PE
scatter-adds the received values into the accumulators of all higher levels
(right-looking: one broadcast per source level feeds every destination level).
There is no barrier; dependencies are carried by the data. `H+1` communication
rounds total, not `H(H+1)/2`.

Accumulators are **sparse** (one slot per distinct local row, ≤ nnz/PE), so
memory is `~16 B/nnz` plus `8 B` per homed value, independent of `K/S`.

## Files

| File | Role |
|---|---|
| `layout.csl` | S×S grid, chain colors (E0/E1 eastbound, W0/W1 westbound), broadcast color BC; routes only — the PE code is identical everywhere (roles decided at runtime from `px, py`), so cslc builds one program per memcpy column |
| `pe_program.csl` | per-PE state machine: pack → chain reduce → (root) multicast → receive → scatter-add |
| `trsv_gen.py` | GRG-like **multi-tree** DAG generator (keeps `T` binary so `y` stays bounded), heights/level ordering for a real adjacency, float64 reference solve |
| `trsv_partition.py` | 2D-cyclic partition → per-PE tables, flat memcpy buffers, `reconstruct_A` self-check, host **emulator** of the device algorithm, `gather_y` |
| `predict_trsv.py` | memory + cycle model (`--sweep-S`) |
| `test_host.py` | host-only validation (no SDK): tables → A round trip, emulator vs reference |
| `compile_trsv.py` | remote compile (full-wafer `762,1172`), sizes params from the plan; `--chunk 0` auto-halves CHUNK until ≤ `--mem-budget` |
| `sdk_compile.py` | shared `SdkCompiler` wrapper: 8 cores / 16 GiB on the management node (`CSL_COMPILE_CPU`/`CSL_COMPILE_MEM` override), prints compile wall time; used by every compile script here and in `experiments/spmv_compare` |
| `launch_trsv.py` / `run_trsv_test.py` | stage + run on the CS-3; H2D tables, launch, D2H `y` + per-level TSC, verify |
| `run_trsv.sh` | `./run_trsv.sh S [flags]` = compile + launch |

## Validation status

* Host side: `python3 test_host.py` sweeps S ∈ {1,2,3,4,7,8,13,16}
  with chunk sizes smaller and larger than S; all cases rebuild `A` exactly
  from the per-PE tables and the emulated solve matches the float64 reference
  to ~2e-7 relative. A 1M-node / 7M-edge case at S=64 also passes; the
  chr21-sized synthetic (6.04M nodes, 96.6M edges) plans to 13.6 KB/PE at S=755
  and 35.9 KB/PE at S=320.

## Running on Neocortex

```bash
source $SDK_VENV/bin/activate && cd trsv
./run_trsv.sh 8   --preset tiny --sim            # simulator smoke test
./run_trsv.sh 32  --preset small                 # ~122k nodes / 1.5M edges, hardware
./run_trsv.sh 128 --preset medium                # ~1M / 13M
./run_trsv.sh 320 --preset large --chunk 2048    # ~3M / 40M
./run_trsv.sh 755 --preset chr21 --chunk 1024    # chr21-sized synthetic, full square grid
./run_trsv.sh 320 --preset chr21 --chunk 2048    # predicted sweet spot
```

Before any of those, check memory and the cycle model:

```bash
python3 test_host.py --preset chr21 --S 755 --chunk 1024 --plan-only
python3 predict_trsv.py --sweep-S --K 6088637 --nnz 91467812 --levels 31 --leaves 400000
```

Look for `verify: ... -> PASS` and the `RESULT,` line; the per-level table
gives the critical path per level (max over PEs), which directly measures the
chain hop cost `c` and the router hop cost (compare with `predict_trsv.py`).

### Real adjacency

The kernel needs the GRG **adjacency** (nodes × nodes, one nonzero per edge),
not the genotype matrix (samples × mutations) used by the
SpMV runs. Export it as a scipy CSR `.npz` with `A[i, j] = 1` for edge
`i -> j` (parent → child) in any order; `compile_trsv.py --file A.npz`
computes heights and reorders. If you already have level cutoffs in that
order pass `--cutoffs cut.npy`. The Mikado artifacts
(`github.com/CornellHPC/mikado`, `pygrgl_spmv.simple_convert`) produce the
blocked `.grg_spmv` form from a `.grg`; dumping its blocks to COO gives this
matrix. Sizes for the simulated 200k cohort, chr21: 6,088,637 nodes,
91,467,812 edges (paper, Supplementary Table 6).

## Experiments and tools

* `iobench/` — memcpy bandwidth vs channels/size + launch round trip on a dummy buffer (`./run_io.sh`).
* `abbench/` — memcpy time for **A tables and b (x) at the solve's real sizes**, y read-back, channel
  sweep, no solve (`./run_ab.sh 755 "8 16" --file ... --cutoffs ... --chunk 2048`).
* `run_trsv.sh` with `TRSV_SOLVES=10` — per-solve host I/O vs on-chip solve time.
* `grg_to_adj.py` — `.grg` → `prefix_A.npz` + `prefix_cutoffs.npy` + meta (pygrgl); height
  order with ties by GRG id, as in the paper. `run_real.sh <grg> <S> [flags]` converts once and runs.
* `run_trsv_test.py` prints the A-table H2D and the x H2D as separate transfers (GB/s each);
  with `--solves N` also per-solve x/y I/O vs on-chip time (`RESULT_IO,` line).
* `../experiments/spmv_compare/` — our SpMV vs Cerebras `spmv-hypersparse`.

## Knobs

* `S` — grid side. Chain latency grows with `S`, local work shrinks with `S²`;
  the model puts the optimum for chr21 near S≈256 (38.9 KB per PE at CHUNK 1024). `S ≤ 755`.
* `--chunk` — max nodes per reduce/broadcast chunk. Keep it ≥ the largest
  level per residue (`largest level per residue` in the plan output) so each
  level is a single round; buffers cost `8·CHUNK` bytes.
* Synthetic size: `--preset {tiny,small,medium,large,chr21}` or
  `--K N --levels L [--leaves n --b1 b]`; `--seed` (the worker regenerates the
  same matrix from the seed, nothing is staged).
