# Why the SpMV is faster when built with SDK 1.4.0 than with SDK 2.10

**Answer: the compiler.** The 12-instruction `@map` scatter loop takes 16 cycles per nonzero when SDK 1.4.0's
`cslc` builds it and 18 when SDK 2.10's does. The reason is register allocation: 2.10 puts both indirect pointers in
one register, R6. It is not simulator vs chip, not WSE-2 vs WSE-3, and not a different SpMV.

**Byte offsets beat both compilers.** Cerebras suggested one u32 table per nonzero of packed BYTE
offsets, `rc = (row*4) | ((col*4) << 16)`, and a callback that indexes `[*]u8` views of y and x. Under SDK 2.10 the
loop is 9 instructions and **15 cycles per nonzero** (element indices: 18; 1.4.0's 16). It is the SpMV default
(`compile.py --rcb 1`). The same change in every DLD `@map` callback saves 1–2 cycles per element.
See "Byte offsets" below.

## The observation

All runs below are on the same CS-3 (Neocortex, WSE-3). Every build is `--arch=wse3`, from the same
`cerebras/` source.

| build | runs | local SpMV (max over PEs) | fit |
|---|---|---|---|
| SDK 2.10 appliance `cslc` | 17 runs | e.g. weak ρ=1 43,048 | 18·max_nnz + 46, to the cycle |
| SDK 1.4.0 Perlmutter `cslc` | 10 paper configs + 8×8 | weak ρ=1 38,268; 8×8 13,740 | 16·max_nnz + 44, within one cycle |

The reduction (total − local) agrees within 1.2 % (within 0.6 % in 9 of the 10 paper configs), so only the local
`@map` differs.

## Both compilers on both simulators

Same source, same params, built with both SDKs; each binary runs on **both** simulators with `SIMFABRIC_DEBUG=inst_trace`. The cycles follow the binary.

2×2 grid, `mat_16x512.npz` (per-PE nnz 96 / 202 / 321 / 498). Local-SpMV cycles of the 498-nnz PE, and the loop
period from the trace:

| binary built by | run on SDK 1.4.0 sim (Perlmutter) | run on SDK 2.10.1 sim (SDK container) |
|---|---|---|
| SDK 1.4.0 `cslc` | **8,014** = 16·498 + 46, period 16 ×498 | **8,014** |
| SDK 2.10.1 `cslc` | **9,010** = 18·498 + 46 | **9,010**, period 18 ×498 |

The 96-nnz PE gives 1,582 (= 16·96 + 46) and 1,774 (= 18·96 + 46). All runs `PASS`.

## The loop (one steady-state iteration, PE (1,1), from `loop_trace.py`)

Both compilers emit 12 instructions. Each index needs a shift, an add and a shift to become a word address. Then the
loop loads x, loads y, does `FADDS` and stores y. The difference is which register holds each pointer.

SDK 1.4.0: y pointer in **R6** and x pointer in **R7**, both formed before any load. The two loads issue back to back,
with one address→load stall.
```
+0  FMOV32 R3,R2 <- [S1DS2]      row index (DSD stream)
+1  FMOV32 R1,R0 <- [S1DS1]      col index
+2  SLL16  R9 = R2 << 2
+3  SAR16  R9 = R9 >> 1
+4  ADD16  R6 = R9 + R5          y pointer
+5  SLL16  R9 = R0 << 2
+6  SAR16  R9 = R9 >> 1
+7  ADD16  R7 = R9 + R8          x pointer
+10 FMOV32 R1,R0 <- [R7]         x   (waits for R7)
+11 FMOV32 R3,R2 <- [R6]         y
+12 FADDS  R1,R0 = R3,R2 + R1,R0
+13 FMOV32 [R6] <- R1,R0         store y
+16 next iteration
```
SDK 2.10: **R6 for both** pointers. The y pointer can only be written into R6 after the x load has issued, so the y
load waits a second time.
```
+0  FMOV32 R1,R0 <- [S1DS2]      row index
+1  FMOV32 R3,R2 <- [S1DS1]      col index
+2  SLL16  R9 = R0 << 2
+3  ADD16  R9 = R9 + R5          y byte address
+4  SLL16  R14 = R2 << 2
+5  ADD16  R14 = R14 + R8        x byte address
+6  SLR16  R6 = R14 >> 1         x pointer
+9  FMOV32 R1,R0 <- [R6]         x   (waits for R6)
+10 SLR16  R6 = R9 >> 1          y pointer, same register
+13 FMOV32 R3,R2 <- [R6]         y   (waits again)
+14 FADDS  R1,R0 = R3,R2 + R1,R0
+15 FMOV32 [R6] <- R1,R0         store y
+18 next iteration
```
In the whole 2.10 program, `[R6]` is the only register used as an indirect-memory pointer (4,001 uses). R7 still
appears as an ordinary data register (200 uses). The 1.4.0 program uses `[R6]` 2,884 times and `[R7]` 1,117 times,
one x load per nonzero.

**The chip builds carry the same loops** (`elf_func.py local_spmv --loop 22:34`):
- The appliance build that measured 50,648 cycles (weak ρ=1) has a loop byte-identical to the
  fresh SDK 2.10.1 builds: both loads read `[R6]` (low halves `0d80`, `0d82`).
- The SDK 1.4.0 chip build has the 1.4.0 loop: `[R7]` then `[R6]` (`0dc0`, `0d82`).

## Source variants do not recover the 16 cycles under 2.10 (2.10.1 simulator)

Every variant gave 9,010 cycles, an 18-cycle period:
- `variants/v1.csl`: load x into a local first.
- `v2.csl`: explicit pointers and temporaries.
- `v3.csl`: sized-array pointer arguments.
- `v4.csl`: index the globals directly.

`cslc` exposes no scheduling or register-allocation flags.

## Consequences

- An SDK 1.4.0 build is 11 % faster on the local part of this SpMV. Such a build measured 45,859 cycles;
  the same kernel under SDK 2.10 measured 50,648.
- DLD builds as a whole run 2–6 % faster under 2.10, so the faster compiler depends on the kernel.

## Byte offsets (Cerebras' suggestion)

SpMV, SDK 2.10.1 container + simulator, `mat_16x512.npz` 2×2 (PE (1,1) = 498 nnz) and a 1×2 case whose column byte
offsets reach 33,596 (bit 31 of `rc` set, 198 nnz). Every run PASS:

| variant (`mk_variants.py`; first rows: packed on the PE before the timer) | loop | cycles/nnz | local max |
|---|---|---|---|
| base: `row_indices` + `col_indices` (i32) | 12 instr | 18 | 9,010 |
| packed element indices `row | col << 16` | 11 | 17 | 8,505 |
| packed u16-word offsets (`[*]u16` views) | 11 | 17 | 8,505 |
| **packed byte offsets (`[*]u8` views): kernel `RCB = 1`, host-packed** | **9** | **15** | **7,509 = 15·498 + 39** |
| `RCB = 1`, 1×2, offsets ≥ 32,768 | | 15 | 3,009 = 15·198 + 39 (RCB 0: 3,610 = 18·198 + 46) |

The 9-instruction loop (`loop_trace2.py`, PE (1,1)):
```
+0  FMOV32 R1,R0 <- [S1DS1]        the u32: R0 = row*4, R1 = col*4 (no shifts)
+1  ADD16  R9  = R0 + R5           y byte address
+2  ADD16  R14 = R1 + R8           x byte address
+3  SLR16  R6  = R14 >> 1          word address (the R6-only pattern stays: two stalls)
+6  FMOV32 R1,R0 <- [R6]           x[col]
+7  SLR16  R6  = R9 >> 1
+10 FMOV32 R3,R2 <- [R6]           y[row]
+11 FADDS  R1,R0 = R3,R2 + R1,R0
+12 FMOV32 [R6] <- R1,R0           y[row] = ...;  next element at +15
```
It removes the two `SLL16 <<2` of the base loop and one of the two index streams. The table is half the size: 4 B per
nonzero instead of 8.

DLD callbacks, `mapbench/` (one PE; each callback copied from the DLD kernel, element indices (`trsv/dld/ablation_element_index/pe_program.csl`)
against the byte form (`trsv/dld/pe_program.csl`), n = 256 and 512, every result equal to a float32 emulation bit for bit). Cycles per element:

| callback (DLD use) | element indices | byte offsets |
|---|---|---|
| `scatter_add_pk` (UP apply, PACKNZ) | 17 | 15 |
| `scatter_fma_pk` (valued apply) | 19 | 17 |
| `loc_add` / `loc_fma` (diagonal local solve) | 17 / 19 | 15 / 17 |
| `gather_add_pk` / `gather_fma_pk` (mirror DOWN pack) | 17 / 19 | 15 / 17 |
| `scatter_store` / `scatter_store16` (pack) | 11 | 10 |
| `gather_slot32` / `gather_slot16` (mirror DOWN unpack) | 8 | 7 |

The byte table in an i32 array with `@bitcast(u32, q)` (the DLD's `nz_slot` storage) costs the same: 15 / 17 / 15.
The square, mirror and aux-rows kernels use these callbacks.
`dld_plan.build_buffers` encodes `nz_slot`, `loc_pair` and `red_pos` × 4, and the host
decoders (`nz_tables`, `red_pos_table`, `loc_pair_table`) undo it. Offsets stay below 65,536
because every array fits in 48 KB.

Whole DLD kernels on the 2.10.1 simulator, element indices against byte offsets (S = 8–16):
- `sim_io.sh`: 36 / 36 cases PASS in both arms (square, fused, same homes, `dld_iter`, aux rows); kernel −3.5 … −8.5 %.
- `sim_mirror.sh`: 6 / 6 PASS, bit for bit; −4.1 … −8.5 %.
- The PCA + Lanczos case `mp8`: the same eigenvalues in both arms.

At S = 755 the solve is more communication-bound. The lane model's what-if (apply × 15/17) gives −1.8 % on chr21
square.

`python3 elfsec.py <out A> <out B>` compares the loadable sections of every ELF of two builds.

Reproduce: `cd mapbench && CSLC=... CS_PYTHON=... bash mb.sh` (all modes); `python3 mk_variants.py <pe_program.csl> <dir>`
writes the SpMV variants; `python3 loop_trace2.py sim.log P5.2 498` prints every loop run about 498 times.

## Byte offsets on the CS-3

Both arms passed: SDK 2.10.1 container builds, `RCB = 1` (compile.py's default), `y = A @ x` verified. The local
SpMV term is 15·max_nnz + 37 on the chip, against 15·n + 39 on the 2.10.1 simulator.

8 × 8, max_nnz 856 (local max 12,877):
```
RESULT,856,11437,12082.0,12877,462,998.3,1922,12670,13080.3,13415,PASS
RESULT_REPTSC,ours,8,8,barrier=0,tsc_min=13415,tsc_max=13415,bar_min_ms=0.000
RESULT_E2E,ours,8,8,51392,0.00055,0.00032,0.00077,0.00002,0.00043,0.00209,0.00108,0.00116,3,PASS
```
Weak ρ = 1, 755 × 1170 PEs, max_nnz 2,389, 1,943,103,044 nonzeros, 16 channels (local max 35,872, total 43,470;
the element-index kernel took 50,648 on SDK 2.10):
```
RESULT,2389,30142,33032.5,35872,153,5495.9,12069,33346,38528.4,43470,PASS
RESULT_REPTSC,ours,755,1170,barrier=0,tsc_min=43470,tsc_max=43470,bar_min_ms=0.000
RESULT_E2E,ours,755,1170,1943103044,0.60345,0.56451,0.72343,0.00005,0.07323,1.96467,0.95259,0.97023,3,PASS
```
`RESULT` fields: max_nnz, then T_local min / mean / max, T_reduce min / mean / max, T_total min / mean / max, status.

## Reproduce

`run_sdkdiff.sh <work dir> <tag>` reads `tree.tar` and `mat_16x512.npz` from the work dir. It builds the element-index
form of the tables above (`RCB=0`, the default; `RCB=1` for the byte form). `tree.tar` is
`git archive HEAD cerebras testing trsv/sdk_compile.py trsv/sdk_tools/{cslc,cs_python,package_artifact.py}
trsv/launch_wd.sh trsv/launch_trsv.py`.

```bash
python3 gen_matrix.py                                   # mat_16x512.npz, next to tree.tar in the work dir
# SDK 2.10.1 container (PY: a python with numpy, for compile.py)
PY=<python> CSLC=<cslc wrapper> CS_PYTHON=<cs_python wrapper> bash run_sdkdiff.sh <work dir> s210
# Perlmutter, SDK 1.4.0 (load the image and run in ONE ssh session: podman images are per login node; the
# wrappers inside tree.tar are needed)
podman-hpc load -i $CS_IMAGE_TAR; module load python
USE_TREE_WRAPPERS=1 bash run_sdkdiff.sh <work dir> s14
python3 loop_trace.py <tag>/tree/testing/sim.log P5.2 498   # loop body, one iteration, period histogram
python3 mk_variants.py <pe_program.csl> <out dir>          # source variants (variants/ holds v1..v4)
```
