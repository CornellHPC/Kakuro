# DLD: general sparse triangular solve on WSE-3 (`trsv/dld/`)

Implementation of the general solver (`docs/design/solver.md`, "diagonal-rooted
2D line dataflow"), next to the Mikado-style 2D-cyclic kernel in `trsv/` (v1), which it generalizes.

Solves `L x = b` for any sparse lower-triangular `L` with a nonzero diagonal (rows in any topological
order). The host prescales (solver.md §2.1): `x = (I − N)^{-1} b~` with `N = −D^{-1}(L − D)` and
`b~ = D^{-1} b`. The GRG solve `y = (I − A)^{-1} x` of v1 is the case `D = I`, `N = A`, binary.

CS-3 results of the final kernels are in `RESULTS.md`, the commands that produce them in `REPRODUCE.md`.

## What changes relative to `trsv/` (v1)

| | v1 (`trsv/`) | DLD (`trsv/dld/`) |
|---|---|---|
| matrix | binary GRG adjacency, strictly lower in level order | any lower-triangular `L` with values and a diagonal (binary GRG = special case, adds only) |
| class of row/column `i` | `i mod S` | `π(i)`, a host table (`--classes cyclic` = v1, `tail` = tail packing) |
| sync unit | level (height) | round `r(i) = max_j (r(j) + [π(j) ≠ π(i)])`: edges inside a class do not advance the round |
| intra-class edges of a piece | impossible (no intra-level edges) | solved by the diagonal PE after the reduce, before the multicast (local solve, row order) |
| row reduce | one fadds chain over the whole half-row (`12.1·S` cycles fill) | two-phase: segments of `G` PEs (odd, ≈ √S) into leaders, leaders chain to the diagonal past the members' routers (`≈ 12G + (S/G)(12 + 2G)`) |
| schedule per PE | reduce chunk t, then receive column chunk t, then t+1 (lock step) | row and column threads independent; a row chunk is packed as soon as the column chunks it needs (`need[]`) are applied; the diagonal double-buffers so the multicast of piece t overlaps the reduce of t+1 |
| values | none | `nz_val`/`loc_val` f32 (`VALUED=1`): FMA in the scatter and the local solve |

Kept from v1: the layout lemma (`N[i, j]` on `PE(π(j), π(i))`, `x_i` born on the diagonal), column
multicast, sparse accumulator slots, chunk pieces, b~/x homing (`K/S²` per PE), the per-round TSC stamps
and the driver's I/O measurements.

Colors (5, identical binding on every PE, iq/oq 2–6): C0/C1 segment chain, L0/L1 leader chain, BC
multicast. Parity rule: east side sends `X[(px+1)%2]` and receives `X[px%2]`, west side the opposite,
so the diagonal gets its two halves on different colors and all colors are a function of `px` (one
program per memcpy column, as v1). `G` must be odd.

## Files

| File | Role |
|---|---|
| `dld_matrix.py` | the systems: binary GRG (same generator/files as v1), non-binary system on the GRG structure (`--val-seed`: `W = ±U(0.5,1.5)`, `D = ±U(1,2)`), general factor (`--general lap2d:n`: `U^T` of SuperLU on a weighted 5-point operator); float64 reference and componentwise scale |
| `dld_plan.py` | `π`, rounds, pieces, per-PE tables (`need`, local-solve tables), buffers, table → `N` rebuild, host emulator in the device's float32 order |
| `layout.csl`, `pe_program.csl` | routes (two-phase chains + multicast) and the per-PE two-thread program |
| `compile_dld.py`, `launch_dld.py`, `run_dld_test.py`, `run_dld.sh` | compile / stage / drive, as v1 (`--solves`, `--barrier`, `--rhs`, plus `--emulate`) |
| `test_dld_host.py` | host-only sweep: rebuild, v1 chunk equivalence, emulator vs float64 |
| `dld_io.py`, `io_native.c`, `io_model.py`, `test_io_host.py`, `sim_io.sh`, `hw_io.sh` | the per-solve host I/O: regions and index maps, threaded pack / unpack, the link model, host checks, simulator set, local build + launch |
| `prof_dld.py` | per-role breakdown of a `--prof` build's event log |
| `prof_cp.py` | measured critical path of one solve from every PE's event log (`--prof` + `--align` square build, driver `--prof-cp`): communication / apply / pack / local solve / task code, clock and threshold checks |
| `bound_study.py`, `test_bound_host.py` | latency lower bounds of a launch (one solve, the stored-once operator, a power step, a Lanczos step) for the build's schedule and for all class maps, the measured cycles as a factor above them, and every event of a whole-grid log against its floor (`docs/design/latency_bounds.md`); `--run lz:0-95:32` bounds a run of chained steps, `--calibrate` takes the floors from the logs (`--floors-json`: from an earlier run), `--start` gives the bounds on every PE's own clock; host test of the model |
| `sim_prof.sh` | simulator check of the event log: phase markers, both log formats, the log window, `--prof-steps` |

Errors are reported as `|x − ref| / max(1, scale)` with `scale = (I − |N|)^{-1} |b~|` (for a binary
GRG and `b ≥ 0` this is v1's relative error; for signed values it does not blow up where terms cancel).

## Kernel and plan options

The kernel options below are **on by default** (`compile_dld.py` builds the fastest kernel: `--combine 1 --autozero 1 --colbuf 2 --packnz 1`, and `--rp16 1` on the square kernel; pass `--combine 0 --autozero 0 --colbuf 1 --rp16 0` to turn them off). Two changes to the per-piece path are always on: no integer division,
and completion tasks call the scheduler directly.

| flag | what it does | needs |
|---|---|---|
| `../grg_reduce.py --fill F` | exact host reduction: one-input rows are aliases, intermediate rows fold into their consumers when `a*b - a - b <= F` | b only on samples, y only at mutations |
| `--contract` | the alias step alone, on any binary GRG | b only on rows without inputs |
| `--combine 1` (default) | a leader or diagonal takes its two streams concurrently through a FIFO DSD | kernel |
| `--autozero 1` (default) | a stage-2 send clears the buffer as it streams; pack skips the zero pass (not on the diagonal or a combining leader) | kernel |
| `--colbuf 2` (default) | second column receive buffer: the next receive starts before the apply | +`CHUNK`×4 B per PE |
| `--row-order ready` | earliest-ready rows first in a (class, round) | host |
| `--defer-outputs` | rows without consumers fire in one final round | host |
| `--classes near` | thin levels next to their latest input (`--near-rows`, default 256) | host; slower at small S |
| `--b-sources` | x H2D carries only the rows without inputs | b only there |
| `--outputs f.npy` | y comes back only for these rows (`y_pos`/`y_seg` tables) | host |
| `--prof N` | per-PE event log, compiled out at 0; `--prof-rects`, `prof_dld.py <log>`; `--prof-cp` (whole grid). Every task also logs its end (event 13, about 30 % more events): N ≥ 13 · MAX_CH + 2, else later events are dropped (the driver warns) | +N×8 B per PE |
| `--prof-words 1` | compact log, one word per entry (id, piece, TSC low 20 bits; the host unwraps), for builds with little free memory. Phase markers (event 14: solve begin, aligned start, DOWN begin / done, passes, projection, step end, end of launch) are in both formats. A launch stores the events `skip .. skip + N − 1` (exported `prof_window(skip)`, 0 at start); `run_pca.py --prof-steps op,pca:NF,lz:J` launches single steps from the aligned start (`PROFSTEP`: the launch's cycles) and on a logged build saves the whole grid's log of each, one more launch per window when a step makes more than N events per PE | +N×4 B per PE |

```bash
python3 ../grg_reduce.py --prefix $DATA/chr1.merged.igd.final --fill 8 --out $DATA/chr1_red   # chr1_red8_{A.npz,cutoffs.npy,outputs.npy,rhs.npz}
python3 compile_dld.py --S 755 --file $DATA/chr1_red8_A.npz --cutoffs $DATA/chr1_red8_cutoffs.npy --outputs $DATA/chr1_red8_outputs.npy \
    --b-sources --classes tail
python3 launch_dld.py --solves 10 --barrier --rhs $DATA/chr1_red8_rhs.npz
```

Built with SDK 2.10 (appliance 2.10.0 / container 2.10.1). `packed` is a keyword in 2.x, and `cslc` 2.10 crashes on a `while` loop in an
else-if sibling of `@map`.

## Placement, reduction and layout options (`docs/design/placement.md`, `docs/design/schedule.md`)

| what | how | effect on the CS-3 |
|---|---|---|
| per-row placement | `dld_place.py --file A.npz --cutoffs c.npy --out sched.npz`, then `compile_dld.py --schedule sched.npz` | −16.5 … −45.0 % against the `tail` class map on twelve genomes (six of them never seen by the tool) |
| reduce further, collapse the thin top (exact, host only; chr9, unseen, by the tool: −22.7 %) | `dld_autofill.py --base <prefix>_red --out sched.npz` (defaults: fills 8,16,32,64,128, collapse up to +5 % nonzeros, lane model) (`../grg_reduce.py`, `dld_collapse.py`) | chr21: 62,834 → 51,977 |
| start trim | `--trim 1` (square kernel; `dld_init` once per matrix) | −1 % |
| auxiliary join columns | `--S 755 --aux 28` + a schedule from `dld_place.py --layout aux:755` (`layout_aux.csl`, `pe_program_aux.csl`, `aux_geom.py`) | chr1 −13 %, chr21 −3 % |
| auxiliary join rows (all 755 classes kept) | `--S 810 --aux 14 --aux-rows 1` + a schedule from `--layout aux:810:14` (`layout_auxt.csl`, generated by `gen_layout_auxt.py`: do not edit) | chr21 −8 % against the square from the same start |
| aligned start | `--align AX,AY` (CS-3: 2.55,2.14): a change of clock, see `docs/design/schedule.md` §5.2 | |
| per-lane profile of a run | every run prints `ROUNDS_ROOT` (the end of each round on each class's root); `root_cmp.py A.npz c.npy file:sched.npz <log> --stagger 2.55,2.15` | where a model leaves the chip, per lane and round (`docs/design/schedule.md` §6) |
| lane model (streams at the opbench rate + the apply work of the lane's busiest PE, charged where it occurs) | `lane_fit.py predict A.npz c.npy sched.npz`; `lane_fit.py fit\|check runs.json`; `dld_autofill.py … --lane-model` | auxiliary kernels: the square's constants with one stream less, and on SDK 2.10 builds an apply factor of their own (1.299, fitted on 17 auxiliary-row runs) |
| 16-bit slot position table (square kernel) | `--rp16 1` (the default on the square kernel; 0 on simulator builds with both home tables balanced, where the SDK 2.10.1 simulator fails it: the CS-3 passes that combination) | 2 bytes less per accumulator slot (0.7 KB chr21, 2.3 KB chr1 at fill 32); chip: same cycles (61,571 / 61,497) |
| window by the lane model (the placer's own model cannot rank the windows on dense matrices) | the default of `dld_autofill.py` (`--lane-lams 0.5,1,2,4`; `--placer-model` for the placer's own figure), `LANE_JOBS=3`; `dld_place.py --keep-windows DIR` | CS-3, chr1: window 4 against 2: −5.9 % (fill 32), −5.7 % (collapsed), −7.1 % (fill 64), 5.5–7 KB less per PE; chr2 fill 8: a tie, 4 KB less; chr21: the lane model keeps the narrow window |
| the skinny top on one class instead of the collapse | `top_pack.py A.npz c.npy sched.npz --study \| --cut c --out new.npz` | one class: −0.05 % / +7 % / +61 % in the lane model for the top 108 / 1,693 / 12,752 rows of chr1 fill 64. `--chain 13` (rows follow their latest inputs' class; 18 → 14 rounds, no added nonzeros): CS-3 134,472 against 135,747 (−0.9 %); the collapse: −3.7 % |
| can the apply be a DSD operation? | `../opbench` modes 22–27 | no: `@map` is the cheapest indexed form; run operations pay from 3 elements and real schedules have almost none (opbench on the appliance simulator) |

Every run prints `LAUNCH_STAGGER` (how the host launch reached the PEs, from the per-PE clocks). Host checks:
`test_place_host.py`, `test_aux_host.py`.

## Per-solve host I/O (`docs/io_optimization.md`)

What sets the host I/O of a solve, and the options (all in copy mode):

| what | how | effect |
|---|---|---|
| balanced homes (the default; `--x-homes legacy --y-homes legacy` for the legacy tables) | `--x-homes balanced --y-homes balanced` | words per PE = ceil(busiest class / S) instead of the legacy layout's (chr21: y 14 → 4). CS-3: one solve complete 5.1 → 2.1 ms (chr21 square), 5.2 → 2.1 (chr21 aux rows), 14.4 → 7.2 (chr1 square), 15.3 → 7.3 (chr1 aux rows); kernel within 0.3 % except chr1 aux rows +1.2 % |
| regions cut to the PE columns with homes | `DevIO` (always; `crop=False` / driver letter `f`, e.g. `nbrf:1`, for the full width) | balanced homes are dealt round-robin from the first PE of a class's row, so a class with fewer rows than S leaves the last columns empty: chr21 / chr1 with 400,000 samples (530 per class) read x from 530 of 755 columns |
| b~ in k full PE columns | `--x-cols 16` (square and auxiliary-column kernels) | x padding 43 % → 3 % |
| class swaps that keep the rounds | `--balance-io` (`dld_plan.balance_sched`; works on `--schedule` builds) | chr21: y 4 → 3 words (2,624 swaps) |
| more memcpy channels | `--channels 32` or `48` with `CSLC=<cslc_x>` from `../streambench/mk_cslc_x.sh` (**unsupported configuration**) | link 7.1 → 8.8 / 9.9 GB/s, queued 11–11.5 GB/s |
| half-precision outputs | `--io16 y` (lossy: 11 bits, 4.9e-4 relative; the solve stays f32) | half the words of y. Do not use `x` / `xy`: rounding b is amplified where outputs cancel (0.19 relative on a random right-hand side, CS-3) and saves almost nothing |
| packed outputs | `--io16 y24` (top 24 bits of each f32: 3 words per 4 values, error 2⁻¹⁶ = 1.5e-5) or `--io16 y21` (21 bits: 2 words per 3 values, 2⁻¹³ = 1.2e-4); square kernel, ROW_MAJOR arrays, no scaling of b | between f32 and f16: chr21 (3 values per PE) y21 has f16's bytes (4.56 MB) at a quarter of its error; chr1 (17 values) 17 → 14 words (y24) or 12 (y21). The PE packs with a short scalar loop when it finishes (kernel cycles unchanged) |
| the whole application in one launch | `--fused` (+ `--fused-scale`): UP, the scaling by D and DOWN as ONE triangular system of 2K rows (`dld_matrix.fused_system`); b on the sample rows, outputs = the sample rows of the DOWN half; plan it with `fused_gate.py` (schedule = the two class maps one after the other) | the mutation vector never crosses the link: per `G D Gᵀ w` 1.64 MB in and 2.28 MB out instead of 8.2 MB each way (chr21; chr1 38 MB each way). No new kernel: the solver is general. The weight of a mutation node (`--fused-scale <npy>`: the number of mutations on it, or the sum of their D) needs values: `--valp 1` keeps them for the non-unit nonzeros only. |
| the fused kernel's rounds and a placement for its DOWN half | `fused_gate.py --fused-rounds seq` (the default: the UP plan's rounds, then the DOWN plan's) and `down_place.py` → `fused_gate.py --down-schedule` (the placer on the level-ordered DOWN matrix) | with the earliest round of every row a DOWN row shares its piece with UP rows and the piece waits for a weight from an unrelated class. chr21 on the CS-3, same flags: 153,146 cycles → 128,980 (rounds) → 123,930 (rounds + DOWN placement, −19 %); batches queued 0.329 → 0.292 ms per application. `lane_fit.py predict <A> <cutoffs> filer:<schedule>` (the schedule's own rounds; files from `fused_gate.py --lane-files-from`) is within 0.2–4 % |
| one caller applying the operator again and again | `DevIO.operator_map` / `apply_device` (driver `opr:1`): the caller's vector stays in the x array's layout, the H2D takes it as it is and one pass (y array → next x array) replaces unpack + pack; `--y-order xhome` (fused, opt-in) puts each output's home in the PE row of its sample's input home | chr21 on the CS-3, one job: complete 1.156 ms (pack, link, unpack) → 0.973 (link + one pass of 0.157 ms; 0.23–0.28 with `natural` homes). `xhome` slows the row-order unpack (0.18 against 0.15–0.17 ms): for feed-back callers only |
| a sample's input and output on the same PE | `fused_gate.py --same-homes` (classes of the output rows: `dld_plan.paired_homes`; `--same-from <schedule>` applies it to a schedule that exists) → `compile_dld.py --fused --same-homes` | the x region = the y region (530 × 755 PEs, one word each: 1.601 MB for 1.600 MB of values) with the same layout, so the y array of one application is the x array of the next: a caller in device layout does no host work between applications. chr21 on the CS-3: complete 0.73–0.75 ms one at a time (1.09–1.20 with pack + unpack), 0.37–0.40 queued, 0.27–0.28 with batches; kernel 118,971 cycles with `--same-slack 1` (the default) against 123,930 without same homes. chr1 (real weights): complete 0.940 ms one at a time (1.25–1.29 with `natural` homes, 12.79 as two solves), 0.537 queued, kernel 287,609 cycles, 33.1 KB per PE. On the SDK's 16 channels (supported `cslc`): chr21 0.807 ms one at a time, 0.384 queued, 0.341 with batches; chr1 1.049 and 0.546. Row-order unpack is slower than with `natural` homes: for callers that feed outputs back |
| same homes over half the PE rows (opt-in) | `fused_gate.py --same-homes --same-lanes 378 --same-words 2` → `compile_dld.py --fused --same-homes --same-words 2` (kernel `YDST`: the y_local slot of each output from a table, so the y array stays the next x array with two samples per PE); `test_io_host.py` `same_words_case`, `sim_io.sh sq_same2` | the samples' inputs in lanes 188..565, both regions (112, 188, 530, 378) × 2 words (1.603 MB). chr21 on `red128_c8`, CS-3: kernel 116.7–117.1 k cycles against 110.5–110.7 k; one at a time no gain (`opr:1` medians 0.784–0.796 against 0.775–0.777); queued singles **−9 to −12 %** (0.334–0.338 / 0.345–0.349 against 0.367–0.383 / 0.397–0.399); batches queued equal (0.262 against 0.263); `itr:8` 0.229 against 0.220; with the inputs in rows 0..377 (`--same-lanes-at 0`) the same (one at a time no gain, queued singles 0.334–0.335 against 0.382); `--same-words 2/4` without `--same-lanes` (the outputs in 265 / 133 PE columns, all rows): no gain one at a time or queued, kernel 119.0 k / 145.6 k cycles. chr1 does not fit (a third more nonzeros on the busiest PE). The SDK 2.10.1 simulator stops 2-word builds after about ten launches, cause not located (the CS-3 runs them) |
| the reduction rung of the fused system | per rung: `dld_place.py` on the UP matrix, `down_place.py` on its DOWN system, the lane model of both; then a fused build on the chosen rung | both halves run on one matrix and the DOWN half is the slower one, so the pair prefers more fill than the UP solve alone. chr21: fill 32 cut 9 (the UP solve's rung) 118,877 cycles → fill 128 cut 8 **110,504** on the CS-3 (fill 64 cut 9: 119,064; fill 128 cut 7: 112,852; fill 256 is slower in the model); 24.5 KB per PE. chr1 cannot take its next rung: fill 128 cut 10 with both halves placed needs 41,054 B per PE as the fused system with real weights (CHUNK 512) |
| several applications per launch, each on the result of the one before | kernel `dld_iter(m, σ, θ)` (a build with `--same-homes --batch NB`, m ≤ NB), `DevIO.apply_iter`, driver `itr:m` (reads v_m) / `itar:m` (all m results); `sim_io.sh sq_iter` | v_k = σ·(A v_{k−1} − θ·v_{k−1}) with the result fed back on the wafer: the output of a sample is on the PE that reads its next input, so nothing leaves the PE between two applications. Bit for bit equal to m single launches (simulator and CS-3). chr21 on the CS-3, per application: 0.705 ms (m = 1), 0.451 (2), 0.294 (4), **0.229 (8)**; on the SDK's 16 channels 0.232 at m = 8; all four results read back at m = 4: 0.436. A launch costs 0.56 ms + 0.16 ms per application (0.64 + 0.15 on 16 channels). chr1: 0.969 (1), 0.682 (2), 0.523 (4), **0.448 (8)**; on the SDK's 16 channels with `--batch 16`: 1.035 (1), 0.466 (8), **0.423 (16)**. chr21 on fill 128 cut 8 with `--batch 16`, 16 channels: **0.184 (16)**; with `--batch 64`: 0.165 (32), **0.155 (64)**, the asymptote: about the kernel (110,475 cycles = 0.147 ms at 750 MHz). The driver takes σ from a 10-step power iteration (the first step underestimates the growth: 16 applications overflow) |
| the worker's memory for the driver | `launch_dld.py --mem-gb N` / `DLD_LAUNCH_MEM_GB` (`SdkLauncher(resource_mem=)`; the SDK's default is 67 GiB, the worker nodes have 162 Gi) | the driver re-plans on the worker and is ended at its request: chr1 fused with real weights peaks at 70.2 GB |
| where one solve's time goes | driver `--modes ...,probe` (PROBE lines: host idle states, wake-up latency, the calls one by one, one transfer by size and by PE rows, huge pages, two threads) | chr21 fused, 0.75 ms: H2D call 0.13, kernel 0.16–0.20 (119–153 k cycles at 750 MHz), D2H 0.30–0.34, the rest b on the wire (inferred). A call that touches all 755 PE rows costs 0.09 ms (H2D) / 0.15 ms (D2H) before its bytes. Never keep the worker's other cores busy: with spinner threads a solve takes 22–33 ms |
| several right-hand sides per call | `--batch NB` (kernel `dld_batch`, `DevIO.solve_batched`, driver `bt:K`; square kernel, f32 I/O) | NB right-hand sides per H2D / launch / D2H; each PE starts the next one by itself. For small transfers, where a call's fixed cost counts: chr21 fused, per application, batches of 4 queued four deep 0.337 ms against 0.394 for queued singles (one batch at a time 0.604 against 0.827 for one solve at a time). Nothing for solves whose read is several MB |
| values only where they are not 1 | `--valp 1` (kernel `VALUED = 2`; with `--packnz 1`) | a valued system keeps `nz_val` for the non-unit nonzeros of each column chunk (stored last in the chunk's segment) instead of 4 B on every nonzero: what the fused operator's weights need |
| few outputs: read only their PE columns | `--y-range` (`dld_plan.output_range`; square kernel, a schedule built from the rounds) | with fewer outputs than PEs (fused: 400,000 on 755 × 755) every output row moves into a contiguous range of classes; the y read covers those full PE columns: 541 of 755, 2.28 → 1.63 MB |
| two-region y read | `--y-tail` (`dld_plan.tail_range`; square kernel) | the last word of the outputs only from the PE columns that need it: chr1 y 38.76 → 36.90 MB (132,323 class swaps). On the wafer, order alternating: one chr1-size read 4.01 ms against 4.14 (2–5 %), 2 % queued, nothing for chr21 |
| output homes in row order | `--y-order natural`, the default with `--y-homes balanced` (tables only: the same compiled kernel and words per PE; kernel cycles +0.2 % on chr21, within 2 % on chr1; `--y-order plan` = the round-robin homes) | the PE row of an output rises with its row number, so a ROW_MAJOR y array unpacks into row order as fast as a COL_MAJOR one (chr21 0.39 ms, chr1 0.97; with the round-robin homes 0.51 and 4.2 ms). COL_MAJOR arrays unpack slower with these homes on chr1 (1.31 against 0.94 ms): use them together with ROW_MAJOR |
| ROW_MAJOR host arrays | `DevIO(order="row")`: the default for a plan with `--y-order natural`; driver sequences `nbr:K`, `plr:K`, `blockr`, `barr` | one solve at 16 channels: chr21 1.56 → 1.40 ms, chr1 6.66 → 5.40 at the minimum and 6.96 → 6.19 at the median (−11 to −19 %); queued 1.10 → 0.92 and 5.69 → 4.99; at 48 channels 4–11 % for one solve, 1–6 % queued (same-job pairs). Use it with homes in row order, or when the outputs are taken in device order |
| the y read in column ranges | `DevIO(channels=n)` (`auto_y_parts`: ranges of at least 5 MB, at most 4, past 16 channels); driver `nb:1/4` | one large read at 48 channels: 38.8 MB in 3.61 ms against 4.39 (chr1 one solve with ROW_MAJOR: 4.33 → 4.00); nothing below 7 MB, at 16 channels, or for queued solves |
| queued solves | `DevIO.solve_queued` (driver `--modes pl:8`; `nb:8` = the same calls with the host work outside) | independent right-hand sides: max(in, out) per solve instead of the sum, and pack / unpack run while the link is busy |
| no barrier | any `nb` / `block` sequence | −0.5 … −0.7 ms (the barrier is only for timing the kernel: `bar`) |
| host pack / unpack | `dld_io.py` + `io_native.so` (`build_io_native.sh`; staged when present) | |

An application calls `io = dld_io.DevIO(pl, channels=n)` once (array order and column ranges by the rules above;
`mkw = dict(streaming=False, order=getattr(MemcpyOrder, io.memcpy_order), data_type=MEMCPY_32BIT)`, and `DevIO`
refuses keywords of the other order) and then `io.solve_queued(runner, x_id, y_id, bs, outs, xbufs, ybufs, mkw)`
per batch of right-hand sides (K = 1 for a solve that needs the previous result): every device call is
nonblocking, the outputs come back in ascending row order (`order="nat"`), device order or the plan's order.

`run_dld_test.py --modes nb:1,nb:8,pl:8,block,bar,legacy` times several sequences in one job, interleaved, and checks
every solve. Letters after a name: `r` ROW_MAJOR arrays, `d` (pl) outputs in device order, `s` (nb) polling wait;
`@T` host threads; `/m` the y read in m column ranges (`/a`: `DevIO`'s rule), e.g. `nbr:1/4`, `plrd:8`. Solves that follow each other without a gap can end the SDK 2.10.1 simulator (`sim_queue_repro.sh`); every queued solve on the CS-3 is correct: a fault of that simulator version, not of the kernel.
`hw_io.sh` builds one variant locally (SDK container) and launches it; `sim_io.sh` is
the simulator set; `test_io_host.py` the host checks; `io_model.py --build <dir>` prints words and predicted times
for every layout. DOWN (G v): `--down` (b on the mutation rows, outputs on the sample rows). Fused
(`G D Gᵀ w`): `--fused`; an output row r ≥ K of the 2K system is sample row 2K − 1 − r of the file's numbering.

```bash
# the fused operator: a placement for the DOWN half, gates + schedule (host), then a build as any other
python3 down_place.py --S 755 --build <UP build dir> --work <dir>/dn [--place-args "--lam 0.5,1.0,2.0"]
python3 fused_gate.py --S 755 --build <UP build dir> --down-schedule <dir>/dn/down_schedule.npz --chunks 1024 --fused-chunks 0 --y-range --work <dir>
# ... or, for a caller that feeds outputs back (vectors in device layout): the gate with --same-homes (no --y-range),
#     and the build with --same-homes in place of "--x-cols 16 ... --y-range"
python3 fused_gate.py --S 755 --build <UP build dir> --down-schedule <dir>/dn/down_schedule.npz --same-homes --chunks 1024 --fused-chunks 0 --work <dir>
CSLC=<cslc_x> bash hw_io.sh c21_fused <matrix prefix> <dir>/fused_schedule.npz - \
     "--x-homes balanced --y-homes balanced --x-cols 16 --fused --fused-scale <weights.npy> --valp 1 --y-range --y-slack 1 --batch 4 --channels 48 --chunk 0"
```

## PCA on the wafer

The end-to-end on-wafer PCA: power iteration on P Gᵀ D G P with the
demeaning, the deflation against the found components and the normalization done on the fabric in ONE all-reduce,
on this solver, so it gets every SpTRSV speed-up (placement schedules, I/O layouts):

| | `compile_dld.py --fused --same-homes --pca NPC` |
|---|---|
| K x = Gᵀ D G x | ONE solve of the fused 2K system (UP, D, DOWN: `dld_matrix.fused_system`) on the DLD kernel: rounds, two-phase reduce, pipelined pieces, combine / autozero / colbuf / packnz, placed UP (`dld_place.py`), placed DOWN (`down_place.py`), rounds UP then DOWN, the fused rung (chr21 fill 128 cut 8), same homes (x and y of a sample on one PE: no scatter at all) |
| D per mutation node | the sum over the node's mutations (`--fused-scale`: counts, or `dld_pca.py weights` = counts / (2p(1−p))) |
| demean / deflate / normalize | the vector [Σy, Σy·vᵢ, Σy², Σx·y, Σx·x] through the solve's own row reduce + column multicast, two passes (no new colors, queues or DSR sites) |
| start vector | demeaned and deflated on the wafer (`pca_project`) |
| eigenvalue | Rayleigh quotient xᵀKx / xᵀx, m steps per launch, read from one PE column (`pca_hist`) |

Kernel entry points (`pe_program.csl`, NPC > 0): `dld_pca(m, nf)` (m steps; each = solve, pass 1, pass 2,
projection), `pca_project(nf)`, `pca_store(slot)`; `pca_cyc` holds the cycles of the four parts, `pca_hist` the
per-step estimates. Host: `dld_pca.py` (weights, the float64 operator `FusedOp`, the eigsh reference, the float32
emulation of the step), `run_pca.py` (driver; `PCARES_*` lines), `launch_dld.py --pca "<args>"`,
`hw_pca.sh`, `sim_pca.sh`, `test_pca_host.py`, `test_pca_driver_host.py`.

```bash
python3 dld_pca.py weights --file <A.npz> --cutoffs <c.npy> --outputs <o.npy> --counts <mut_counts.npy> --out std.npy
python3 dld_pca.py ref --file <A.npz> --cutoffs <c.npy> --outputs <o.npy> --weights std.npy --k 32 --out ref.npz
# the schedule: fused_gate.py --same-homes as for any same-homes build (chr21: the red128_c8 one), then
CSLC=<cslc> bash hw_pca.sh c21_pca_std <prefix> <fused_schedule.npz> "--fused-scale std.npy --valp 1 --pca 32 --channels 16" \
     "--npc 30 --m 8 --runs 50:1e-4,3000:1e-6 --check --ref ref.npz --time-iters 256"
```

Simulator note: the per-step estimates are read from one full PE column. A 1 × 1 region read between launches makes the SDK 2.10.1 simulator segfault after 5–16 such reads; with full-column reads the same sequences run clean (`run_pca.py --probe`, `sim_pca.sh`).

### Lanczos (`dld_lanczos`, `lz_ritz`; `run_pca.py --lanczos mmax:tol:steps_per_launch`)

All 30 components from one Krylov basis instead of one component at a time. A Lanczos step is the PCA step above
with the Lanczos basis as the stored vectors, projected twice: all-reduce A on q_{j−1}, q_j only (the 3-term
recurrence, `pca_lo`), then all-reduce B on the unnormalized remainder against every basis vector (full
re-orthogonalization; its Pythagoras norm is safe because only rounding is removed). The kernel stores each new basis
vector (one word per PE) and widens the next projection, up to 32 steps per launch. The host solves the small
tridiagonal (α, β from `pca_hist`) and stops on the Ritz residual estimates; `lz_ritz` broadcasts the Ritz
coefficients through the all-reduce (one PE column contributes, each PE its slice) and every PE forms its samples'
components. Build with `--pca 136` (47,480 of 49,152 B per PE on chr21). CGS1 (one projection) breaks down in
float32 (β → 0 at step 48).

The default `--residual-backend fp64` reapplies the centered graph operator on the CPU to each returned component. Use `--residual-backend both` in the launcher's `--pca` arguments to also reapply the loaded FP32 fabric operator to the same vectors. The host computes both relative residual norms in FP64. Each `PCA_RESIDUAL_PAIR` line gives the values for one component. `PCA_VERIFY` reports the two verification times separately from the resident eigensolve. The `device` option uses only the fabric operator for residuals. An external reference can still check eigenvalues and component directions. A saved archive identifies device or paired verification in its `residual_backend` member.

```bash
CSLC=<cslc> bash hw_pca.sh c21_lz_unit <prefix> <fused_schedule.npz> "--pca 136 --channels 16" \
     "--npc 30 --runs 3000:1e-6 --lanczos 190:1e-6:32 --check --ref ref.npz --time-iters 256"
```

### The graph stored once (`compile_dld.py --mirror`, kernel MIRROR; `dld_mirror.py`)

The fused build above holds two table sets: UP's nonzeros and DOWN's (the transpose), placed separately. The mirror
build holds UP's only and runs DOWN as the exact transpose of UP's dataflow on them: every chunk backwards, the
gather `pk[pos] += w[slot]` over the same nonzero run, the two-phase reduce down PE columns and the multicast along PE
rows (the perpendicular routes, colors 5–9), the transposed local solve. Every node keeps its PE in both halves, so
nothing moves: D y stays where UP left y, a sample's output lands on its input's PE (`w_out`, the x layout). Queues
are bound per role (`--qrole 1`, implied): 3 + 3 per PE, 2 + 2 on the diagonal, within WSE-3's 6.
There is no shuffle between the sweeps.

CS-3, against the two-copy fused build (same rung, weights, driver):

| | two copies | stored once |
|---|---|---|
| chr21 per PE (ELF) | 47,648 B, 1,504 free | 43,584 B, 5,568 free (std weights 43,632) |
| chr21 power-iteration step (launch total) | 126,234 cycles | 111,636 (−11.6 %) |
| chr21 Lanczos queued step | 0.206 ms | 0.189 ms |
| chr21 Lanczos accuracy | cosines 1.000000, resid ≤ 1.1e-6 | cosines 1.000000, resid ≤ 9.1e-7 |
| chr21 solve stage of a PCA step (same driver) | 111,656 cycles | 98,195 (−12.1 %) |
| chr1 with PCA + Lanczos | ≈ 56 KB per PE: does not fit | CHUNK 768: 47,840 B (1,312 free); all cosines 1.000000 (basis cap 135: estimates 7e-6, not the 1e-6 asked) |

At the same CHUNK the stored-once operator is 10.8 % faster on chr21 and 3.6 % slower on chr1 (the split shows the
DOWN half: chr21's DOWN tail 46.8k against UP 51.7k, chr1's 151k against 147k; why is not measured).
The graph tables are a quarter of a chr21 PE (code 17.7 KB and the CHUNK buffers
16 KB are the rest), half of a chr1 PE.

```bash
python3 dld_mirror.py                                            # host emulator vs float64 (self-test)
bash sim_mirror.sh                                               # simulator, bit for bit vs the emulator
python3 dld_pca.py ref --mirror --file <A.npz> --cutoffs <c.npy> --outputs <o.npy> --k 32 --out ref.npz
PCA_MIRROR=1 CSLC=<cslc> bash hw_pca.sh c21_mir <prefix> <UP placement.npz> "--pca 136 --channels 16" \
     "--npc 30 --lanczos 190:1e-6:32 --check --ref ref.npz --time-iters 256"    # chr1 400k: add --chunk 1024 (47,152 B;
                                                                                 # 3.1 % faster per solve than 768;
                                                                                 # solves only on the CS-3, unit weights);
                                                                                 # chr1 500k: --chunk 768 --rp16 1 --pt16 1 (48,128 B;
                                                                                 # 7.2 % faster per solve than 512;
                                                                                 # PCA + Lanczos run, unit weights)
PCA_MIRROR=1 PCA_DRIVER=mirror PCA_LAUNCH_ONLY=1 bash hw_pca.sh c21_mir <prefix> x "" "--solves 6"   # solves only
```

**Host I/O of the stored-once operator.** A sample's output lands on its input's PE
(`w_out`, the x layout), so `DevIO` on a mirror plan uses the x side for both directions: one region, ROW_MAJOR,
`y_src = x_dst`; `operator_map` is the identity (the y array of an application is the x array of the next, as with
`--same-homes`) and `solve_queued`, `apply_device`, `solve_batched`, `apply_iter` work unchanged. The x homes take the
fewest PE columns that keep the words per PE (`x_cols` "auto", the `--mirror` default): chr21 / chr1 530 × 755 PEs,
chr1 500k 663 × 755 × 2 words. `--batch NB` builds on `--mirror` too (`dld_batch`, `dld_iter`:
w_out's NB blocks follow x_local's, the next input of `dld_iter` is the w_out block of the result before; y_local
keeps one block of UP's coupling values). `run_mirror.py --modes legacy,bar,nbr:1,opr:1,plr:8[,btr:K,itr:m,itar:m]`
times and checks each path in one job. Lanczos (`run_pca.py`): the Ritz read takes kk·SMP words per batch from the
cut region, double-buffered, with the gather of batch b while the wafer forms batch b + 1 (`190:1e-6:32:s`: the serial read).

What stays on the host: the tables and the weights D, once per matrix (the standardized D needs the allele
frequencies: one float64 UP solve at build time), the random start vector of each
component (demeaned and deflated on the wafer) and the components read back as the result. The sample-space centering,
the deflation, the normalization and the eigenvalue estimate run on the wafer.

The auxiliary-row kernel (`pe_program_aux.csl`) has none of the fused operator's features (partial
values `VALUED = 2`, same homes, batched launches), and on chr21 auxiliary rows are 3.4 % slower than the best square
(chr1–chr11: 2–8 % faster for one UP solve), so the square kernel is the fast one for this matrix.

## Running

```bash
python3 test_dld_host.py                                        # host sweep
export CSLC=<cslc wrapper> CS_PYTHON=<cs_python wrapper>      # SDK 2.10.1 container (REPRODUCE.md §0)
DLD_SOLVES=2 DLD_BARRIER=1 DLD_EMULATE=1 ./run_dld.sh 8 --preset tiny --local
./run_dld.sh 8 --K 5000 --levels 8 --val-seed 1 --local         # non-binary
CSLC=... bash hw_io.sh <name> <matrix prefix> <schedule.npz> <rhs.npz> "<flags>"   # full-wafer build (2.10.1) + CS-3 launch
```

To compare the CPU and wafer PCA algorithms, pass `--solver wafer-lanczos --check-steps 32 --seed 2024` to `experiments/io_eval/benchmark_pca_cpu.py` and use `--lanczos 135:1e-6:32 --lanczos-seed 2024` on the 136-vector wafer build. Both use the same FP32 starting samples and test all 30 estimated relative residuals at each check. The CPU computes in FP64. Compare `CPU_LANCZOS` and `LANCZOS_START` for the starting-vector digest, and inspect the independently recomputed residuals for both runs. The default CPU mode uses SciPy ARPACK.
