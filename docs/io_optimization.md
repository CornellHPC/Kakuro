# SpTRSV per-solve I/O on the CS-3

The kernel takes 0.07–0.18 ms per solve (750 MHz), and the host I/O sets the time of a solve. This write-up measures it
on every front: bytes moved, link rate and channel use, overlap with the kernel, streaming vs copy, host-side work.

**Clock.** Kernel times computed here from TSC cycles (as the drivers' `tsc_ms`) use 850 MHz unless marked. At the
paper's 750 MHz they are 13 % larger (× 850/750); the overlap test measured the TSC at 737 MHz (§9). Cycle counts and
wall-clock times (transfers, complete solves) do not depend on the clock.

Labels: **HW** = measured on the CS-3 (all transfers and solves checked); **sim** = SDK 2.10.1 fabric simulator;
**host** = host-only; **model** = `trsv/dld/io_model.py` with the HW-fit constants below.

## Result

**In short** (**HW**, CS-3, f32, every result checked; like is compared with like):

- **One SpTRSV with the host at both ends** (b in, solve, x out; legacy homes and the `legacy` sequence against balanced homes, ms per solve,
  one at a time / 8 or 4 queued): chr21 UP 5.5 → 1.52 on the SDK's 16 channels and 1.20 on 48 (3.6× / 4.6×),
  queued 4.06 → 1.07 / 0.64; chr1 UP 12.32 → 6.02 / 4.39–4.57 (2.0× / 2.7–2.8×), queued 11.21 → 5.43 / 3.44–3.54.
  Mostly bytes (chr21 moved 39 MB for 8.2 MB of values), then channels and the host's array order.
- **The operator `G D Gᵀ w` with the host at both ends of every application**: as two solves (the mutation vector
  out and back in between) 3.91 ms on chr21 and 12.79 on chr1 with the layouts above; as ONE triangular system of 2K
  rows (§6–§7) 0.71–0.75 and 0.94–0.97 ms (16 channels: 0.81 / 1.05). This is a different method (nothing crosses
  the link between UP and DOWN), not a faster transfer of the same data.
- **On chip** (the vector stays on the wafer between applications, §8): one write and
  one read per run (chr21 about 0.57 ms in all, whatever the number of steps), and per step 0.155 ms at 64 steps
  (chr21; the kernel alone is 0.150 ms) and 0.42 ms at 16 (chr1).

Per-solve host I/O on the CS-3, ms per solve (min over 8–20 repetitions; the sequences of one row ran interleaved in
one job; every solve checked against pygrgl). "One solve" = x H2D, launch, y D2H, nonblocking, one wait. "Queued" =
K independent right-hand sides per wait.

| chr21 (fill 32 collapsed, 3.56 M rows, 1.65 M outputs) | channels | x + y MB | one solve | queued (K) |
|---|---:|---:|---:|---:|
| legacy homes, `legacy` sequence (whole rectangle, blocking, barrier) | 16 | 4.56 + 34.20 | 5.5 (5.48, 5.53) | |
| legacy homes, region calls | 16 | 4.56 + 34.20 | 5.12, 5.21 | 4.06, 4.10 (8) |
| balanced homes, x in 16 columns, class swaps | 16 | 1.64 + 6.84 | 1.52 (1.53, 1.52) | 1.07 (8) |
| the same, 32 channels (unsupported front end) | 32 | 1.64 + 6.84 | 1.22 | 0.69 (8) |
| the same, 48 channels (unsupported front end) | 48 | 1.64 + 6.84 | 1.20 | 0.64 (8) |
| + half-precision outputs (`--io16 y`, lossy) | 48 | 1.64 + 4.56 | 0.97 | 0.47 (8) |
| + half-precision b too (`--io16 xy`: not worth it, §2) | 48 | 0.82 + 4.56 | 0.91 | 0.47 (8) |
| DOWN (G v), tail classes | 48 | 6.62 + 2.28 | 1.29 | 0.73 (8) |

| chr1 (fill 64 collapsed, 15.9 M rows, 9.21 M outputs) | channels | x + y MB | one solve | queued (K) |
|---|---:|---:|---:|---:|
| legacy homes, `legacy` sequence | 16 | 4.56 + 86.64 | 12.32 | |
| legacy homes, region calls | 16 | 4.56 + 86.64 | 11.57 | 11.21 (4) |
| balanced homes, x in 16 columns | 16 | 1.64 + 38.76 | 6.02 | 5.43 (4) |
| the same, 48 channels (unsupported front end) | 48 | 1.64 + 38.76 | 4.57 | 3.54 (4) |
| + two-region y read (`--y-tail`; another job) | 48 | 1.64 + 36.90 | 4.39 | 3.44 (4) |

**The application in one launch (§6).** `z = G D Gᵀ w` is an UP solve, a scaling and a DOWN solve; as two solves
the mutation vector (6.6 MB on chr21, 36.8 MB on chr1) crosses the link twice. UP, the scaling and DOWN are one
triangular system of 2K rows, which the unchanged solver runs (`--fused`): b on the sample rows in, the sample rows
out. Per application on the CS-3, 48 channels, ms (min; every solve checked; weights = the mutation count of every node: `G Gᵀ w` itself).

| chr21 | x + y MB | I/O, one at a time | complete (pack, link, unpack) | I/O, queued (8) | pipelined complete (8) |
|---|---:|---:|---:|---:|---:|
| two solves (UP + DOWN, the best layouts above) | 1.64 + 6.84, then 6.62 + 2.28 | 2.43 | 3.91 | 1.51 | 1.74 |
| **fused, weights = mutations per node (`G Gᵀ w`; valued tables), `--y-range`, `--batch 4`** | 1.64 + 1.63 | **0.836** | 1.112 | **0.408** (singles), **0.322** (batches of 4, four deep) | 0.472 (singles), 0.544 (batches: pack + link + unpack) |
| the same with values on the non-unit nonzeros only (`--valp 1`, 23.9 instead of 26.6 KB per PE) | 1.64 + 1.63 | 0.812 | 1.154 | 0.385 (singles), 0.329 (batches) | 0.531 (singles), 0.627 (batches) |
| + rounds UP then DOWN, DOWN half placed (§6: kernel 153 k → 124 k cycles) | 1.64 + 1.63 | 0.776 | 1.174 | 0.378 (singles), 0.292 (batches) | 0.570 (singles) |
| **+ a sample's input and output on the same PE (`--same-homes`, §7), the caller's vectors in device layout: no host work** (kernel 119 k) | 1.60 + 1.60 | **0.744** | **0.746** | **0.402** (singles), **0.276** (batches): also the complete time | |
| **the same on the SDK's 16 channels (the supported compiler)** | 1.60 + 1.60 | 0.805 | **0.807** | **0.384** (singles), 0.341 (batches): also the complete time | |
| **8 applications per launch, each on the result of the one before (`dld_iter`, §8)**: per application, complete | 1.60 + 1.60 per launch | **0.229** (48 channels), **0.232** (16) | the same | | |
| the same on the reduction rung chosen for UP + DOWN together (fill 128, cut 8; §6: kernel 110.5 k cycles) | 1.60 + 1.60 per launch | **0.214** | the same | 0.367 (independent singles queued) | |
| **16 applications per launch**, the same rung, the SDK's 16 channels (`--batch 16`) | 1.60 + 1.60 per launch | **0.184** | the same | | |

| chr1 | x + y MB | I/O, one at a time | complete | I/O, queued (4) | pipelined complete (4) |
|---|---:|---:|---:|---:|---:|
| two solves (UP 4.031 / 5.257 / 3.407 / 3.740 + DOWN 4.290 / 7.533 / 3.517 / 4.764) | 1.64 + 38.76, then 36.87 + 2.28 | 8.32 | 12.79 | 6.92 | 8.50 |
| **fused, real weights** (`G Gᵀ w`: mutations per node; `--valp 1 --rp16 1`, CHUNK 512; 31.85 M rows, 1.1 B nonzeros; kernel 306 k) | 1.64 + 1.63 | **0.971** | **1.254** | **0.558** | **0.632** |
| **+ rounds UP then DOWN, DOWN half placed** (kernel 283 k) | 1.64 + 1.63 | 0.977 | 1.293 | **0.527** | **0.611** |
| **+ a sample's input and output on the same PE (`--same-homes`, §7), the caller's vectors in device layout: no host work** (kernel 288 k) | 1.60 + 1.60 | 0.938 | **0.940** | **0.537**: also the complete time | |
| **8 applications per launch, each on the result of the one before (`dld_iter`, §8)**: per application, complete | 1.60 + 1.60 per launch | **0.448** | the same | | |
| **16 per launch**, the SDK's 16 channels (`--batch 16`) | 1.60 + 1.60 per launch | **0.423** | the same | | |
| the same on the SDK's 16 channels (the supported compiler) | 1.60 + 1.60 | 1.048 | **1.049** | 0.546: also the complete time | |

chr1 with real weights needs more host memory on the worker than an SDK job asks for by default: 70.2 GB
against 67 GiB. It is a keyword of `SdkLauncher` (`resource_mem`; `launch_dld.py --mem-gb`), §6.

**Host array order, output homes in row order, the y read in column ranges** (§1.8, §3). The
same compiled kernels; each row is one job with COL_MAJOR arrays and one read against ROW_MAJOR arrays (and column ranges)
interleaved, so the pairs are comparable although jobs differ by 5–10 %. "Complete" = pack + I/O + unpack
into ascending row order; "pipelined" = `DevIO.solve_queued`, K right-hand sides, host work inside the window.

| one job per row (ms per solve, min) | one solve: I/O | one solve: complete | queued I/O (K) | pipelined complete, row order (K) | pipelined, device-order outputs (K) |
|---|---:|---:|---:|---:|---:|
| chr21, 48 channels, homes in row order: COL_MAJOR → ROW_MAJOR | 1.264 → **1.135** | 1.941 → **1.784** | 0.648 → 0.644 (8) | 0.862 → **0.777** (8) | 0.702 → 0.692 (8) |
| chr1, 48 channels, homes in row order: COL_MAJOR → ROW_MAJOR + 4 column ranges | 4.883 → **4.003** | 6.495 → **5.249** | 3.572 → 3.373 (4) | 4.043 → **3.768** (4, one read) | 3.793 → 3.642 (4, one read; 3.718 in 4 ranges) |
| chr21, **16 channels (supported)**, homes in row order: COL_MAJOR → ROW_MAJOR | 1.556 → **1.398** | 2.230 → **1.985** | 1.096 → 0.916 (8) | 1.165 → **1.002** (8) | 1.149 → 0.954 (8) |
| chr1, **16 channels (supported)**, homes in row order: COL_MAJOR → ROW_MAJOR | 6.664 → **5.404** | 8.907 → **6.953** | 5.692 → 4.991 (4) | 6.231 → **5.491** (4) | 5.237 (4) |
| chr1, 48 channels, two-region read, homes in row order: COL_MAJOR → ROW_MAJOR + 4 column ranges | 4.555 → **3.908** | 6.341 → **5.130** | 3.521 → 3.293 (4) | **3.702** (4, ROW_MAJOR) | 3.619 (4, ROW_MAJOR) |
| chr21 + half-precision outputs, 48 channels, homes in row order: COL_MAJOR → ROW_MAJOR | 1.004 → **0.926** | 1.601 → **1.474** | 0.475 → 0.463 (8) | **0.698** (8, ROW_MAJOR) | 0.532 (8, ROW_MAJOR) |
| chr1 + half-precision outputs + two-region read, 48 channels, homes in row order: COL_MAJOR → ROW_MAJOR + 3 column ranges | 2.714 → **2.531** | 3.907 → **3.567** | 1.955 → 1.840 (4, one read) | **2.087** (4, ROW_MAJOR) | 2.044 (4, ROW_MAJOR) |

- **The I/O pairs are the result** (same job, same homes): ROW_MAJOR arrays read faster. One solve at 16 channels:
  −10 % on chr21 (median −11 %) and −19 % on chr1 at the minimum of 6 repetitions, −11 % at the median (6.96 →
  6.19 ms). At 48 channels: −4 to −11 % on chr21 over three jobs (1.280 → 1.134 with the round-robin homes,
  1.264 → 1.135 and 1.197 → 1.151 with homes in row order), −11 % on chr1 and −18 % with the four column ranges.
  Queued: −16 % and −12 % at 16 channels, 1–6 % at 48, where the ceiling is the worker's port.
- With `--y-order natural` the unpack into row order does not give that back: 0.39 ms (chr21) and 0.97 ms (chr1)
  from a ROW_MAJOR array at 48 channels; with the round-robin homes it takes 0.51 and 4.18 ms. The kernel is the
  same program on other tables: chr21 49.38–49.47 k cycles at the median against 49.28–49.34 k (+0.2 %); chr1
  134.1–135.3 k against 131.3–135.2 k, extremes up to 2 % higher in 5 repetitions (0.003 ms at most).
  `compile_dld.py` plans these homes by default with balanced y homes (`--y-order plan` for the
  round-robin ones), and `DevIO` then defaults to ROW_MAJOR.
- **The "complete" pairs overstate the gain**, at 16 channels as at 48: their left side is COL_MAJOR on the
  homes in row order, which unpacks slower than COL_MAJOR on the round-robin homes (chr1 1.31 against 0.94 ms at 48
  channels, 2.01 at 16). Against round-robin homes with COL_MAJOR arrays in their own jobs (48 channels) the
  complete solve is 1.77–1.90 → 1.78 ms on chr21 (inside the job-to-job spread) and 5.57–5.78 (two-region read) →
  5.25 ms on chr1.

- With ROW_MAJOR arrays on homes in row order (the table above; minima: the medians are up to 15 % higher): chr21
  **1.40 ms at 16 channels** (3.9× the legacy homes) and 1.14 at 48, queued 0.92 and 0.64; chr1 **5.40 ms at 16
  channels** (2.3×; median 6.19) and 4.00 at 48 (3.1×), queued 4.99 and 3.37. With everything stacked at 48
  channels (one job each): chr1 with the two-region read 3.91 ms and 3.29 queued; with half-precision outputs
  (lossy, §2) chr21 0.93 and 0.46, chr1 **2.53 ms** (4.9×) and 1.84 queued (y 18.47 MB with the two-region read).
- The kernel is 0.058 ms (chr21, 49.3 k cycles) and 0.154 ms (chr1, 131 k cycles) inside these numbers.
- 16 channels is the SDK's limit and the supported row. 32 and 48 need the derived `cslc` front end (§1.2).
- Queued numbers hold for right-hand sides that do not depend on each other (a block method); a solve that needs
  the previous result pays the "one solve" column.
- Host pack and unpack per solve: 0.13–0.22 ms and
  0.27–0.42 ms on chr21 (0.12–0.17 ms in device order), 0.15–0.2 ms and 0.9–1.3 ms (0.5–0.8 ms) on chr1 at 48
  channels; end to end with outputs in row order, pipelined: 0.78 ms per solve (chr21) and 3.77 (chr1) at 48
  channels, 1.00 and 5.49 at 16.
- **The application `G D Gᵀ w`, complete (the host's work included), per application at 48 channels, real
  weights:** chr21 3.91 ms as two solves one at a time (1.74 pipelined) → 1.11–1.15 fused (§6) → **0.73–0.75**
  with a sample's input and output on one PE and the caller's vectors in device layout (§7; 0.37–0.40 queued,
  0.27–0.28 with batches queued). chr1 12.79 ms (8.50 pipelined) → 1.25–1.29 fused (0.61–0.63 pipelined) → **0.94** with same homes (0.54
  queued).
  On the SDK's own 16 channels (the supported compiler) the last step is 0.81 ms (chr21) and 1.05 ms (chr1) one at
  a time, 0.38 and 0.55 queued. Applications that depend on each other can also stay on the wafer (§8): with 8
  per launch chr21 costs **0.23 ms** per application, at 16 channels as at 48 (0.214 on the rung chosen for the
  pair, 0.184 with 16 per launch), and chr1 **0.45 ms**. The kernel inside: 0.14 ms (chr21, 119–124 k cycles) and 0.33 ms (chr1, 283–288 k).

## 1. What the link does (HW, `trsv/streambench`, 755 × 755 PEs)

Tests `link` and `pipe` (`run_sb.py`), one job per channel count. Every transfer is read back and compared.

**1. The rate is per memcpy channel.** A copy runs at (channel bands its region covers) × 0.45–0.59 GB/s. In the
16-channel build (bands of 48 PE rows), D2H of 32 words per PE:

| bands covered | 1 | 2 | 4 | 8 | 16 (whole grid) |
|---|---:|---:|---:|---:|---:|
| MB | 3.4 | 8.0 | 17.3 | 35.9 | 73.0 |
| ms | 5.78 | 9.57 | 9.94 | 9.95 | 10.30 |
| GB/s | 0.59 | 0.84 | 1.74 | 3.60 | 7.08 |

The time does not grow with the number of bands: each channel moves its own rows. An 8-channel build gives exactly
half (whole grid 3.74 GB/s). So a region must cover every band evenly (full PE columns), and the time of a transfer
is the bytes of its busiest band: **a padded word costs as much as a useful one.**

**2. More than 16 channels.** The WSE-3 has 62 I/O channels per edge. The SDK's `cslc` refuses more than 16 because
its Python front end hands one of 16 colors (5–20) to each channel; the library's own west/east layouts
(`csl-libs/runtime/layout_*_multi.csl`) take up to 60 demux/mux modules. `trsv/streambench/mk_cslc_x.sh` derives a
front end from the one in the SDK container that lifts the limit and reuses the colors mod 16 (neighbouring bands
differ). **This is not a supported configuration.** It passes the simulator (20 channels) and runs on the CS-3
at 32 and 48 channels, every transfer checked:

| channels | whole grid D2H, blocking (73 MB) | queued D2H (6.8 / 38.8 MB) | chr21-size solve, one / queued | chr1-size, one / queued |
|---:|---:|---:|---:|---:|
| 8 | 3.74 GB/s | 3.7 / 3.8 GB/s | 2.47 / 1.88 ms | 10.78 / 10.10 ms |
| 16 | 7.08 | 6.5 / 6.9 | 1.40 / 1.04 | 6.35 / 5.73 |
| 32 | 8.82 | 11.0 / 11.0 | 1.09 / 0.68 | 4.58 / 3.50 |
| 48 | 9.85 | 11.6 / 11.5 | 1.11 / 0.60 | 4.39 / 3.36 |

("solve" here: 2.28 MB in, empty launch, 6.84 MB out for chr21; 38.76 MB out for chr1.) Past 16 active bands the
rate bends: 24 bands 8.1, 32 bands 8.8, 48 bands 9.9 GB/s. Queued transfers reach 11.5 GB/s per direction (in and
out together: 15 GB/s). **The ceiling is most likely the worker's network port** (inferred): the runtime log shows
one RoCE flow per channel, spread evenly over three system ports with four addresses each (the CS-3 has
12 × 100 GbE), but the job on the worker node sees one 100 GbE interface (probe from inside a job: `SB_PROBE=1`).
11.6 GB/s is 93 Gb/s: if every flow ends on that
port, that is the line rate, and each direction has its own 100 Gb/s, which fits in and out together reaching
15 GB/s. More channels cannot pass it; a single transfer (9.5–10.5 GB/s) is 10–20 % under it. The direct link
(§1.7) stops lower, at 7.5–8 GB/s per direction.

**3. In and out overlap when they are independent.** K solves queued with nonblocking calls (x H2D, launch, y D2H
per solve, one wait) cost max(in, out) per solve: the y of one solve drains from the mux FIFOs while the x of the
next fills the west FIFOs and the wafer computes. `pipe` (in + out) equals `pipe_d2h` (out alone) at every channel
count (16 ch: 1.042 vs 1.058 ms). One solve alone costs in + out: its D2H cannot start before its H2D has landed.

**4. Calls.** Nonblocking calls queue for free; a blocking call adds 0.05–0.07 ms (16 ch: 1.447 blocking vs 1.396
queued, one solve). The 1-word timing barrier costs 0.5–0.7 ms and is only for timing the kernel.

**5. How a D2H copy leaves the wafer** (library source `csl-libs/memcpy/wse3/memcpyd2h.csl`, `runtime/mux.csl`; the
row rate is **HW**). The command is broadcast along every PE row. The PEs of a row then send **one word each in
turn**: a data wavelet, then a control wavelet that moves the row's switch to the next PE (two task activations
per word; the library asserts `chunk == 1`). That is the wire order (PE row fastest, then column, then word). At the
east edge one mux PE per row buffers its row (8,192 words) and the mux PEs of a channel band take turns.
- One PE row alone delivers 78–82 MB/s (48-channel build, a band of 3 rows: 0.29 MB in 1.245 ms; 1.16 MB in
  4.715 ms): one word per ~42 cycles (850 MHz). An H2D row takes at least 153 MB/s (no turns).
- A channel carries 0.45–0.59 GB/s, so 7 rows fill it; a band has 16 rows (48 channels) to 48 (16 channels). The
  row protocol is not what limits a whole-grid transfer.
- A wavelet carries 32 bits whatever the element type: more values per second on a channel means more values per
  wavelet (`--io16`).
- A row gets the next queued solve only after all its PEs have finished and been read. From the row rate, that
  read alone (755 PEs × words × 42 cycles) takes 0.11 ms for chr21's 3 words (kernel 0.058 ms) and 0.63 ms for
  chr1's 17 (kernel 0.154 ms): no row starts solve k + 1 while another row is still in solve k. With few words per
  PE and a long kernel (DOWN: 1 word, 0.04 ms, kernel 0.096 ms) rows can overlap two solves; the kernel's streams
  are consumed in order by fixed-length receives, and 160 queued DOWN solves were all correct (**HW**).

**6. One D2H has a fixed cost.** Whole-grid D2H, one blocking call (**HW**, ms):

| channels | 1 word (2.28 MB) | 3 words (6.84 MB) | 17 words (38.76 MB) | per MB (1 → 3 words) | fixed part |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.726 | 1.990 | 10.33 | 0.277 (3.6 GB/s) | 0.09 |
| 16 | 0.578 | 1.128 | 6.382 | 0.120 (8.3 GB/s) | 0.30 |
| 32 | 0.416 | 0.867 | 4.381 | 0.099 (10.1 GB/s) | 0.19 |
| 48 | 0.430 | 0.862 | 4.198 | 0.095 (10.5 GB/s) | 0.21 |

Queued (16 per wait) the 1-word and 3-word reads take 0.276 / 0.588 ms at 48 channels and 0.406 / 1.058 ms at 16:
the fixed part of one call overlaps with the data of the call before. The direct link shows the same thing (a
65 KB transfer takes 0.23 ms, about 0.12 ms of it fixed), so it belongs to the host path, not to memcpy.
An empty blocking launch takes 0.013–0.016 ms.

How the host waits does not matter (**HW**, test `waits`, 48 channels, variants interleaved, min / median ms):

| one D2H of | blocking call | nonblocking + `task_wait` | nonblocking + polling `is_task_done` |
|---|---:|---:|---:|
| 2.28 MB (1 word, whole grid) | 0.455 / 0.475 | 0.471 / 0.488 | 0.403 / 0.424 |
| 6.84 MB (3 words) | 0.927 / 0.988 | 0.892 / 1.050 | 0.864 / 0.952 |
| 38.76 MB (17 words) | 4.162 / 4.353 | 4.118 / 4.211 | 4.137 / 4.284 |

Polling takes 0.03–0.05 ms off a small read and nothing off a large one, for a core that spins: not used. Part of
the fixed cost goes with the number of PE columns: the same 2.28 MB takes 0.47 ms as 1 word from 755 columns and
0.37–0.39 ms as 2–16 words from 378–47 columns; at 6.85 MB the shape no longer shows (0.88–0.89 ms for 755 × 3,
189 × 12 and 47 × 48).

**7. The direct link is not faster** (**HW**, `trsv/streambench/dl/`: N one-PE cells, each with a host input and
a host output stream of `SdkLayout`, `SdkRuntime.send` / `receive`; the layout compiles on the worker in 7 s; every
word checked, 54 tests PASS):

| active streams | H2D GB/s | D2H GB/s | both at once, per direction |
|---:|---:|---:|---:|
| 1 | 0.62 | 0.58 | 0.58 |
| 2 | 1.22 | 1.10 | 1.13 |
| 4 | 2.35 | 2.36 | 2.18 |
| 8 | 3.74 | 3.32 | 3.61 |
| 16 | 7.29 | 7.54 | 7.17 |
| 32 | 7.51 | 7.97 | 7.33 |

One stream carries what one memcpy channel carries: the I/O channel sets the rate, not the library. 16 streams give
7.3–7.5 GB/s (memcpy's 16 channels: 6.5–8.4 GB/s over jobs), 32 give no more; memcpy with 32 / 48 channels
reaches 8.8 / 9.85 GB/s and 11–11.6 queued. A kernel on the direct link needs its own demux and mux (a stream attaches to a single-PE
port) and its tables loaded without memcpy (`SdkLayout` has none): no gain in rate.
One application at a time is bound by fixed costs, not rate, so the dependent round trip at its size was measured
too (**HW**, `echo`: each cell returns what it receives, 1.6 MB each way, every word checked, min /
median ms): 16 streams × 25,000 words 0.573 / 0.605, 32 × 12,500 0.596 / 0.610, against the copy round trip of the
same bytes over the same-homes region 0.479 / 0.516 (§7). A port would add the spreading over the wafer on top:
the direct link has no headroom for this caller either.

**8. The host array order and the number of calls matter, on the host's side of the link** (**HW**, the `_rm` modes
(ROW_MAJOR), `parts`; D2H of the whole grid, min / median ms; in `parts` the eight variants rotate from repetition to
repetition):

| read | 16 ch, COL_MAJOR | 16 ch, ROW_MAJOR | 48 ch, COL_MAJOR | 48 ch, ROW_MAJOR | 48 ch, 4 column ranges (min: COL / ROW) |
|---|---:|---:|---:|---:|---:|
| 4.56 MB (2 words) | 0.90 / 0.92 | 0.77 / 0.81 | 0.60 / 0.67 | 0.67 / 0.74 | 0.96 / 0.97 |
| 6.84 MB (3 words, chr21) | 1.16 / 1.29 | 0.99 / 1.07 | 0.88 / 1.00 | 0.95 / 1.03 | 1.11 / 1.10 |
| 11.40 MB (5 words) | 1.87 / 1.97 | 1.62 / 1.70 | 1.36 / 1.52 | 1.37 / 1.43 | 1.29 / 1.30 (two ranges: 1.17 / 1.21) |
| 38.76 MB (17 words, chr1) | 6.07 / 6.19 | 5.46 / 5.62 | 4.39 / 4.58 | 4.25 / 4.48 | 3.61 / 3.58 |

- **ROW_MAJOR host arrays** (`[PE row][PE column][word]`; the SDK's documentation recommends COL_MAJOR, the wire
  order). At 16 channels they are 5–17 % faster for every size, also with the variants rotating, and in the queued
  sequences (16 channels: 8 reads of 6.84 MB per wait 1.06 → 0.88 ms each, a solve-shaped sequence
  1.37 → 1.24 ms, four reads of 38.76 MB 5.57 → 5.30; H2D 0.195 → 0.193, no difference). At 48 channels two jobs
  that ran each mode in its own loop showed 3–13 % (38.76 MB: 4.35 → 3.79 and 4.35 → 3.86), the rotating job 3 %
  on the large read and nothing on the small ones. A channel carries a band of PE rows, so in a ROW_MAJOR array
  each channel fills one contiguous block (inferred; the runtime is closed).
- **Column ranges.** One read of 38.76 MB issued as four back-to-back nonblocking reads of column ranges (each over
  all PE rows, so all channels) takes 3.61 ms against 4.39 at 48 channels (−18 %); two ranges of 11.4 MB −12 to −14 %;
  below 7 MB the extra calls cost more than they gain, and eight ranges are no better than four. At 16 channels it
  gains nothing (6.07 → 6.00; two halves in `waits`: 6.03 → 6.31). It is the queued rate (§1.2) inside one solve:
  the next range is on the wire while the host finishes the one before, and it only shows when the channels are
  not the limit.

**9. The Cerebras documentation against these measurements** (SDK docs site, release notes, the SDK's own
`benchmarks/bandwidth-test`; searched for every knob of the host link):

| the documentation says | on this CS-3 |
|---|---|
| "Column-major delivers better bandwidth than row-major" (`tensor-streaming`, GEMV tutorial) | ROW_MAJOR reads are 9–17 % faster at 16 channels (§1.8); H2D the same |
| `--channels`: maximum 16, "improvements typically minimal past 8"; 2.10.0 known issue: "bandwidth of memory transfers saturates at around 8 IO channels" | 8 → 16 channels doubles the rate (3.7 → 7.1 GB/s); 32 and 48 (derived front end) reach 8.8 and 9.9, 11–11.6 queued |
| bandwidth-test: "each I/O channel ~7 Gbps", "TCP adds about 200 us per transaction", nonblocking calls are aggregated | 3.6–4.7 Gbps per channel at 16 channels; the fixed 0.2–0.3 ms of one D2H (§1.6); queued solves cost max(in, out) (§1.3) |
| "SDK jobs ... can only use a single worker node and CS system" (`appliance-mode`) | the worker's one 100 GbE port is the 11.6 GB/s ceiling (§1.2): no second worker to add |
| `SdkRuntime.call()`: a launch "without type checking", "to bypass the per-call type-checking overhead" | no difference from `launch()` (**HW**, `pipe_call`, min / median ms): one solve 1.04 / 1.12 against 0.98 / 1.11 at 48 channels, 1.39 / 1.43 against 1.36 / 1.42 at 16; queued 0.62 against 0.65 and 1.05 against 1.06 |
| `memcpy_h2d_colbcast` / `_rowbcast` / `_stride` | broadcasts and strided targets: b differs on every PE and its homes are contiguous columns, so there is nothing for them to do |
| buffers (`--width-west-buf`, `--width-east-buf`) "reduce the latency of the I/O" | no gain (**HW**, a 751-wide kernel with 2 + 2 buffer columns against 755 wide without, §4): 6.8 MB read 1.25 / 1.08 ms (COL / ROW) against 1.16–1.29 / 0.99–1.07 at 16 channels, 0.89 / 0.86 against 0.85–0.88 / 0.77–0.82 at 48; queued solves 0.89 against 0.92 and 0.62 against 0.62–0.65 |
| release notes 0.6.0 / 0.7.0: two nonblocking D2H in a row "can stall"; a nonblocking D2H before `stop()` could segfault (resolved 0.8.0) | several thousand queued and back-to-back nonblocking D2H on the wafer, none stalled |

**Fit** (`io_model.py`; MB = 10⁶ bytes, x = bytes in, y = bytes out). Fitted on the DLD runs of the Result table
(16 and 48 channels: five runs each, 5.4 to 91 MB per solve; they hold within 9 % for one solve and 11 % queued);
8 channels: streambench only; 32: one DLD size with streambench's slopes. A1 contains the kernel (0.06–0.15 ms),
the launch and the fixed part of the y read. The fit is for COL_MAJOR arrays and one y read: ROW_MAJOR arrays and
column ranges (§1.8) are not in it.

| channels | one solve: A1 + (x + y) / R1 | K queued: AQ + max(x, y) / RQ |
|---:|---|---|
| 8 | 0.10 ms, 3.84 GB/s | 0.11 ms, 3.88 GB/s |
| 16 | 0.59 ms, 8.21 GB/s | 0.15 ms, 7.85 GB/s |
| 32 | 0.29 ms, 9.08 GB/s | 0.07 ms, 11.0 GB/s |
| 48 | 0.33 ms, 9.54 GB/s | 0.07 ms, 11.18 GB/s |

## 2. Bytes (host; chr21 fill 32 collapsed)

| layout | x MB | y MB | × useful | what it is |
|---|---:|---:|---:|---|
| legacy homes | 4.56 | 34.20 | 4.72 | r3 homes: 2 + 15 words on every PE |
| balanced homes | 2.28 | 9.12 | 1.39 | round-robin homes: ceil(busiest class / S) = 1 + 4 words |
| + `--x-cols 16` | 1.64 | 9.12 | 1.31 | b~ in 16 full PE columns, 34 words each |
| + `--balance-io` | 1.64 | 6.84 | 1.03 | 2,624 class swaps bring the busiest class to 3 × 755 outputs |
| + `--io16 y` | 1.64 | 4.56 | 0.75 | outputs as f16, two per word |
| + `--io16 xy` | 0.82 | 4.56 | 0.65 | b~ as f16 too |

Useful = 1.60 MB of b (400,000 samples) + 6.62 MB of outputs (1,654,833 mutation nodes).

- **`balance_sched` (`--balance-io`).** One class a few rows over a multiple of S costs a whole word on every PE: chr21 has 2,192
  outputs per class on average and 2,385 in the busiest, so 4 words where 3 hold all of them. It swaps the classes of
  two rows of the same round that have no neighbour in that round: the schedule stays valid edge by edge
  (r(i) ≥ r(j) + [π(j) ≠ π(i)]), the rows per (class, round) and so the pieces stay, and plan_dld checks every edge
  again.
- **chr1** (fill 64 collapsed): 9,208,156 outputs, 12,612 in the busiest class, 17 words per PE: 38.76 MB of y
  against 36.83 MB useful. An even split gains nothing (16.7 → 17 words); the two-region read below takes the 5 %.
- **Two-region read (`--y-tail`), for chr1.** Every PE sends 17 words, but only 481 of the 755 classes hold more
  than 16 × 755 outputs. `dld_plan.tail_range` moves 132,323 outputs (1.4 %) by the same class swaps until only 137
  contiguous PE columns need word 17; the host then reads 16 words from every PE and one word from those columns:
  38.76 → 36.90 MB (useful: 36.83). On the wafer (streambench `split`, 48 channels, both variants in one job, the
  order alternating from repetition to repetition, min / median of 8): one read 4.14 / 4.36 ms, two reads
  4.01 / 4.28 ms (repeat: 4.28 / 4.54 against 4.13 / 4.32); four queued per wait 3.50 / 3.61 → 3.43 / 3.53. So
  2–5 % for 4.8 % fewer bytes. chr21 has nothing to gain in f32 (6.84 MB against 6.62 useful: 0.81 against
  0.83 ms), and with f16 outputs the second call costs more than the 1.25 MB it saves once solves are queued
  (0.43 → 0.51 ms). chr1 with f16 outputs gains more from it: 9 words per PE where 8 hold all but 88 k outputs,
  so y 20.52 → 18.47 MB with the last word from 77 PE columns (**HW**: 2.53 ms one solve, 1.84 queued; every
  output the exact f16 rounding). So it is an option for a chr1-like system solved one right-hand
  side at a time, not a default. A chr1 build with it ran on the wafer (**HW**, 132 solves correct): y 36.90 MB,
  one solve 4.39 ms and queued 3.44 (the build without it, in another job: 4.57 and 3.54), kernel 134.6 k cycles
  (131.3–135.2 k in the other chr1 jobs: the 264,646 rows that changed class did not slow it).
- **Tables, once per matrix** (not per solve): chr21 loads 2,244 MB (nz_slot 1,060 MB and red_pos 780 MB are padded
  to the busiest PE, 2.3× and 2.4× the mean) in 0.15 s + 0.07 s until landed. Trimmed uploads (the direct SpMV's
  finding) would save about 0.12 s once, next to 65 s of host planning.
- **Auxiliary rows cost I/O (model).** The turned layout reads its
  28 auxiliary PE rows too: +3.7 % of the bytes, 0.24 ms on chr1 at 6.4 GB/s, for a kernel that is 0.013 ms faster.
  By that count the square kernel wins end to end at 16 channels; all runs below use it.
- **Half precision (`--io16`)** is the only lever left on bytes: the PE converts its outputs with one `@fs2h` when
  it finishes (and expands b~ with `@fh2s` at the start); the solve stays f32. It is lossy: 11 significant bits
  (rounding up to 4.9·10⁻⁴ relative per value), |value| < 65,504. The driver scales a GRG right-hand side by a power of two so the outputs
  fit (exact in f32) and divides on the host. Whether the application can take it depends on the application.
  - **Outputs as f16 (`--io16 y`), HW:** every output equals the f16 rounding of the PE's f32 value (read back,
    20 of 20 solves); against pygrgl 4.88·10⁻⁴ on both right-hand sides (the f32 solve itself: 1.6·10⁻⁴ on the
    random one). One solve 0.97 ms against 1.20; queued 0.47 against 0.64.
  - **b as f16 too (`--io16 xy`), HW: not worth it.** It saves 0.82 MB: 0.91 ms against 0.97 for one solve,
    nothing queued (the outputs set the time). And the rounding of b is amplified where outputs cancel: against
    pygrgl 0.19 relative on the random right-hand side (102,822 outputs over 10⁻³), 4.9·10⁻⁴ on the all-ones one.
    The device is right about the rounded b (5.1·10⁻⁴ against a float64 solve of it); the rounded b is the problem.
- **Packed outputs (`--io16 y24`, `--io16 y21`): between f32 and f16.** The PE keeps the top 24 bits of each f32
  (pairs in 3 half-words: 3 words per 4 values, relative error 2⁻¹⁶ = 1.5·10⁻⁵) or the top 21 (triples in 4
  half-words: 2 words per 3 values, 2⁻¹³ = 1.2·10⁻⁴); the host puts the dropped bits at their midpoint. No range
  limit and no scaling of b (f16 needs |value| < 65,504). The values straddle words, so the PE packs with a scalar
  loop when it finishes; the kernel's cycles did not change (chr21 49.35–49.68 k). Every packed word was the exact
  truncation of the PE's f32 value on the wafer.
  - **HW, against f32 jobs of the same builds' layout (other jobs, so within the 5–10 % spread between jobs; the chr1
    48-channel f32 row is a control run for the y21 row; min ms):**

    | | y MB | I/O, one solve | complete | queued I/O | pipelined, row order | pipelined, device order | vs pygrgl |
    |---|---:|---:|---:|---:|---:|---:|---:|
    | chr21, 48 ch: f32 | 6.84 | 1.135 | 1.784 | 0.644 | 0.777 | 0.692 | 1.6·10⁻⁴ |
    | chr21, 48 ch: y21 | 4.56 | 0.934 | 1.622 | 0.468 | 0.786 | 0.602 | 2.3·10⁻⁴ |
    | chr21, 16 ch: f32 | 6.84 | 1.398 | 1.985 | 0.916 | 1.002 | 0.954 | |
    | chr21, 16 ch: y21 | 4.56 | 1.051 | 1.560 | 0.675 | 0.749 | 0.731 | 2.3·10⁻⁴ |
    | chr1, 16 ch: f32 | 38.76 | 5.404 | 6.953 | 4.991 | 5.491 | 5.237 | |
    | chr1, 16 ch: y21 | 27.36 | 3.748 | 5.614 | 3.295 | 3.729 | 3.541 | 3.8·10⁻⁴ |
    | chr1, 48 ch: f32 (4 column ranges; control job for the y21 row) | 38.76 | 4.031 | 5.257 | 3.407 | 3.740 | 3.648 | 3.5·10⁻⁴ |
    | chr1, 48 ch: y24 (4 ranges; decode without the prefetch) | 31.92 | 3.459 | 5.542 | 2.810 | 3.572 | 3.073 | 3.5·10⁻⁴ |
    | chr1, 48 ch: y21 (prefetching decode) | 27.36 | 3.080 | 4.216 | 2.443 | 2.737 | 2.670 | 3.8·10⁻⁴ |
  - The host decode decides whether one solve at a time gains. With AVX2 (4 values per step) the decode is 0.95
    ns per value for y24 and 0.83 for y21 against 0.55 for the plain f32 gather (one thread, device order), but
    an unpack into row order reads the array out of order, and there the AVX2 gather ran at its random-access
    rate (chr1 y24: 2.59 ms). With a software prefetch 32 values ahead a random-order decode of 9.2 M values takes
    1.35 ms (y24) and 1.00 ms (y21) on 32 threads, against 1.54 for the plain f32 gather (which does not gain from
    a prefetch: its independent loads already overlap). On the worker, chr1 y21: the unpack into row order takes
    0.88 ms (f32: 0.97), and the complete solve 4.22 ms.
  - Where it pays: chr1 at either channel count (48 channels, y21: I/O −23 %, complete −20 %, queued −28 %,
    pipelined −27 %; 16 channels: −31, −19, −34, −32 %), and chr21 where the link is the limit (16 channels and
    queued: −25 to −27 %). chr21 at 48 channels with the unpack into row order inside the window is host-bound and
    gains nothing (0.786 against 0.777). Half precision is still smaller (chr21: the same 4.56 MB by coincidence of 3 values per PE; chr1
    f16 + two-region 18.5 MB against 27.4), at 4 times the error of y21 and 32 times that of y24.

## 3. Host side

The complete-query boundary (a DOWN run: host scatter 11.5 ms + gather 1.6 ms around 1.9 ms of device I/O)
applies here too. The driver times, per solve: **pack** (b~ on the b rows → the x array), **I/O**, **unpack**
(the y array → outputs in ascending row order, and in device order).

- numpy on the worker (64 CPUs), 1.65 M outputs: gather 2.2 ms on one thread, 0.65 ms on 8 (it stops scaling there);
  `np.take(..., out=)` is 3× slower than `a[idx]`.
- `io_native.so` (`io_native.c`: pthread pool, called through ctypes): gather of 1.65 M values 0.22 ms on 16
  threads; scatter of 1.65 M values 1.1 ms from 16 threads (they write interleaved addresses) and 0.22 ms when the
  same permutation is ordered by destination, which is how `DevIO.pack_x` runs it; 400 k values 0.09 ms.
- Half → float: a 65,536-entry table 0.45 ms (0.18 in device order); F16C (`VCVTPH2PS`, eight halves per step, picked
  by CPUID) **0.38 ms and 0.14** (HW jobs; f32: 0.31–0.37 and 0.15). The halves must be assembled in integer
  registers: through a small array (also what gcc 8 makes of `_mm_set_epi16`) eight narrow stores are followed by
  one wide load that cannot be forwarded, and the loop is slower than the table.
- Fewer threads do not help the pipelined sequence (the runtime's channel threads and the gather share 64 CPUs):
  8 threads instead of the calibrated count made it slower (chr21, 48 channels: 0.91 → 1.07 ms per solve).
- Measured in the hardware jobs (worker, 16 or 32 threads, as the driver's calibration chose): chr21 pack 0.13–0.22 ms,
  unpack 0.27–0.36 ms in row order and 0.12–0.15 ms in device order; chr1 (9.2 M outputs) pack 0.15–0.17 ms,
  unpack 1.0–1.2 ms and 0.6–0.7 ms. That is memory bandwidth (74 MB moved per millisecond).
- **`DevIO.solve_queued` keeps the host work inside the transfer window** (driver sequence `pl:K`): solve k + 1 is
  packed while the link carries solve k, and solve k is unpacked as soon as its read is done, while the later ones
  are on the link. chr1, 4 right-hand sides per call, complete per solve = pack + I/O + unpack in row order
  (**HW**, both variants in one job): 16 channels 5.85 ms against 6.88 with the host work outside; 48 channels
  with `--y-tail` 3.80 ms against 4.80.
- **The array order and the output homes decide what the row-order unpack costs.** With the round-robin homes
  (rank in the class by chunk and position, PE row = rank mod S) consecutive outputs of a class are neighbours in a
  COL_MAJOR array and a whole PE row apart in a ROW_MAJOR one: the unpack into row order takes 0.37 ms from
  COL_MAJOR and 0.51 ms from ROW_MAJOR on chr21, and 0.94 against **4.18 ms** on chr1 (**HW**, same job each), which
  gives back more than the faster ROW_MAJOR read gains (§1.8). `--y-order natural` (planner, tables only: the same
  compiled kernel and the same words per PE) lets the PE row rise with the row number inside every class; a
  ROW_MAJOR array is then read nearly front to back: chr21 0.39 ms, chr1 0.97 ms (**HW**; the host test with the
  real plans had predicted 0.37 and 0.99). COL_MAJOR arrays unpack slower with these homes on chr1 (1.31 ms against
  0.94 with the round-robin ones), so homes in row order go with ROW_MAJOR arrays. Outputs in
  device order cost 0.13–0.17 ms (chr21) and 0.54–0.77 ms (chr1) whatever the array order.
- A caller that keeps its own vectors in device order (`DevIO.y_rows_dev`, `x_dst_sorted`) pays no permutation.
  An application that maps node values to mutations anyway can compose its own index with `y_src_nat` and gather
  once, straight from the y array.

## 4. Not faster, or opt-in

| item | status | evidence |
|---|---|---|
| streaming instead of copy | same rate | **HW**, 65 cases at 16 channels, one transfer at a time. **HW** at 48 channels: 8 D2H queued per wait (`stream_pushq8` against `pipe_d2h`) 6.84 MB 0.614 against 0.618 ms, 38.76 MB 3.326 against 3.316 ms; one round trip (`stream_echo` against `copy_rt`) 6.84 MB each way 1.256 against 1.255 ms, 38.76 MB 6.59 against 6.53 ms. By the library source streaming takes the same turns in a PE row (one word per PE per turn) and the same channels. The DLD kernels have no streaming mode. |
| fewer channels, or several band calls | slower | **HW**: 8 channels give half of 16. A sweep of the x entry bands of `spmv_stream2` at 16 channels: 8 best for Gv, 1 for Gᵀw; for memcpy copies one call over full columns with every channel is fastest. 16 separate band calls serialize (**HW**: 2.5× slower than one call). |
| west / east buffer columns | no gain | From the library source: FIFO columns between demux and kernel / kernel and mux; they hold data while the kernel is busy, they are not a faster path, and demux and mux already hold 7,168 / 8,192 words per PE row (a solve moves 34 / 2,265). **HW** (streambench, a 751-wide kernel with 2 west + 2 east buffer columns, which reaches the wafer's edge again; all data checked; min ms, other jobs' 755-wide numbers in brackets): 16 channels: 6.8 MB read 1.25 COL / 1.08 ROW (1.16–1.29 / 0.99–1.07), 38.6 MB 6.57 / 5.50 (5.86–6.07 / 5.46–5.49), one solve 1.33 / 1.21 (1.36 / 1.24), queued 1.07 / 0.89 (1.06 / 0.92); 48 channels: 0.89 / 0.86 (0.85–0.88 / 0.77–0.82), 4.38 / 3.81 (4.35–4.39 / 3.79–4.25), one solve 1.04 / 0.95 (0.96–1.08), queued 0.63 / 0.62 (0.62–0.65). Every difference is inside the job-to-job spread, and the kernel would lose 4 PE columns. (A 753-wide build without buffers does not finish: its mux is not at the wafer's edge.) |
| 16-bit copies (`MEMCPY_16BIT`) | slower | **HW** 48 channels, same bits both ways: 6 16-bit elements per PE 1.50 ms against 3 32-bit words 0.87 ms; 34 against 17: 7.81 against 4.26 ms. One wavelet per element either way, so a 16-bit copy moves half the bits per wavelet. Two values per word (`--io16`) is the way. |
| polling `is_task_done` instead of `task_wait` | not used | **HW** §1.6 and the DLD sequence `nbrs:1` against `nbr:1` in one job: 1.118 against 1.134 ms (chr21), 0.950 against 0.915 (f16 outputs), 4.159 against 4.093 (chr1): nothing, for a core that spins. |
| fewer host threads while the link is busy | slower | **HW** pipelined sequence on 8 threads instead of the calibrated count: chr21 0.911 → 1.074 ms per solve, chr1 4.97 → 7.94. |
| 59 and 60 channels | do not finish, with any band split | **HW** (every transfer checked; a hang = stopped by the watchdog 7 min after the job started): 49, 52, 56 and 58 channels run; 59 (the even split: 47 bands of 13 rows, 12 of 12) and 60 (35 of 13, 25 of 12, or the SDK's band split) hang; and 58 with seventeen bands of 12 rows runs, so it is the number of channels, not the height of a band: **58 is the most the runtime takes**, most likely 20 ingress flows per port (**inferred**: the runtime opens two ingress flows more than there are channels over the worker's three ports, 60 = 3 × 20). Cerebras documents at most 16: 17–58 is an unsupported configuration (the derived front end), and past 48 it gains nothing because of the worker's port (38.8 MB read: 4.20, 3.95, 3.76, 4.31 / 4.34 ms at 48 / 52 / 56 / 58; the fused operator built for 52 channels: 0.686 against 0.710 ms one at a time, 0.218 against 0.214 at m = 8). |
| `SdkRuntime(msg_level=...)` and the runtime's other options | nothing to gain | The constructor takes `cmaddr`, two simulator options, `msg_level` and `memcpy_required` (documentation, SdkRuntime API). The runtime logs 96 lines at set-up (one stream flow per channel and direction, within four seconds) and nothing per call (**HW** log of a fused run: 419 lines for 140 solves), so the log level cannot change a call's cost. |
| the launch call | costs 0.07 ms of one solve, 0.02 ms queued | **HW** `pipe` against `pipe_nl` (H2D + D2H without a launch), same job, 48 channels: 1.083 → 1.015 and 1.030 → 0.959 ms; queued 0.638 → 0.620. It stays: every PE has to start its solve, and memcpy offers no other start than a launch. |
| two-region y read (`--y-tail`) | built, opt-in | **HW** `split`, §2, order alternating: −0.12 to −0.14 ms (3 %) for one chr1-size read, −0.07 ms (2 %) queued, nothing for chr21 (0.81 against 0.83 ms). |
| `SdkRuntime.call` instead of `launch` ("without type checking") | no difference | **HW** `pipe_call` against `pipe` and `pipe_nl`, interleaved: one solve 1.04 / 0.98 / 1.02 ms at 48 channels, 1.39 / 1.36 / 1.40 at 16; queued 0.62 / 0.65 / 0.63 and 1.05 / 1.06 / 1.05. |
| several right-hand sides per call (`--batch NB`) | built; pays for small transfers only | **HW** link pattern of the fused application, per application: 0.550 → 0.332 ms (NB = 4) one call pair at a time, 0.360 → 0.229 queued (§6). For a solve with a 6.8 MB or 38 MB read the bytes set the time either way (queued singles already run at the link's rate). |
| every other host transfer function the SDK documents | none left untested | All 40 pages of the SDK docs (docs filesystem; 14 mention host transfers) and the three API pages' full function lists. `SdkRuntime`: `memcpy_h2d` / `memcpy_d2h` (copy and streaming, 32 / 16 bit, row / column major, blocking / not: all measured, §1, rows above), `memcpy_h2d_colbcast` / `_rowbcast` / `_stride` (H2D only: one value to a whole column or row, or every n-th word; no fused input is the same on several PEs, §7), `send` / `receive` / `receive_tofile` / `get_port_id` / `report_port_infos` (the direct link, row below), `launch` / `call` (rows above), `is_task_done` / `task_wait` (row above); `read_symbol`, `dump_core`, `dump_elf_core`, `read_trace` and `debug_util.get_symbol(_rect)` are simulator-only (core files); `load`, `run`, `stop`, `get_id`, `coord_logical_to_physical` are set-up. `SdkLayout`: `create_input_stream(_from_loc)` / `create_output_stream(_from_loc)` and ports (the direct link). `sdk_utils.memcpy_view` and `input_array_to_u32` are host-side views and conversions. The appliance API (`SdkLauncher`, appliance `SdkRuntime`) wraps the same calls. |
| transfers overlapped with the kernel across queued launches (the launch returns at once, two x and two y slots, a launch that arrives during a cycle is held to its end) | they already overlap; no gain | **HW** streambench `--tests ov` (48 channels, region 530 × 755 = the fused operator, every PE works T µs by its TSC, every output checked, ms per cycle, minimum): 1 word per PE and 130 µs of work: work alone 0.154–0.175, transfers alone 0.412–0.431, **the plain protocol (the launch returns when the work ends) 0.451–0.453**, the pipelined protocol 0.431–0.454; 8 words and 1,040 µs: 1.203 / 1.723–1.868 / **2.011–2.021** / 1.997–2.020; 8 words and 300 µs: 0.357 / 1.759 / 1.835 / 1.878; 1 word and 400 µs: 0.490 / 0.450 / 0.688 / 0.679. The plain protocol already costs 0.66–0.87 of work + transfers: a PE row gets its next command when its own PEs are done, so the rows' transfers run while other rows compute. The explicit pipeline gains 0–4 % (and the work slows by 0.2–1.2 %); with one long task no launch is ever held (the PE cannot serve the copy while it works), with a chain of short tasks nearly all are. Not built into DLD. |
| one at a time: a streaming read posted right after the launch, fed by the PEs when the work ends | no gain | **HW** the same test: 0.977–1.011 of the copy read after the work (130–1,040 µs of work, 1 and 8 words): the read's fixed cost is not hidden under the kernel. |
| direct-link API (`SdkLayout` ports, `SdkRuntime.send` / `receive`) | measured, not faster; kernel not ported | **HW** §1.7: 0.58–0.62 GB/s per stream (= one memcpy channel), 7.3–7.5 GB/s with 16 streams, no more with 32. A port needs the layout in the Python layout API, a demux / mux of our own and every table load without memcpy. |

## 5. Where one solve's time goes, and what is left

chr21, one solve at a time, 48 channels (1.20 ms measured; each part measured on its own, **HW**):

| part | ms | how we know | can it go lower? |
|---|---:|---|---|
| b on the wire (1.64 MB) | 0.17 | the same region queued: 0.172 ms per transfer | 1.03× the useful bytes. f16 for b is rejected (§2) |
| the launch | 0.07 | `pipe` against `pipe_nl` in one job: 1.083 → 1.015 ms, 1.030 → 0.959 | no: every PE needs it, and only the b homes get an H2D that could start them |
| kernel | 0.058 | TSC, max over PEs | kernel work |
| fixed part of the y read | 0.2 | 1-word and 3-word reads: 0.43 and 0.86 ms; the direct link shows 0.12 ms | host path (§1.6); it overlaps with other transfers only when solves are queued |
| outputs on the wire (6.84 MB) | 0.65 | 0.095 ms per MB at 48 channels | 1.03× the useful bytes; f16 outputs: 0.43 |
| sum | 1.15 | measured 1.20 (1.20–1.28 over the repetitions) | |

At 16 channels the same parts are 0.18 + 0.07 + 0.058 + 0.30 + 0.83 ms = 1.44 (measured 1.52).

With ROW_MAJOR arrays the y read (fixed part + wire) is 0.77–0.82 ms at 48 channels and 1.05 ms at 16 (§1.8) instead
of 0.85–0.87 and 1.13 (the parts above; 1.20 measured alone at 16): the sums become 1.07–1.12 and 1.36 ms, measured 1.135 and 1.398 (**HW**, same jobs as their
COL_MAJOR pairs 1.264 and 1.556).

- **One solve at a time:** the bytes are within 3 % of the useful ones, the rate is the link's at the channel count
  in use, and the fixed parts (launch, kernel, y read) are 0.3 ms. The host side of the read is used up too: the
  array order that reads fastest, and for a large read the column ranges that bring one call to the queued rate.
  What remains is outside the solve's I/O layer: channels beyond 16 (unsupported), f16 outputs (lossy: needs the
  application's word), and the worker's one 100 GbE port, which is the ceiling past 32 channels (§1.2).
- **Queued independent solves:** max(in, out) at 10.7–11.2 GB/s, within 7 % of the ceiling of the host path.
  `DevIO.solve_queued` also hides the host pack / unpack in that window. Caveat: every queued solve on the CS-3
  was checked and correct (more than 4,500), but two small simulator cases end in a simulator fault when solves follow
  each other without a gap (the SDK 2.10.1 simulator, not the kernel; reproducer `trsv/dld/sim_queue_repro.sh`).
  Half-precision outputs with the two-region read also run on the wafer with queued
  solves: chr1, 96 queued solves, all correct and every f16 output the exact rounding of the PE's f32 value.
- **Past the bytes:** do not ship the mutation vector. UP → scale → DOWN as one launch moves 1.6 MB each way
  instead of 8.2 MB (chr21) or 38 MB (chr1), with no new kernel (§6).
  And for one application at a time, the host's pack and unpack go too when a sample's input and output share a
  PE: §7.

## 6. The whole application in one launch: fused UP → scale → DOWN

The application behind these solves is `z = G D Gᵀ w`: an UP solve from the samples (b = w on 400,000 sample
rows, outputs = the mutation nodes), a scaling by D on the host, and a DOWN solve back to the samples. The
mutation vector is the largest transfer of both solves (6.6 MB of 8.2 on chr21, 36.8 MB on chr1) and it crosses the
link twice. Everything in §1–§5 makes that transfer cheaper; this section removes it.

**It is one triangular system.** With N the UP matrix (x = b + N x), N_dn the DOWN matrix (Aᵀ with the row order
reversed, so again strictly lower triangular) and C the matrix with one entry per mutation node, `C[K−1−i, i]` =
the weight of node i:

```
[ y ]   [ b ]   [ N     0   ] [ y ]        y = (I − N)⁻¹ b
[ z ] = [ 0 ] + [ C    N_dn ] [ z ]        z = (I − N_dn)⁻¹ C y        (2K rows, strictly lower triangular)
```

The solver is general (any lower-triangular matrix, values, class map, rounds), so the planner, the kernel, `DevIO`
and the driver take this matrix as any other: `--fused` (`dld_matrix.fused_system`) and nothing else. b lives on
UP's sample rows, the outputs are the sample rows of the second half.

**The weights.** C has one entry per mutation NODE, and a node carries one or more mutations (chr21: 2,502,535
mutations on 1,654,833 nodes, at most 410 on one, 1,283,591 nodes with exactly one; chr1: 17,083,133 on 9,208,156,
at most 483). So the entry of node i is the number of mutations on it for `G Gᵀ w`, and the sum of D_m over them
for `G D Gᵀ w` (`--fused-scale <npy>`, one weight per row). Weight 1 everywhere keeps the binary tables but is the
sum over nodes, not the operator; real weights need values. The kernel's valued tables put 4 B on every nonzero
(chr21: 23.3 → 27.1 KB per PE, fits; chr1: 2,901 nonzeros on the busiest PE, + 11.6 KB, does not fit). Only the
entries of C carry a weight, though, so `--valp 1` (kernel `VALUED = 2`) keeps values for the non-unit nonzeros
alone: each column-chunk segment of a PE has its unit nonzeros first and the others last, and `nz_val` holds
those tails (chr1: at most 483 per PE, 2 KB). Both forms ran on the wafer with the mutation counts of chr21 as
weights and pass the same check with identical error figures: 26,572 B per PE with the valued tables, 23,896
with `--valp 1` (binary: 23,024).

The class map is the UP schedule's and a DOWN map one after the other, the rounds are those of the 2K system
(`fused_gate.py` writes that schedule and checks the fit before any build).

| gate (`fused_gate.py`, chr21, S = 755) | result |
|---|---|
| fabric: the layout's routes depend on S and G only | both halves use G = 27: the same routes, colors and queues |
| the plan of the 2K system (7,120,310 rows, 232.6 M nonzeros) | 22 rounds, CHUNK 1024, **22,784 B per PE of 36,000**; 876 nonzeros and 671 slots on the busiest PE; b 34 words in 16 PE columns, outputs 1 word per PE (0.70 used) |
| where the mutation values sit | each is one nonzero on the PE (row class of its DOWN row, column class of its UP row): 99 % of the PEs hold at most 8, the busiest 283 |
| host (`test_dld_host.py`) | the 2K solve equals UP, scale, DOWN to 1e-16; tables rebuild the matrix; emulator = float64 reference (D = 1 and random D) |
| simulator (`sim_io.sh sq_fused*`, S = 16) | D = 1, random D, with class swaps + f16 outputs, with the output range, with the batched launch: every solve bit for bit the host emulator's |

**HW, chr21, 48 channels, ROW_MAJOR** (one job per fused row; b random on the sample rows; every solve checked:
the first against the float64 solve of the 2K system, max error 3.4e-7 on all 400,000 outputs, the others bit for
bit against the first times its scale factor). The first three fused rows ran with unit weights, the rows after
them with the mutation count of each node. For a valued system the driver gives b random signs, so outputs
cancel and the check is the scaled error |x − ref| / max(1, Σ|terms|): at most 1.7·10⁻¹⁰, none of the 400,000
outputs over the tolerance (the plain relative error of an output that cancels reaches 2.5·10⁻³):

| ms per application (min) | I/O, one at a time | complete, one at a time | I/O, queued (8) | pipelined complete (8) | kernel cycles |
|---|---:|---:|---:|---:|---:|
| UP and DOWN as two solves (UP, a control job: 1.158, 1.785, 0.658, 0.758; DOWN: 1.274, 2.124, 0.849, 0.983) | 2.43 | 3.91 | 1.51 | 1.74 | 49 k + 81 k |
| **fused** (x 1.64 MB in 16 columns, y 2.28 MB) | **0.927** | **1.302** | **0.433** | **0.527** | 153,919 |
| **fused, outputs in 541 PE columns** (`--y-range`: y 1.63 MB; its own job) | **0.828** | **1.277** | **0.392** | 0.555 | 151,631 |
| **the same, 4 right-hand sides per launch** (`--batch 4`; its own job, with singles interleaved: 0.827 one at a time, 0.394 queued) | 0.604 (one batch at a time) | 0.873 | **0.337** (4 batches queued) | 0.580 (pack + link + unpack) | 151,633 |
| **weights = mutations per node (`G Gᵀ w`), valued tables, range, `--batch 4`** (26.6 KB per PE; singles: 0.836 one at a time, 0.408 queued) | 0.836 | 1.112 | **0.322** (4 batches queued) | 0.544 (batches; singles 0.472) | 153,620 |
| **the same with values on the non-unit nonzeros only** (`--valp 1`: 23.9 KB per PE; singles: 0.812 one at a time, 0.385 queued) | 0.812 | 1.154 | **0.329** (4 batches queued) | 0.627 (batches; singles 0.531) | 153,146 |

With the real weights and the output range: 2.9 times less link time for one application at a time (0.836 ms
against 2.43), 3.7 times less queued (0.408 against 1.51) and 4.7 times with batches queued (0.322); the complete
application (pack, link, unpack) 3.5 times less (1.11 against 3.91), because the host does not unpack and pack
1.65 M values in between (the DOWN solve alone packs for 0.6 ms). The weights cost nothing measurable on the link
or in the kernel (153.1–153.6 k cycles against 151.6 k).

**The link pattern by itself** (streambench, do-nothing kernel, the same regions; min ms):

| | 48 channels: one at a time | queued (8) | 16 channels: one at a time | queued (8) |
|---|---:|---:|---:|---:|
| UP pattern (1.64 MB in, 6.84 MB out), same job | 0.964 | 0.618 | 1.223 | 0.896 |
| fused pattern (1.64 MB in, 2.28 MB out) | 0.524 | 0.365 | 0.690 | 0.438 |

With transfers this small the fixed cost of a call counts (one 2.28 MB read alone: 0.35 ms, of which 0.23 are its
bytes at the link's rate). Two more steps follow from that:

- **Read only the PE columns that hold outputs** (`--y-range`, `dld_plan.output_range`). 400,000 outputs on
  570,025 PEs leave 30 % of the 1-word read empty; a region of fewer PE rows would lose channels with its bytes, so
  the output rows move into a contiguous range of classes instead (113,420 rows moved on chr21, the rounds stay
  at 22) and the read covers 541 full PE columns: 2.28 → 1.63 MB. **HW** (table above; two jobs, so within the
  spread of jobs): 0.927 → 0.828 ms one at a time, 0.433 → 0.392 queued.
- **Several right-hand sides per call** (`--batch NB`, kernel `dld_batch`, `DevIO.solve_batched`): one H2D, one
  launch and one D2H for NB applications; every PE starts the next right-hand side by itself when it has finished
  the one before (its streams are consumed in order, as with queued launches). The link pattern per application
  (48 channels, ROW_MAJOR, min ms): one call pair at a time 0.550 (NB = 1), 0.376 (2), 0.332 (4), 0.308 (8), 0.315
  (16); queued 0.360 (singles, 8 deep), 0.254 (2 × 4 deep), 0.229 (4 × 4 deep), 0.239 (8 × 4 deep). **HW**, the real
  kernel, NB = 4, one job with singles interleaved (360 solves, all bit for bit): singles one at a time 0.827 ms,
  one batch at a time 0.604 per application, singles queued 0.394, batches queued four deep **0.337**. Less than
  the link pattern promises because the kernel is the largest part: 151.6 k cycles = 0.18 ms per application,
  and inside one batch the transfer in, the four solves and the transfer out do not overlap. So: batches when
  several of them can be queued (a block method with 8 or more vectors per iteration); queued singles otherwise;
  a Lanczos iteration with one vector is the "one at a time" column.

**The kernel's share: the rounds matter, not the placement.** With earliest rounds the fused system runs 151.6–153.9 k
cycles on chr21 (0.18 ms per application), against 49 k (UP, placed) + 81 k (DOWN, tail classes) as two solves.
The lane model (`lane_fit.py`) reproduces that (154.8 k), and its per-round table shows where it goes: UP alone
spends 1.3–3 k cycles in each of its thin rounds, the fused system 5–7 k in every one of them.
With the EARLIEST round of every row of the 2K system, a DOWN row whose node has a low UP level gets an early
round and shares its piece (one per class and round) with UP rows; the piece waits for the DOWN row's weight,
which comes from the node's UP row in an unrelated class, up to 754 classes away, and the UP chain waits with it.

The fix is in the schedule alone: the UP plan's rounds, then the DOWN plan's (`fused_gate.py --fused-rounds seq`,
the default; the same number of rounds). Every weight then goes from a finished UP half to the DOWN half.
A placement for the DOWN half is the second step (`down_place.py`: the DOWN system's rows sorted by height are a
level-ordered adjacency, so `dld_place.py` runs on it unchanged; `fused_gate.py --down-schedule`). The mirror of
the UP map would keep every edge's distance but put all weights of a class on its diagonal PE (2,192 on chr21,
12,196 on chr1); with an independent map they spread (chr21: 2.9 per PE on average, 14 at most; chr1: 16, 43 at
most). **HW**, chr21, the same build flags in all four (real weights, `--valp 1 --y-range --batch 4`, 48
channels), kernel cycles (max over PEs):

| DOWN half | rounds | lane model | CS-3 | per application, batches queued |
|---|---|---:|---:|---:|
| tail classes | earliest round of every row | 154,822 | 153,146 | 0.329 ms |
| placed | earliest round of every row | 149,151 | 153,695 | 0.346 |
| tail classes | UP's, then DOWN's | 129,256 | 128,980 (−15.8 %) | 0.295 |
| **placed** | **UP's, then DOWN's** | 119,087 | **123,930 (−19.1 %)** | **0.292** |

The placement alone gains nothing (the rounds hide it); the rounds alone give 16 %, the two together 19 %. With
one round of slack for the 111,375 output rows that `--y-range` moves to another class (`--y-slack 1`; their new
class is unrelated to their inputs'): 121,453 cycles, another 2 %. The
model is within 0.2–4 % of the wafer on the two schedules with rounds UP then DOWN. Starting the DOWN half before the UP half ends
(m rounds earlier, weight edges with slack; `trsv/dld/studies/fused_overlap.py`) is slower in the model for
every m (123.8–146.7 k against 119.1 k):
a lane is serial, and a mixed piece waits for its slowest input.

**The reduction rung, chosen for the pair.** The matrix the solver runs is a reduced GRG (`grg_reduce.py --fill F`,
then the top levels collapsed at a cut, `dld_collapse.py`): more fill means fewer rows and levels but more
nonzeros. The runs above use fill 32, cut 9, the UP solve's own rung. For the fused system both halves
run on the same matrix, and the DOWN half is the slower one, so the rung is chosen for the pair
(`dld_place.py` on the UP matrix, `down_place.py` on its DOWN system, the lane
model of both). Lane model, chr21, cycles, UP + DOWN:

| fill | no collapse | cut 9 | cut 8 | cut 7 |
|---|---:|---:|---:|---:|
| 16 | 131,458 | | | |
| 32 | 120,371 | 111,441 (the rung of all runs above) | | |
| 64 | 116,704 | 107,806 | | |
| 128 | | 107,821 | **104,346** | **102,415** |
| 256 | 114,155 | 108,371 | 105,859 | 105,090 |

The minimum is bracketed: fill 128 with cut 7 or 8; less fill and more fill are both slower, and so is cut 9.
**HW** (chr21, fused, real weights, same homes, 48 channels; kernel cycles, and the model of the fused system):

| rung | lane model, fused | CS-3 | B per PE |
|---|---:|---:|---:|
| fill 32, cut 9 | 115,117 | 118,877 | 21,952 |
| fill 64, cut 9 | 114,146 | 119,064 | 22,748 |
| **fill 128, cut 8** | 107,057 | **110,504 (−7.0 %)** | 24,476 |
| fill 128, cut 7 | 107,251 | 112,852 | 24.6 k |
| fill 256, cut 8 | 111,340 | | 26.8 k |
| fill 256, cut 7 | 114,565 | | 27.1 k |
| fill 128, cut 8, both halves placed with the narrowest window that the halves alone prefer (λ = 0.25) | 110,525 | 112,007 | 24.3 k |

The fused system prefers a higher rung than the UP solve alone. Cut 7 ran 112,852 cycles (0.221 ms per application with 8 per launch), 2 % above cut 8, where the fused model had them equal: cut 8 is the rung to use.
The sum of the two halves is not the criterion for a fused schedule, the model of the fused system is: by the
sum, cut 7 was 1.9 % ahead of cut 8 and the λ = 0.25 pair 1.4 % ahead of the placer's own windows, and on the
wafer both are behind (+2.1 %, +1.4 %), as the fused model ranked them; fill 256 is behind in the fused model
(cuts 7 and 8). Fill 128 cut 8 with the placer's windows is bracketed on every side. CHUNK, the last free
parameter of the kernel, scored 106,252 / 105,424 / 107,057 / 110,462 cycles in the fused model at 256 / 512 /
1024 / 2048; on the wafer 512 runs 110,156 against 110,504 at 1024 (0.218 against 0.214 ms per application at
m = 8): the same, with 18.6 instead of 24.5 KB per PE.
chr1 stays on fill 64 cut 10: its
next rung (fill 128 cut 10), with both halves placed (UP 139,488 + DOWN 133,559 cycles in the
model, no better than fill 64), needs 41,054 bytes per PE as the fused system with real weights, values on the
non-unit nonzeros, 16-bit slot positions and same homes at CHUNK 512: over the 36,000 the build
allows (a plan with tail classes on both halves is no guide here: they mirror each other and put 12,420 weights on
one PE).

**chr1, tuned the same way** (lane model of the fused system, the criterion; real weights, same homes, CHUNK 512;
the wafer ran 283.7–287.6 k cycles for the first row, so the model is 1.4–2.7 % low):

| chr1 fused schedule | the halves alone (DOWN, or UP where named) | fused system |
|---|---:|---:|
| **UP λ 4, DOWN λ 2, same homes with slack 1 (the one that runs)** | 135,729 | **279,806** |
| UP λ 4, DOWN λ 4 | 136,056 | 283,060 (+1.2 %) |
| UP λ 4, DOWN λ 1 | 135,913 | 279,877 (+0.03 %; its plan needs 36,660 B per PE before the weights: does not fit) |
| UP λ 4, DOWN λ 8 | 142,119 | |
| UP λ 2 / UP λ 8 (UP alone; λ 4: 131,910) | 143,908 / 136,754 | |
| slack 0 for the output rows | | 282,703 (+1.0 %) |
| CHUNK 256 | | 315,367 (+12.7 %) |
| CHUNK 1024 | | does not fit the PE (the buffers double) |
| the next rung (fill 128 cut 10), both halves placed | UP 139,488, DOWN 133,559 | 41,054 B per PE: does not fit |

Every neighbour of chr1's schedule is slower or does not fit. **HW** check of the two that fit (real weights, `--valp
1 --rp16 1`, CHUNK 512, `--batch 8`, 48 channels; kernel cycles and ms per application one at a time / with 8
per launch): the schedule that runs 283,721 cycles, 0.967 / 0.448 ms; slack 0 288,153, 0.902 / 0.453; the DOWN half on
tail classes (rounds UP then DOWN, same homes) 288,562, 0.949 / 0.452.

**chr1.** The 2K system (31,853,236 rows, 1.096 B nonzeros, 24 rounds) fits the PEs with unit weights: 35,824 B
at CHUNK 256, or 32,576 B at CHUNK 512 with `--rp16`; with real weights it needs `--valp 1` (+ 2.1 KB) and
therefore the `--rp16` form. `--rp16` with both home tables balanced is off on simulator builds (the 2.10.1 simulator
fails it); the wafer passes it: chr21 fused with weights, `--valp 1 --rp16
1`, 264 solves, 22.6 KB per PE, 0.314 ms per application with batches queued.

The two solves on chr1, for comparison (**HW**, 48 channels):

| chr1, ms per application (min) | I/O, one at a time | complete, one at a time | I/O, queued (4) | pipelined complete (4) | kernel cycles |
|---|---:|---:|---:|---:|---:|
| the UP solve alone (control job; 1.64 + 38.76 MB) | 4.031 | 5.257 | 3.407 | 3.740 | 133 k |
| the DOWN solve alone (tail classes; 36.87 + 2.28 MB) | 4.290 | 7.533 | 3.517 | 4.764 | 158 k |
| two solves | 8.32 | 12.79 | 6.92 | 8.50 | 291 k |

**chr1 with real weights.** The driver plans the system again on the worker, and the worker ends it at the memory
its job asks for; a valued 2K plan peaks at 70.2 GB.
`SdkLauncher(artifact, resource_mem=...)` defaults to 67 GiB (Cerebras documentation, appliance mode; in the
client the request goes to the worker task of an execute job), and the worker nodes have 162 Gi allocatable.
`launch_dld.py --mem-gb` (`DLD_LAUNCH_MEM_GB`) passes it. **HW**, chr1, 48 channels, `--valp 1 --rp16 1`, CHUNK 512
(the weights: the number of mutations on each node, 17,083,133 on 9,208,156 nodes; all 400,000 outputs within
3.2·10⁻⁷ of the float64 solve, scaled error 1.2·10⁻⁹):

| chr1, ms per application (min) | I/O, one at a time | complete, one at a time | I/O, queued (4) | pipelined complete (4) | kernel cycles | B per PE |
|---|---:|---:|---:|---:|---:|---:|
| two solves (above) | 8.32 | 12.79 | 6.92 | 8.50 | 291 k | |
| fused, unit weights, `--rp16 1`, CHUNK 512 (the control: the same kernel options) | 1.018 | 1.359 | 0.540 | 0.645 | 300,327 | 32,576 |
| **fused, real weights** (`G Gᵀ w`; 140 GiB asked, 70.2 GB used) | **0.971** | **1.254** | **0.558** | **0.632** | 306,199 | 34,684 |
| **fused, real weights, DOWN half placed, rounds UP then DOWN** (96 GiB asked, 70.2 GB used) | **0.977** | 1.293 | **0.527** | **0.611** | **283,333** | 34,358 |

With the real weights one application costs 8.5 times less link time than the two solves one at a time, 13.1
times less queued (0.527 against 6.92 ms), and 10 times less as a complete application. The weights cost nothing
on the link and 2 % in the kernel; `--rp16` at CHUNK 512 is 8 % faster in the kernel than CHUNK 256 (300 k
against 327 k cycles); rounds UP then DOWN with the placed DOWN half take another 7.5 % (306 k → 283 k; chr1 is
dominated by its fat rounds, so less than chr21's 19 %).

## 7. One application at a time: where the time goes, and a caller in device layout

Queued or batched applications overlap their transfers. A caller whose next input depends on this output
(Lanczos, power iteration) cannot queue, so for it everything is in series, the host's own work included.

**The budget** (**HW**, chr21 fused with real weights, 48 channels; `run_dld_test.py --modes ...,probe`, three
jobs; ms, min / median):

| part | ms | how we know |
|---|---:|---|
| the H2D call | 0.13 | the nonblocking call returns after 0.13 ms. Alone and blocking it takes 0.03 for one PE, 0.12 as soon as it touches all 755 PE rows (one PE column, 3 KB) and 0.13–0.14 for the whole 1.64 MB |
| b on the wire after the call returns | 0.14 | **inferred**: the remainder, and 1.6 MB at the 11.6 GB/s of the worker's port |
| kernel | 0.18 → 0.14 | TSC: 153 k cycles, 119–124 k with the schedule of §6 |
| the D2H | 0.30–0.34 | alone and blocking: 0.11–0.18 for one PE, 0.26–0.27 for one word from one PE column over all 755 rows (3 KB), 0.33–0.34 for 1.63 MB |
| sum | 0.75 | measured 0.72–0.79, back to back |

- The cost that does not depend on the bytes is not the host waking up: the worker has no CPU idle states
  (cpuidle driver: none), a thread wakes in 5–8 µs after any idle gap, and a solve costs the same back to back,
  after a sleep of 0.3–20 ms and after a busy gap.
- It is per call (0.03 ms H2D, 0.11–0.18 ms D2H) and per PE row of the region: one PE column over 16 / 64 / 256 /
  755 rows takes 0.029 / 0.032 / 0.055 / 0.120 ms to write, and a read grows by 0.10 ms between 256 and 755 rows.
  The bytes are mostly hidden under it. The same bytes over half the PE rows (two words per PE): the H2D 0.097
  against 0.141 ms, but b has a home in every lane; the D2H 0.302 against 0.339 ms at the minimum and 0.338
  against 0.358 at the median (twice, two jobs); over a quarter of the rows nothing. The whole sequence (H2D,
  kernel, D2H) with both transfers over half the rows, three interleaved pairs in one job: 0.641–0.662 ms against
  0.675–0.700 (medians 0.684–0.692 against 0.722–0.729), so 0.03 ms; over a quarter of the rows 0.73–0.77, slower.
  **Built and measured (`--same-homes --same-words 2`, gate `--same-lanes 378`):** the samples'
  inputs go into the 378 lanes 188..565, a PE holds two samples, and the kernel writes each output into the slot
  of its sample's input (`YDST`, a table of MAX_Y words), so the y array is still the next x array; both regions are
  (112, 188, 530, 378) × 2 words, the same 1.60 MB. chr21 on fill 128 cut 8, 48 channels, every output checked (0 of
  400,000 differ in every sequence), jobs in the order half / reference / half in one window
  (min / median ms per application):

  | sequence | half rows (job 1) | half rows (job 3) | reference (job 2) |
  |---|---:|---:|---:|
  | one at a time, the caller's sequence (`opr:1`) | 0.751 / 0.786 | 0.728 / 0.784 | 0.747 / 0.777 |
  | one at a time, pack + unpack (`nbr:1`) | 0.770 / 0.801 | 0.767 / 0.825 | 0.754 / 0.802 |
  | 8 singles queued (`nbr:8`) | **0.338 / 0.345** | **0.334 / 0.349** | 0.383 / 0.399 |
  | kernel (TSC, bottleneck PE) | 116,666 cycles | 117,125 | 110,515 |

  With half rows, 4 batches of 8 queued (`btr:4`) take 0.262 / 0.271 ms against 0.263 / 0.275, and `dld_iter` at m = 8 0.229 / 0.235 against 0.220 / 0.228 (every iterated launch bit for bit equal to single launches).

  With the inputs in rows 0..377 (`--same-lanes-at 0`, the probe's rows; wafer 118,823–118,899 cycles against 110,543) the result is the same: no gain one at a time, queued singles 0.334–0.335 against 0.382 (−9 to −20 % over all half-row jobs).

  **The outputs in fewer PE columns**: a read of the same bytes from fewer columns with more words
  was faster in §1.6 (2.28 MB: 0.47 → 0.37–0.39 ms), so the same builds without `--same-lanes` keep every input in
  its lane and put the outputs into ⌈530 / W⌉ classes: x and y over 265 columns × 755 rows × 2 words or 133 × 4 (the
  same 1.60 MB). Lane model 113,705 / 134,779 cycles against 107,057; CS-3 (every output checked):
  No gain one at a time (the 2-word medians 0.008–0.014 ms worse, the minima mixed; 4 words slower) and none
  queued. The kernel pays +7.6 % / +32 % for the outputs in fewer classes; the fewer-columns effect of §1.6 does
  not show at 1.6 MB, or is smaller than that.

  Half rows, one at a time: no measurable gain (a gain would need both half-row jobs better on the minimum and the
  median; the `opr:1` medians move by −0.004 to +0.038 ms). The kernel pays 6.2 k cycles
  (+5.6 %; the lane model said +4.8 k), only 0.007 ms, so it does not explain the result: the probe's 0.03 ms
  did not appear in the build. The reference itself moved by more than that between jobs (minimum 0.680 and
  0.747 ms). Queued singles: −9 to −12 % on the minimum (0.334–0.338 against 0.367–0.383 in the reference's
  jobs), −12 to −13 % on the median (the per-row cost of §7 is paid over half the rows; half the channels are
  no limit at 1.6 MB). chr1 cannot use it (a third more
  nonzeros on the busiest PE than CHUNK 512 holds). Batches queued gain nothing (their calls are already few),
  and `dld_iter` loses (its per-application time is the kernel's). Opt-in for chr21-size callers that queue
  singles; nothing else changes.
- No gain: arrays on huge pages (0.136 / 0.327 ms); the H2D as two halves from two threads (0.39–0.42 ms).
- **Streaming instead of copy, for this shape** (**HW**, streambench, the same-homes region 530 × 755 PEs, 1 word per
  PE, 48 channels, 8 repetitions, min / median ms): the copy round trip 0.479 / 0.516, the copy sequence with a launch
  0.494 / 0.538, the streaming round trip (each PE echoes its word as it arrives: no launch) 0.494–0.548 / 0.550–0.565;
  a copy read alone 0.341 / 0.393, a launch with a streaming read 0.344 / 0.390; eight queued 0.367 (copy) and 0.362
  (streaming). The streaming round trip posts the read together with the write and still costs their sum, so a
  streaming read cannot be expected to hide under the kernel either.
- **Never keep the worker's other cores busy during transfers**: with spinner threads on 58 of its 64 cores one
  solve took 22–33 ms.

**The host's share is removable.** Pack (0.15–0.22 ms) and unpack (0.15–0.19 ms) are in series with the link for
such a caller: 0.3–0.4 ms beside 0.75. Three steps, each **HW** on chr21 (one job per row; the first column is
the same job's pack + link + unpack):

| what the caller does between two applications | host work | complete, one at a time (min / median) | same job, pack + link + unpack |
|---|---:|---:|---:|
| unpack into row order, its arithmetic, pack | 0.30–0.41 ms | 1.09–1.20 / 1.16–1.36 | |
| keeps its vectors in the x array's layout: the H2D takes the vector as it is and ONE pass (y array → next x array) replaces unpack + pack (`DevIO.operator_map` / `apply_device`, driver `opr:1`) | 0.23–0.28 | 0.98–1.08 / 1.04–1.13 | 1.09–1.17 |
| the same, output homes in the PE row of the sample's input home (`--y-order xhome`): the pass reads near where it writes | 0.157 | 0.973 / 0.996 | 1.156 |
| **the input and the output of a sample on the SAME PE (`--same-homes`): the y array is the next x array** | 0.002 | **0.734–0.746** / 0.82–0.85 | 1.20 |

`--same-homes` (`dld_plan.paired_homes`, `fused_gate.py --same-homes`): an input is added by a PE of its lane
(PE row = the input row's class), an output is captured from its class's column multicast (PE column = the
output row's class), so one PE can serve both if no two samples want the same one. Output rows have no
consumers, so their class is free: inside every input class the outputs take distinct classes (chr21 and chr1:
530 samples per class, 530 classes). Then every sample has one PE, the x region and the y region are the same
530 × 755 PEs with one word each (1.601 MB for 1.600 MB of values, where the two regions were 1.643 and 1.634),
and the two arrays have the same layout: nothing is left to do on the host. The dot products and sums of an
iterative method do not care about the order (the 150 PEs without a sample hold zero in both arrays).
An H2D in that shape costs 0.142 ms against 0.122, and the whole sequence 0.701 ms against
0.690–0.719. Kernel: 125,866 cycles, and 118,971 when the output rows get one round of slack after their latest
input from another class (`--same-slack 1`, the default: their piece then does not wait for a value that
crosses the wafer; lane model 120.2 k and 115.1 k), against 123,930 without same homes. A caller in device
layout has no host work in the queued sequences either: 0.37–0.40 ms per application queued, 0.27–0.28 with
batches, complete (the arrays of a batch coincide the same way, right-hand side by right-hand side: host test). The price: a caller that wants the outputs in row order unpacks them more slowly than from
`natural` homes (0.17–0.19 against 0.15 ms), so `natural` stays the default and `xhome` / same homes are for
callers that feed outputs back.

**chr1** (**HW**, real weights, `--valp 1 --rp16 1`, CHUNK 512, DOWN placed, rounds UP then DOWN, same homes with
slack 1; 96 GiB asked on the worker, 70.4 GB used; all 400,000 outputs within 3.8·10⁻⁷ of the float64 solve): the
same 530 × 755 PEs, 33.1 KB per PE, kernel 287,609 cycles, 1.5 % above the build without same homes (283,333;
on chr21 same homes run 1.6 % above with slack 0 and 4 % below with slack 1). One
application for a caller in device layout: **0.940 ms** complete (median
1.004), against 1.47 with pack and unpack in the same job, 1.25–1.29 with `natural` homes and 12.79 as two
solves; queued 0.537 ms. Simulator (SDK 2.10.1, S = 16, `sim_io.sh sq_same`): bit for bit against the host
emulator, singles, the caller's sequence and queued pairs.

**On the SDK's 16 channels** (the same schedule and flags, built with the supported `cslc`; **HW**): chr21 0.807 ms
complete one at a time (median 0.857), 0.384 queued, 0.341 with batches queued, kernel 118,823 cycles. chr1 at 16 channels: 1.049 ms complete one at a time, 0.546 queued.
chr1 with the driver's 96 GiB request; every solve checked. The 48-channel front end is worth 8 % (chr21) to
10 % (chr1) to a caller that applies one at a time, nothing to queued singles, and 19 % where batches are queued.

**What is left for one application at a time.** The set-up of two transfers over 755 PE rows (0.4 ms: inside
the SDK's runtime), 1.6 MB of f32 each way at the worker's port (0.28 ms), and the kernel (0.14 ms on chr21,
0.34 on chr1). The first two go only by not transferring between applications: §8.

## 8. Several applications per launch: the result fed back on the wafer (`dld_iter`)

With same homes the output of a sample is on the PE that reads the sample's next input, in the same word. So
"apply the operator to its own result" needs no fabric traffic and no host: the PE reads its input for solve
k + 1 from the word where solve k left its output. `dld_iter(m, σ, θ)` (kernel) runs m solves in
one launch on the batch machinery (every PE starts the next solve by itself when it has finished the one
before), and after each solve replaces its result by

    v_k = σ · (A v_{k−1} − θ · v_{k−1})          A = G D Gᵀ, three separately rounded f32 operations per sample

σ keeps f32 in range (one application of chr21's operator grows a vector by 1.6·10⁶; the driver takes the power
of two below its inverse, so the scaling is exact) and θ shifts the operator (a Newton or Chebyshev basis
step). The results are stored last first: the host reads v_m with a one-word read, or all m of them
(`DevIO.apply_iter`, driver `itr:m` / `itar:m`; m ≤ the kernel's `--batch`).

**The check is bit for bit**: the same m applications one launch at a time (H2D, `dld_solve`, D2H), with the
scale and shift done on the host in the same three f32 operations, give exactly the device's v_1 … v_m. On the
simulator (`sim_io.sh sq_iter`: m = 2, 3, 4, with and without a shift) and on the CS-3 (m = 2, 4, 8; 400,000
nonzero values; shift θ = 5.2·10⁵).

**HW**, chr21, real weights, same homes, kernel built with `--batch 8` (118,877 cycles per application), ms per
application (min / median), every launch of the first and last repetition checked as above:

| applications per launch | 48 channels | 16 channels (the SDK's `cslc`) | the launch as a whole (48 ch) |
|---|---:|---:|---:|
| 1 (the caller in device layout, §7) | 0.705 / 0.777 | 0.785 / 0.835 | 0.71 |
| 2 | 0.451 / 0.465 | 0.472 / 0.498 | 0.93–0.96 |
| 4 | 0.294 / 0.308 | 0.310 / 0.320 | 1.25–1.28 |
| **8** | **0.229 / 0.232** | **0.232 / 0.238** | 1.83–1.86 |
| 4, all four results read back (4 words per PE) | 0.436 / 0.448 | 0.445 / 0.467 | 1.86–1.93 |
| for comparison: 8 independent applications queued | 0.354 / 0.388 | 0.384 / 0.389 | |

**HW**, chr1, real weights, same homes, `--batch 8`, CHUNK 512, 48 channels (283,721 cycles per application; 96
GiB asked on the worker), ms per application (min / median), checked the same way (the m = 2 check compared zero
vectors):

| applications per launch | per application | the launch as a whole |
|---|---:|---:|
| 1 (the caller in device layout) | 0.967 / 0.975 | 0.97 |
| 2 | 0.682 / 0.688 | 1.37 |
| 4 | 0.523 / 0.530 | 2.11 |
| **8** | **0.448 / 0.457** | 3.66 |
| 4, all four results read back | 0.631 / 0.678 | 2.77 |
| for comparison: 4 independent applications queued | 0.538 / 0.544 | |

The same with `--batch 16` on the SDK's own 16 channels (286,065 cycles, 33.2 KB per PE; every m checked bit
for bit on nonzero vectors in all six repetitions): 1.033 ms (m = 1), 0.707 (2), 0.548 (4), 0.466 (8), **0.423
(16)**. Between 8 and 16 a launch grows by 0.380 ms per application, the kernel's time (0.336 ms at 850 MHz, 0.381 at
750): no restart cost is resolved beyond it.

On the rung of §6 chosen for the pair (fill 128, cut 8; 110,504 cycles) chr21 costs 0.710 ms with 1
application per launch, 0.435 with 2, 0.281 with 4 and **0.214** with 8 (0.415 with all four results read back).
Built with `--batch 16` on the SDK's own 16 channels (24.5 KB per PE): **0.184 ms per application with 16 per
launch** (0.224 with 8, 0.300 with 4), and 0.370 with all 16 results read back (16 words per PE); all bit for bit,
also with a shift. σ comes from a short power iteration of single launches (the growth of one application
converges to 6.0·10⁹ on chr21 within three steps); with the growth of the first step alone (2.9·10⁶) 16
applications overflow f32.

**Up to 64 per launch** (fill 128 cut 8, `--batch 64`, the SDK's 16 channels; 24.9 KB per PE, 110,475 cycles;
every m but 8 checked bit for bit on nonzero vectors in all six repetitions, m = 8 on zero vectors only), ms per application (min / median):

| applications per launch | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| per application | 0.802 | 0.484 | 0.310 | 0.222 | 0.185 | 0.165 | **0.155** |
| the launch | 0.80 | 0.97 | 1.24 | 1.78 | 2.97 | 5.29 | 9.94 |

Between 32 and 64 a launch grows by 0.145 ms per application, the kernel's time (110,475 cycles: 0.130 ms at 850
MHz, 0.147 at 750, 0.150 at the measured 737): no restart cost is resolved beyond it. That is the floor of this path; what is left above it at m = 64 is the launch's
own 0.6 ms spread over 64 applications (0.01 ms each). `--trim` (no clears at a solve's start) does not move
it: 109,485 cycles against 110,504, 0.216 ms against 0.214 at m = 8.

A chr21 launch costs 0.64 ms plus 0.15 ms per application (chr1: 0.7 ms plus 0.38): the link is paid once, and
what is left per application is about the kernel's time (above). Eight dependent applications per launch are faster
per application than eight independent ones queued, and the channel count does not matter. Reading every
intermediate vector back costs its bytes (4.8 MB more for m = 4: 0.6 ms).

What it is for: an algorithm that applies the operator several times before the host needs to look. Subspace
(power) iteration between two orthogonalisations, a Chebyshev or Newton polynomial of the operator, and the
s-step ("communication-avoiding") Krylov methods, which build v, Av, …, Aˢv first (`itar`) and orthogonalise
afterwards. A Lanczos iteration that needs its dot products after every single application is m = 1, the
caller of §7. The basis is the caller's numerical choice: in f32 a monomial basis loses its small components
after a few steps, which is what the shift θ is there for.

## 9. Which configuration for which caller, and where its time goes

Everything below is **HW** on the CS-3 with real weights (`G Gᵀ w`, the number of mutations on each node), f32
in and out, every result checked against float64 or bit for bit against single launches. Per application of
`G D Gᵀ w`, ms (min over the repetitions of one job):

| the caller | build | chr21 | chr1 | 16 channels (SDK's own compiler): chr21 / chr1 |
|---|---|---:|---:|---:|
| needs the result before the next application, and works in row order (Lanczos with its own vectors) | `--fused --y-range`, `natural` homes, `DevIO.solve_queued` one at a time | 1.11 (pack + link + unpack) | 1.25 | |
| needs the result before the next application, keeps its vectors in device layout (Lanczos: dot products and axpys do not care about the order) | `--same-homes`, `DevIO.apply_device` | **0.71–0.75** | **0.94–0.97** | 0.79–0.81 / 1.03–1.05 |
| applies the operator m times before it looks (subspace iteration, Chebyshev / Newton polynomial, s-step Krylov) | `--same-homes --batch M`, `DevIO.apply_iter` (`dld_iter`) | m = 8: **0.214**, m = 64 (16 channels): **0.155** (amortized) | m = 8: **0.448**, m = 16 (16 channels): **0.423** (amortized) | m = 16: 0.184 / 0.423 |
| many independent right-hand sides (a block of vectors) | `--batch NB`, `DevIO.solve_batched`, queued | 0.27–0.29 | 0.53 (singles queued) | 0.34 / 0.55 |

**Where the time of the best configuration goes** (chr21, fill 128 cut 8, same homes), and the experiment that
bounds each term:

| term | m = 1 | m = 64 | bounded by |
|---|---:|---:|---|
| kernel | 0.130 | 0.130 | TSC, max over PEs (110,475 cycles; 850 MHz, 0.147 at 750); the schedule is bracketed by rung (fill 64 / 128 / 256, cuts 7–9), window and rounds on the wafer (§6) |
| restart of a solve by every PE | | not resolved | the slope of the launch time between m = 32 and m = 64 (0.145 ms per application) is the kernel's time at 750 MHz |
| H2D call + b on the wire | 0.27 | 0.004 | the probe: the call returns after 0.13 ms; 1.6 MB at the worker's port (0.14, inferred) |
| D2H | 0.30–0.34 | 0.005 | the probe: 0.26–0.27 for one word over 755 PE rows, 0.33–0.34 for 1.6 MB |
| host work | 0.002 | 0 | same homes: the y array is the next x array (§7) |
| measured | 0.71 | 0.155 | |

For one application at a time the link is 0.57 of 0.71 ms. Cerebras documents a fixed cost of the same order:
the bandwidth-test example (`sdk-examples/benchmarks/bandwidth-test/run.py`) gives "the overhead of TCP is about
200 us, a non-negligible cost when the transaction is small", and says it "can be amortized if multiple requests are
combined together into one TCP transfer … The runtime can aggregate multiple nonblocking H2D/D2H commands
implicitly". One application at a time has a write and a read that cannot be combined (the read waits for the
kernel, which waits for the write). Our own measurements do not split that way: the H2D call costs 0.03 ms and the
cost grows per PE row of the region (§7), and the runtime log shows RoCE flows, one per channel; so the 0.2 ms is
an order of magnitude consistent with what we measure, not an explanation of it (inferred). The documented
aggregation of nonblocking calls is what §1.4 measures (`nb:1` against `block`: a blocking call adds
0.05–0.07 ms), and m applications per launch (§8) remove the transfers in between. What it
costs is set per call and per PE row by the SDK's runtime (§7; arrays, threads, huge pages and row counts were all measured
and change it by 0.03 ms or less; the 48-channel front end by 0.06 ms on chr21 and 0.11 on chr1). With m applications per launch it is paid once, and at m = 64 the time is the
kernel plus 3 % at the measured 737 MHz (the launch's share). chr1 the same way: 0.94 ms one at a time, 0.42 at m = 16
(kernel 0.381 at 750 MHz + 0.04 for the launch). chr1 stays on fill 64 cut 10: its next rung does not fit the PE (41,054 bytes at CHUNK 512, §6).

**Each caller against its floor** (chr21, 48 channels, m = 64 on 16; floor = the kernel alone, 0.150 ms per application at the
TSC's measured 737 MHz):

| caller | measured | floor | gap | what bounds the gap |
|---|---:|---:|---:|---|
| one at a time (same homes) | 0.71–0.75 | 0.150 | 0.56–0.60 | the write and the read cannot overlap the kernel (the read needs its result, the kernel its input); their cost is per call and per PE row (§7). Tried against it: streaming = copy (§4, §7), a streaming read posted at the launch 0.98–1.01 (§4), half the PE rows at two placements and the outputs in 265 or 133 PE columns: no gain (§7), 49–58 channels = 48 (§4), the direct link's round trip 0.57–0.61 against copy's 0.48–0.52 (§1.7), `call` = `launch`, polling, huge pages, two threads, no idle states (§4, §7), every documented transfer function (§4) |
| m applications per launch (`dld_iter`) | 0.155 (m = 64) | 0.150 | 0.005 (3 %) | the restart and the launch's share (the overlap test's busy loop costs 0.004 ms per launch); the transfers are paid once (§8) |
| independent right-hand sides, singles queued | 0.37–0.40 (half rows 0.33–0.35) | 0.150 | 0.22–0.25 | the link: the same transfers queued without a kernel cost 0.41–0.45 ms per cycle in the overlap test (§4, COL_MAJOR), so the kernel is already hidden; half the PE rows −9 to −20 % (§7) |
| independent right-hand sides, batches queued | 0.262–0.29 | 0.150 | 0.11–0.14 | the link: 12.8 MB each way per batch of 8 queued alone 1.72–1.87 ms = 0.215–0.23 per right-hand side (COL_MAJOR; ROW_MAJOR 1–6 % less); the rest (≤ 0.05) is overlap the explicit pipeline does not recover (0–4 %, §4); the overlap test's serial batch-sized cycle (8 words, 1.04 ms of TSC work) costs 2.01–2.02 ms against DLD's batch of 8, 2.10 ms, so the busy loop stands for the kernel; fewer bytes means lower precision (f16 b rejected, outputs f32 by policy) |

The floor uses the TSC's rate measured by the overlap test: back-to-back launches of a busy loop of N TSC cycles
take N / 737 MHz + 0.004 ms of wall time (one task, N for 130 and 1,040 µs at 850 MHz), not N / 850 MHz. So the
kernel's 110.5 k cycles are 0.150 ms of wall time (the `tsc_ms` the drivers print uses 850 MHz and is 13 % low),
and the slope between m = 32 and 64 (0.145 ms) is the kernel's time: the 0.005 left at m = 64 is the launch's share
(inferred from that test; the docs give no clock rate).

**Measured and closed** (each with its number in the section named):

- streaming instead of copy: the same rate at the same regions and bytes; H2D and D2H serialise in streaming mode
  (also for one fused application at a time, §7: 0.49–0.55 against 0.48–0.54
  ms); the direct link (`SdkLayout` streams): 7.3–7.5 GB/s, no faster than copy; the other documented transfers
  (`memcpy_h2d_colbcast` / `rowbcast`, `memcpy_h2d_stride`) move replicated or strided data, which the operator does
  not have
- channels: 16 → 32 → 48 raise the rate of large transfers (7.1 → 9.9 GB/s); 49–58 run at 48's rate (the
  fused operator at 52 too); 59 and 60 hang for any band split: 58 is the runtime's limit (§4); the ceiling is the
  worker's 100 GbE port (§1.2, §1.9); for the fused operator 16 cost 8–10 % one at a time and nothing queued (§7)
- bytes: balanced homes, x in few columns, class swaps (§2); the y read as a column range (§6); f16 / y21 / y24
  outputs are lossy and opt-in (§2); f16 for b is rejected (rounding is amplified where outputs cancel)
- host side: ROW_MAJOR arrays, column ranges, threads, AVX2 decode, no host work with same homes (§3, §7)
- calls: `SdkRuntime.call` = `launch`; polling = `task_wait`; memcpy buffer columns no gain; huge pages and two
  threads no gain (§4, §7); a call's cost is per call and per PE row, not host wake-up (§7)
- transfers overlapped with the kernel across queued launches: they already are (the plain protocol 0.66–0.87 of
  work + transfers); an explicit pipeline with two slots gains 0–4 % (§4, streambench `ov`)
- transfers over half the PE rows: built (`--same-words 2`); one at a time no gain (the probe's 0.03 ms did not appear; the kernel's +5.6 % is 0.007 ms of it), queued singles −9 to −12 % (§7)
- the mutation vector: never crosses the link (`--fused`, §6); the outputs and the next inputs never cross it
  between applications (`dld_iter`, §8)
- the fused kernel, chr21 and chr1: rounds UP then DOWN, a DOWN placement, the rung and the windows chosen by the
  fused model, `--same-slack`, `--y-slack`, `--trim`, CHUNK 256–2048 (§6, §8); overlapping the two halves is
  slower for every offset; chr1's next rung and CHUNK 1024 do not fit the PE
- the worker's memory for the driver: `SdkLauncher(resource_mem=)` (§6)

**Policy, not performance:** 32 / 48 channels come from a derived, unsupported compiler front end; the main
configurations above also have their numbers on the SDK's own 16 channels (the half-row and fewer-column builds ran on 48 only). The lossy output formats stay off by
default. The SDK 2.10.1 simulator ends some runs with consecutive solves (the CS-3
does not; reproducer `trsv/dld/sim_queue_repro.sh`).
