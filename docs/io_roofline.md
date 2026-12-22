# Host-link I/O model and roofline for the WSE-3

## Link model and roofline for every workload of the paper

Script: `experiments/io_roofline/io_roofline.py`. It prints every number below, writes the three figures (into `docs/figures/` by default; they are not committed: run
it to make them), and fills
the tables between the `BEGIN`/`END` markers (`--write-doc docs/io_roofline.md`).
Tags: **HW** = measured on the CS-3; **GPU** = A100 runs, unverified; **est.** = this model, or a value pro-rated from a measured one, never run.
On-chip times are kernel cycles at **750 MHz** (the paper's clock; the drivers' `tsc_ms` uses 850).

Question: is there a model and roofline showing whether the wafer is a good target for each workload,
and are larger problems I/O bound?

### Answer

- **The link model fits the CS-3 to ±12 %.** One product: t = 0.262 ms + (B_in + B_out) / 8.88 GB/s. Queued
  products: t = 0.127 ms + max(B_in, B_out) / 8.76 GB/s. Both at 16 channels, ROW_MAJOR, balanced and legacy homes.
  A1 and R1 are link only: one product's round trip is A1 + B / R1 + the kernel. A queued operator's time lies in
  [max(link, kernel), link + kernel]; the queued formula alone is 24–39 % low there.
- **A single UP product (Gᵀw) is link-bound 21–31× (link only), 31–45× complete** (with host pack and unpack:
  chr21 2.14 ms, chr1 7.17, 1000 Genomes chr1 3.18). The fixed term alone (0.262 ms) is longer than every UP solve
  (0.066–0.176 ms), so no vector size makes link time equal solve time. It still beats the GPU 6–9× (link only) and
  4.2–6.0× (complete), because the GPU streams the whole graph each solve. The paper does not rest the wafer's case
  on single products.
- **The stored-once PCA operator needs k ≥ 5 (chr21), 2 (chr1), 3 (chr1, 1M haplotypes) applications per vector
  crossing to be chip-bound.** The PCA steps run 8–32 applications per launch. `dld_iter` at 16 per launch measured
  0.166 ms per application on chr21 against 0.131 on chip: I/O ÷ chip 0.26 (HW).
- **Power and Lanczos steps are chip-bound.** Only the step's coefficients cross, once per launch of 8–32 steps.
  Real 30-PC Lanczos runs on chr21 (a blocking read and a host check per launch) take 1.42–1.61× the chip time per
  step (HW). Of the 0.42–0.61× on top, the modeled link is 0.06×; the rest is host work (inferred). Queued timing loops, with no read
  per launch, run within 1.3 % of the chip cycles (HW). Against the GPU estimate: 76–87× (real run), 111–178×
  (loops).
- **Genotype SpMV with column propagation is link-bound ≈ 16×, and still 4.8× faster than 4 A100 (HW / GPU;
  the 16 uses the as-built kernel's chip time on SDK 2.10, 50,648 cycles).**
  As built (x copied to every PE row) it is link-bound 15,122×.
- **Larger problems, by workload.**
  - Single UP: I/O ÷ chip rises with the graph (chr21 20.6 → chr1 28.5), because the output is mutation-sized.
  - Operator: it falls with chromosome length (chr21 4.8 → chr1 1.7). Its vectors are sample-sized and fixed, while
    the chip work grows with the edges. It rises with the cohort (chr1 1M haplotypes 2.4: vectors 2.5×, edges 1.5×).
    k stays ≤ 5.
  - SpMV: it rises with ρ, and so does the lead over the GPU. The GPU streams the matrix
    each product; the wafer keeps it.
- **Crossover (link time = chip time).**
  - One product: none for any UP solve, nor for the chr21 operator (A1 > chip time). Only the chr1 operator
    (1.00 MB in + out) and chr1 at 1M haplotypes (2.08 MB) have one. Their transfers are 3.2× and 3.8× past it.
  - Queued UP: chr21 none; chr1 0.43 MB, and its y (38.8 MB) is 90× past it. Queued chr21 operator: 0.04 MB,
    its 1.60 MB 41× past.
  - Queued chr1 operator: its 1.60 MB is below its 2.17 MB crossover (0.74×), so the link model says chip-bound.
    It measured 0.503 ms against 0.375 on chip, because transfers and kernel overlap only in part.

### Model and fit

memcpy pads every PE of a region to the busiest PE, so B is shipped bytes (4 × PEs × max words), not useful bytes.

- **One product (`nbr1` / `opr1`: H2D, launch, D2H, one at a time).** The measured span holds the kernel, so the
  fitted quantity is link = io − cycles / 750 MHz. Fit: t_link = A1 + (B_in + B_out) / R1.
- **Queued (`plr8`: 8 products in flight).** H2D and D2H of different products overlap, so per product
  t = AQ + max(B_in, B_out) / RQ. Fit on UP solves only. For those the kernel (≤ 0.18 ms) hides under 1.2–11 ms of
  transfer. The operator's kernel is not small against its transfers, so its queued time lies between
  max(link, kernel) and link + kernel. The operator points are checks against that bracket, not fit points.
- **Fit method.** Relative least squares over the fit rows; held-out rows checked after. Fit rows: 4 UP builds
  (square / aux rows × chr21 / chr1) with balanced and with legacy homes (y 9–92 MB), plus the two operator builds
  (1.6 MB each way) for one product. Held out: zero-flag rebuilds of the chr21 UP builds (another job), two more
  chr21 operator builds, chr1 at 1M haplotypes, 1000 Genomes chr1.
- **Check of the kernel subtraction.** The chr21 and chr1 operators move identical bytes. Their io gap is 0.248 ms;
  the kernel gap is 0.243 ms at 750 MHz and 0.247 at the TSC's 737 MHz.

<!-- BEGIN io_roofline.py fit -->
| mode | fitted constants | points (fit / held out) | distinct sizes | fit residual (RMS / max) | held-out max | leave-one-out range | on medians |
|---|---|---:|---:|---:|---:|---|---|
| one product: t = A1 + (B_in + B_out) / R1 | **A1 = 0.262 ms, R1 = 8.88 GB/s** | 10 / 6 | 9 | 7.1 % / 11.1 % | 5.2 % | A 0.245-0.274 ms, R 8.68-9.08 GB/s | A 0.256 ms, R 7.91 GB/s |
| queued: t = AQ + max(B_in, B_out) / RQ | **AQ = 0.127 ms, RQ = 8.76 GB/s** | 8 / 8 | 8 | 7.2 % / 11.9 % | 7.6 % | A 0.074-0.166 ms, R 8.52-9.01 GB/s | A 0.101 ms, R 8.14 GB/s |
<!-- END io_roofline.py fit -->

The residuals follow the job, not the size: the model is above the chr21 one-product builds and below the chr1 builds
(one job each). Fitting the medians instead of the minimums gives the last column.

**The final builds of the 44 held-out graphs** (22 at one million haplotypes, 22 from 1000 Genomes; square UP
builds, wafer start, the shortest of the first ten trials). Bytes: the `nbr1` `RESULT_SOLVE` lines of
`trsv/dld/studies/g500k/runs_2026-12-14/t10_g1sq_blocks.txt` and `trsv/dld/studies/kgp_chr1/runs_2026-12-14/t10_kgsq_blocks.txt`;
times: `trsv/dld/studies/first10/g500k__runs_2026-12-14__t10_g1sq_stats.tsv` and
`first10/kgp_chr1__runs_2026-12-14__t10_kgsq_stats.tsv`. Error = (predicted − measured) / measured.
The constants are the published, rounded ones.

<!-- BEGIN io_roofline.py final44 -->
- One product (44 graphs): measured = `nbr1` io − `bar` cycles (median) / 750 MHz; predicted = A1 + 0.022 ms (the timed start,
  16,384 cycles) + (B_in + B_out) / R1. The model is low by 7.51 % on average, 20.62 % at worst (`g1_chr1f_sq`); without the start term 8.63 / 20.89 %.
- Queued (`nbr8`, per product): predicted = AQ + max(B_in, B_out) / RQ. Mean absolute error 2.50 %, worst 7.18 % (`g1_chr20_sq`).
- Against the medians of the ten trials instead: 12.54 / 21.40 % low, and 6.21 / 14.24 %.
<!-- END io_roofline.py final44 -->

Figure `io_link_model.png` (written by the script; not committed).

<details><summary>Every transfer behind the fit (HW)</summary>

<!-- BEGIN io_roofline.py points -->
| mode | build | what | seq | in + out MB | measured io, min / median ms | kernel cycles (ms) | link ms | model ms | residual | role |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| one | `c21_sq_bal` | chr21 UP, square | nbr1 | 1.601 + 9.120 | 1.429 / 1.612 | 49,669 (0.066) | 1.363 | 1.469 | +7.8 % | fit (CS-3 I/O runs) |
| one | `c21_aux_bal` | chr21 UP, aux rows | nbr1 | 1.655 + 9.434 | 1.544 / 1.738 | 47,330 (0.063) | 1.481 | 1.511 | +2.0 % | fit (CS-3 I/O runs) |
| one | `c1_sq_bal` | chr1 UP, square | nbr1 | 1.601 + 38.762 | 5.188 / 5.446 | 132,106 (0.176) | 5.012 | 4.808 | -4.1 % | fit (CS-3 I/O runs) |
| one | `c1_aux_bal` | chr1 UP, aux rows | nbr1 | 1.655 + 40.097 | 5.669 / 6.334 | 128,355 (0.171) | 5.498 | 4.965 | -9.7 % | fit (CS-3 I/O runs) |
| one | `c21_sq_leg` | chr21 UP, square, legacy homes | nbr1 | 3.201 + 31.921 | 3.882 / 4.286 | 49,709 (0.066) | 3.816 | 4.218 | +10.5 % | fit (CS-3 I/O runs) |
| one | `c21_aux_leg` | chr21 UP, aux rows, legacy homes | nbr1 | 3.310 + 33.021 | 4.087 / 4.618 | 47,398 (0.063) | 4.024 | 4.354 | +8.2 % | fit (CS-3 I/O runs) |
| one | `c1_sq_leg` | chr1 UP, square, legacy homes | nbr1 | 3.201 + 88.924 | 11.208 / 12.431 | 131,662 (0.176) | 11.032 | 10.639 | -3.6 % | fit (CS-3 I/O runs) |
| one | `c1_aux_leg` | chr1 UP, aux rows, legacy homes | nbr1 | 3.310 + 91.986 | 12.540 / 14.060 | 126,747 (0.169) | 12.371 | 10.996 | -11.1 % | fit (CS-3 I/O runs) |
| one | `c21_mir_b16p` | chr21 operator (stored once) | opr1 | 1.601 + 1.601 | 0.768 / 0.801 | 98,597 (0.131) | 0.637 | 0.622 | -2.2 % | fit (CS-3 I/O runs) |
| one | `c1_mir_std` | chr1 operator (stored once) | opr1 | 1.601 + 1.601 | 1.016 / 1.044 | 280,997 (0.375) | 0.641 | 0.622 | -3.0 % | fit (CS-3 I/O runs) |
| one | `c21_sq_def` | chr21 UP, square (zero-flag build) | nbr1 | 1.601 + 9.120 | 1.551 / 1.711 | 49,693 (0.066) | 1.485 | 1.469 | -1.0 % | check (CS-3 I/O runs, a second job) |
| one | `c21_aux_def` | chr21 UP, aux rows (zero-flag build) | nbr1 | 1.655 + 9.434 | 1.657 / 1.810 | 47,333 (0.063) | 1.594 | 1.511 | -5.2 % | check (CS-3 I/O runs, a second job) |
| one | `c21_mir_std` | chr21 operator (std build) | opr1 | 1.601 + 1.601 | 0.754 / 0.805 | 98,555 (0.131) | 0.623 | 0.622 | -0.0 % | check (CS-3 I/O runs) |
| one | `c21_mir_b16` | chr21 operator (--batch 16 build) | opr1 | 1.601 + 1.601 | 0.771 / 0.805 | 98,691 (0.132) | 0.639 | 0.622 | -2.7 % | check (CS-3 I/O runs) |
| one | `c1_500k_mir` | chr1 1M samples operator | opr1 | 4.005 + 4.005 | 1.690 / 1.728 | 372,095 (0.496) | 1.194 | 1.164 | -2.5 % | check (CS-3 I/O runs) |
| one | `kgp1_sq` | 1000 Genomes chr1 UP | nbr1 | 0.027 + 15.961 | 2.220 / 2.386 | 51,806 (0.069) | 2.151 | 2.063 | -4.1 % | check (CS-3 1000 Genomes runs) |
| queued | `c21_sq_bal` | chr21 UP, square | plr8 | 1.601 + 9.120 | 1.212 / 1.274 | 49,669 (0.066) | 1.212 | 1.168 | -3.6 % | fit (CS-3 I/O runs) |
| queued | `c21_aux_bal` | chr21 UP, aux rows | plr8 | 1.655 + 9.434 | 1.220 / 1.268 | 47,330 (0.063) | 1.220 | 1.204 | -1.3 % | fit (CS-3 I/O runs) |
| queued | `c1_sq_bal` | chr1 UP, square | plr8 | 1.601 + 38.762 | 4.695 / 5.056 | 132,106 (0.176) | 4.695 | 4.552 | -3.0 % | fit (CS-3 I/O runs) |
| queued | `c1_aux_bal` | chr1 UP, aux rows | plr8 | 1.655 + 40.097 | 4.717 / 5.346 | 128,355 (0.171) | 4.717 | 4.705 | -0.3 % | fit (CS-3 I/O runs) |
| queued | `c21_sq_leg` | chr21 UP, square, legacy homes | plr8 | 3.201 + 31.921 | 3.371 / 3.600 | 49,709 (0.066) | 3.371 | 3.771 | +11.9 % | fit (CS-3 I/O runs) |
| queued | `c21_aux_leg` | chr21 UP, aux rows, legacy homes | plr8 | 3.310 + 33.021 | 3.548 / 3.681 | 47,398 (0.063) | 3.548 | 3.897 | +9.8 % | fit (CS-3 I/O runs) |
| queued | `c1_sq_leg` | chr1 UP, square, legacy homes | plr8 | 3.201 + 88.924 | 11.326 / 11.751 | 131,662 (0.176) | 11.326 | 10.279 | -9.2 % | fit (CS-3 I/O runs) |
| queued | `c1_aux_leg` | chr1 UP, aux rows, legacy homes | plr8 | 3.310 + 91.986 | 11.608 / 12.551 | 126,747 (0.169) | 11.608 | 10.629 | -8.4 % | fit (CS-3 I/O runs) |
| queued | `c21_sq_def` | chr21 UP, square (zero-flag build) | plr8 | 1.601 + 9.120 | 1.265 / 1.315 | 49,693 (0.066) | 1.265 | 1.168 | -7.6 % | check (CS-3 I/O runs, a second job) |
| queued | `c21_aux_def` | chr21 UP, aux rows (zero-flag build) | plr8 | 1.655 + 9.434 | 1.237 / 1.307 | 47,333 (0.063) | 1.237 | 1.204 | -2.7 % | check (CS-3 I/O runs, a second job) |
| queued | `kgp1_sq` | 1000 Genomes chr1 UP | plr8 | 0.027 + 15.961 | 2.059 / 2.180 | 51,806 (0.069) | 2.059 | 1.949 | -5.3 % | check (CS-3 1000 Genomes runs) |
| queued | `c21_mir_b16p` | chr21 operator (stored once) | plr8 | 1.601 + 1.601 | 0.408 / 0.419 | 98,597 (0.131) | 0.408 | 0.310 | -24.1 % | check: link 0.310; with kernel 0.310-0.441 (inside) (CS-3 I/O runs) |
| queued | `c21_mir_std` | chr21 operator (std build) | plr8 | 1.601 + 1.601 | 0.409 / 0.421 | 98,555 (0.131) | 0.409 | 0.310 | -24.3 % | check: link 0.310; with kernel 0.310-0.441 (inside) (CS-3 I/O runs) |
| queued | `c21_mir_b16` | chr21 operator (--batch 16 build) | plr8 | 1.601 + 1.601 | 0.406 / 0.422 | 98,691 (0.132) | 0.406 | 0.310 | -23.7 % | check: link 0.310; with kernel 0.310-0.441 (inside) (CS-3 I/O runs) |
| queued | `c1_mir_std` | chr1 operator (stored once) | plr8 | 1.601 + 1.601 | 0.503 / 0.512 | 280,997 (0.375) | 0.503 | 0.310 | -38.4 % | check: link 0.310; with kernel 0.375-0.684 (inside) (CS-3 I/O runs) |
| queued | `c1_500k_mir` | chr1 1M samples operator | plr4 | 4.005 + 4.005 | 0.962 / 1.064 | 372,095 (0.496) | 0.962 | 0.584 | -39.3 % | check: link 0.584; with kernel 0.584-1.080 (inside) (CS-3 I/O runs) |
<!-- END io_roofline.py points -->

</details>

### Crossover: the vector size where link time equals chip time

B* = (t_chip − A) · R. "none" means the fixed term alone exceeds the chip time.

<!-- BEGIN io_roofline.py crossover -->
| workload | chip ms (HW) | one product: B* = (t_chip - A1) R1, in + out | its bytes | queued: B* = (t_chip - AQ) RQ, larger direction | its bytes |
|---|---:|---:|---:|---:|---:|
| UP solve, chr21 (400k haplotypes) | 0.066 | none: A1 > t_chip | 10.72 MB | none: AQ > t_chip | 9.12 MB |
| UP solve, chr1 (400k haplotypes) | 0.176 | none: A1 > t_chip | 40.36 MB | 0.43 MB (107,538 f32) | 38.76 MB (90.11x B*) |
| UP solve, 1000 Genomes chr1 (6,404 haplotypes) | 0.069 | none: A1 > t_chip | 15.99 MB | none: AQ > t_chip | 15.96 MB |
| operator, chr21 | 0.131 | none: A1 > t_chip | 3.20 MB | 0.04 MB (9,701 f32) | 1.60 MB (41.26x B*) |
| operator, chr1 | 0.375 | 1.00 MB (125,359 f32 each way) | 3.20 MB (3.2x B*) | 2.17 MB (542,258 f32) | 1.60 MB (0.74x B*) |
| operator, chr1, 1M haplotypes | 0.496 | 2.08 MB (260,150 f32 each way) | 8.01 MB (3.8x B*) | 3.23 MB (808,239 f32) | 4.00 MB (1.24x B*) |
<!-- END io_roofline.py crossover -->

### Roofline

x = effective intensity, I_eff = nonzeros per application ÷ (R1 × link time per application). The fixed cost is
counted as bytes, so every workload sits on one roof R1 × I. The ridge of a kernel is P_chip / R1. A workload's
distance left of its ridge equals its I/O ÷ chip. The GPU line meets the roof at GPU parity.

Figure `io_roofline.png` (written by the script; not committed).

Figure `io_ratio_size_k.png`: I/O ÷ chip against size and k (written by the script; not committed).

Tags: a measured time or cycle count is HW; a model value or a pro-rated one is est. A derived column (I/O ÷ chip,
k, ×GPU parity, vs GPU) carries the weakest tag of its inputs: the I/O ÷ chip cell shows it, and the GPU ms cell
shows the GPU side. The fitted constants are fits to HW points; a crossover B* uses them and an HW chip time.

Columns of the tables below:
- **I/O ÷ chip** = (measured or modeled time − chip time) ÷ chip time: how far left of the ridge.
- **k** = applications on the wafer per vector crossing needed to reach the ridge = ⌈I/O ÷ chip⌉ of one crossing.
- **×GPU parity** = t_GPU ÷ t_I/O: the speedup cap if the chip took no time.
- **vs GPU** = t_GPU ÷ measured (or modeled) time.

GPU times:
- chr1 UP 43.2 ms and DOWN 26.9 ms are Mikado on one A100, unverified.
- Other graphs: pro-rated by edges (est.). The operator is UP + DOWN.
- SpMV: cuSPARSE on 4 A100, 5.546 ms at ρ = 1 (GPU). Lower ρ pro-rated by nonzeros (est.).

#### Single UP solve (Gᵀw)

<!-- BEGIN io_roofline.py up -->
| graph | mode | in + out MB | chip ms | measured ms, min / median | model ms (est.) | I/O ÷ chip | k | ×GPU parity | vs GPU | GPU ms | note |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| chr21 | one product (link) | 1.601 + 9.120 | 0.066 (HW) | 1.429 / 1.612 (HW) | 1.536 (+7 %) | 20.6 (HW) | 21 | 9.4 | 8.9× | 12.8 (est.) |  |
| chr21 | one product, complete (pack + link + unpack) | 1.601 + 9.120 | 0.066 (HW) | 2.141 / 2.322 (HW) | 2.166 (+1 %) | 31.3 (HW) | 32 | 6.1 | 6.0× | 12.8 (est.) | pack 0.181 + unpack 0.449 (HW) |
| chr21 | 8 queued (per product) | 1.601 + 9.120 | 0.066 (HW) | 1.212 / 1.274 (HW) | 1.168-1.234 | 17.6 (est.) | 18 | 11 | 11× | 12.8 (est.) |  |
| chr1 | one product (link) | 1.601 + 38.762 | 0.176 (HW) | 5.188 / 5.446 (HW) | 4.984 (-4 %) | 28.5 (HW) | 29 | 8.6 | 8.3× | 43.2 (GPU) |  |
| chr1 | one product, complete (pack + link + unpack) | 1.601 + 38.762 | 0.176 (HW) | 7.167 / 7.627 (HW) | 6.607 (-8 %) | 39.7 (HW) | 40 | 6.2 | 6.0× | 43.2 (GPU) | pack 0.196 + unpack 1.427 (HW) |
| chr1 | 8 queued (per product) | 1.601 + 38.762 | 0.176 (HW) | 4.695 / 5.056 (HW) | 4.552-4.728 | 25.8 (est.) | 26 | 9.5 | 9.2× | 43.2 (GPU) |  |
| kgp1 | one product (link) | 0.027 + 15.961 | 0.069 (HW) | 2.220 / 2.386 (HW) | 2.132 (-4 %) | 31.1 (HW) | 32 | 6.2 | 6.0× | 13.3 (est.) |  |
| kgp1 | one product, complete (pack + link + unpack) | 0.027 + 15.961 | 0.069 (HW) | 3.176 / 3.288 (HW) | 2.942 (-7 %) | 45.0 (HW) | 45 | 4.3 | 4.2× | 13.3 (est.) | pack 0.063 + unpack 0.747 (HW) |
| kgp1 | 8 queued (per product) | 0.027 + 15.961 | 0.069 (HW) | 2.059 / 2.180 (HW) | 1.949-2.018 | 28.2 (est.) | 29 | 6.8 | 6.5× | 13.3 (est.) |  |
<!-- END io_roofline.py up -->

#### Stored-once operator (`--mirror`, G D Gᵀ in one launch)

<!-- BEGIN io_roofline.py op -->
| graph | mode | in + out MB | chip ms | measured ms, min / median | model ms (est.) | I/O ÷ chip | k | ×GPU parity | vs GPU | GPU ms | note |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| chr21 | complete (pack + link + unpack) | 1.601 + 1.601 | 0.131 (HW) | 1.240 / 1.269 (HW) | 1.154 (-7 %) | 8.43 (HW) | 9 | 19 | 17× | 20.7 (est.) | pack 0.246 + unpack 0.154 (HW) |
| chr21 | vectors in device layout | 1.601 + 1.601 | 0.131 (HW) | 0.768 / 0.801 (HW) | 0.754 (-2 %) | 4.84 (HW) | 5 | 33 | 27× | 20.7 (est.) |  |
| chr21 | 8 queued (per application) | 1.601 + 1.601 | 0.131 (HW) | 0.408 / 0.419 (HW) | 0.310-0.441 | 2.36 (est.) | 3 | 67 | 51× | 20.7 (est.) |  |
| chr21 | 16 per launch (per application) | 1.601 + 1.601 | 0.131 (HW) | 0.166 / 0.169 (HW) | 0.170 (+3 %) | 0.263 (HW) | 5 | 599 | 125× | 20.7 (est.) | launch split (itr1/8/16): 0.684 ms per launch + 0.124 ms per application |
| chr1 | complete (pack + link + unpack) | 1.601 + 1.601 | 0.375 (HW) | 1.477 / 1.562 (HW) | 1.403 (-5 %) | 2.94 (HW) | 3 | 64 | 47× | 70.1 (est.) | pack 0.248 + unpack 0.158 (HW) |
| chr1 | vectors in device layout | 1.601 + 1.601 | 0.375 (HW) | 1.016 / 1.044 (HW) | 0.997 (-2 %) | 1.71 (HW) | 2 | 109 | 69× | 70.1 (est.) |  |
| chr1 | 8 queued (per application) | 1.601 + 1.601 | 0.375 (HW) | 0.503 / 0.512 (HW) | 0.375-0.684 | 0.827 (est.) | 1 | 226 | 139× | 70.1 (est.) |  |
| chr1 | 16 per launch (per application) | 1.601 + 1.601 | 0.375 (HW) | not run | 0.414 | 0.104 (est.) | 2 | 1,802 | 170× | 70.1 (est.) |  |
| chr1_1M | complete (pack + link + unpack) | 4.005 + 4.005 | 0.496 (HW) | 2.627 / 2.770 (HW) | 2.547 (-3 %) | 4.30 (HW) | 5 | 50 | 40× | 106.1 (est.) | pack 0.525 + unpack 0.362 (HW) |
| chr1_1M | vectors in device layout | 4.005 + 4.005 | 0.496 (HW) | 1.690 / 1.728 (HW) | 1.660 (-2 %) | 2.41 (HW) | 3 | 89 | 63× | 106.1 (est.) |  |
| chr1_1M | 4 queued (per application) | 4.005 + 4.005 | 0.496 (HW) | 0.962 / 1.064 (HW) | 0.584-1.080 | 1.18 (est.) | 2 | 182 | 110× | 106.1 (est.) |  |
| chr1_1M | 16 per launch (per application) | 4.005 + 4.005 | 0.496 (HW) | not run | 0.569 | 0.147 (est.) | 3 | 1,459 | 187× | 106.1 (est.) |  |
<!-- END io_roofline.py op -->

The 16-per-launch row is `dld_iter` (`itr:16`). A fit over 1, 8 and 16 per launch gives 0.684 ms per launch +
0.124 ms per application. That puts the ridge at k = 5.5 (5.8 on the b16p build), close to I/O ÷ chip 4.84 of
the device-layout row.

#### Power and Lanczos steps (on the operator, many steps per launch)

Two kinds of measurement:
- The timing loop (`run_pca.py`) queues its launches and reads the history once at the end. Its per-step time is
  chip time plus a small tail. It shows the chip, not the link.
- A real 30-PC Lanczos run (last two rows) reads each launch's coefficients with a blocking call and checks
  convergence on the host before the next launch. It shows the link and the host.

The model columns charge one dependent read per launch of m steps: A1 + 4 · m · 755 · 4 B / R1. Here k is the number
of steps per launch that hides that read. The real-run rows use the run's own wafer cycles per step (chr21
`LANCZOS_WAFER` 126,499, basis 0..96; chr1 est., see the caveats).

<!-- BEGIN io_roofline.py pca -->
| graph | step, launches | chip ms per step | measured ms per step | (measured − chip) ÷ chip | model per launch ms (est.) | model per step ms (est.) | model I/O ÷ chip per step (est.) | k | ×GPU parity | vs GPU | GPU ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| chr21 | power step, 8 per launch | 0.149 (HW) | 0.150 (HW, timing loop) | 0.0086 (HW) | 0.273 | 0.183 | 0.23 | 2 | 608 | 138× | 20.7 (est.) |
| chr21 | Lanczos step, 8 per launch (basis 97..105) | 0.183 (HW) | 0.185 (HW, timing loop) | 0.013 (HW) | 0.273 | 0.217 | 0.19 | 2 | 608 | 112× | 20.7 (est.) |
| chr21 | Lanczos step, 32 per launch (basis 97..129) | 0.186 (HW) | 0.187 (HW, timing loop) | 0.0070 (HW) | 0.305 | 0.195 | 0.051 | 2 | 2,170 | 111× | 20.7 (est.) |
| chr1 | power step, 8 per launch | 0.391 (HW) | 0.393 (HW, timing loop) | 0.0053 (HW) | 0.273 | 0.425 | 0.087 | 1 | 2,057 | 178× | 70.1 (est.) |
| chr1 | power step, 1 per launch | 0.391 (HW) | 0.394 (HW, timing loop) | 0.0078 (HW) | 0.263 | 0.654 | 0.67 | 1 | 266 | 178× | 70.1 (est.) |
| chr1 | Lanczos step, 8 per launch (basis 97..105) | 0.425 (est.) | 0.427 (HW, timing loop) | 0.0050 (est.) | 0.273 | 0.459 | 0.080 | 1 | 2,057 | 164× | 70.1 (est.) |
| chr1 | Lanczos step, 32 per launch (basis 97..129) | 0.428 (est.) | 0.431 (HW, timing loop) | 0.0072 (est.) | 0.305 | 0.437 | 0.022 | 1 | 7,349 | 163× | 70.1 (est.) |
| chr21 | Lanczos, real 30-PC run, 32 per launch (basis 0..96; blocking read + host check per launch) | 0.169 (HW) | 0.239-0.272 (HW, real run) | 0.42-0.61 (HW) | 0.305 | 0.178 | 0.057 | 2 | 2,170 | 76-87× | 20.7 (est.) |
| chr1 | Lanczos, real 30-PC run, 32 per launch (basis 0..96; blocking read + host check per launch) | 0.411 (est.) | 0.481-0.504 (HW, real run) | 0.17-0.23 (est.) | 0.305 | 0.420 | 0.023 | 1 | 7,349 | 139-146× | 70.1 (est.) |
<!-- END io_roofline.py pca -->

The real runs take 0.06–0.09 ms per step more than the model (chr21: 0.239–0.272 against 0.178). That is
2–3 ms per launch of 32 steps. It is host work between launches, beyond the one dependent read the model charges
(inferred: not timed apart). It is outside this model and still leaves the step chip-bound.

#### Genotype SpMV (y = A x, ρ = 1 at 755 × 1170 PEs)

<!-- BEGIN io_roofline.py spmv -->
| graph | mode | in + out MB | chip ms | measured ms, min / median | model ms (est.) | I/O ÷ chip | k | ×GPU parity | vs GPU | GPU ms | note |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| rho=1 | as built (x copied to every PE row) | 7208.136 + 353.340 | 0.068 (HW) | 1021.280 (HW) | 852.1 (-17 %) | 15,122 (HW) | 15123 | 0.0054 | 0.0054× | 5.5 (GPU) | SDK 2.10 kernel; I/O-bound, measured on SDK 1.4.0 builds; blocking whole-grid calls |
| rho=1 | column propagation, 16 row bands | 5.859 + 0.468 | 0.068 (HW) | 1.160 / 1.190 (HW) | 1.042 (-10 %) | 16.2 (HW time, as-built chip) | 17 | 5.1 | 4.8× | 5.5 (GPU) | SDK 1.4.0 streaming kernel (I/O-bound; not rerun on 2.10), outside the fitted runs; its compute overlaps the x stream and was not timed apart, so chip = the as-built kernel's cycles (SDK 2.10) |
| rho=0.25 | column propagation (model) | 1.467 + 0.117 | 0.059 (HW) | not run | 0.500 | 7.40 (est.) | 8 | 0.79 | 0.69× | 0.3 (est.) |  |
| rho=0.5 | column propagation (model) | 2.933 + 0.234 | 0.062 (HW) | not run | 0.681 | 9.94 (est.) | 10 | 2.2 | 2.0× | 1.4 (est.) |  |
| rho=0.75 | column propagation (model) | 4.392 + 0.351 | 0.065 (HW) | not run | 0.861 | 12.3 (est.) | 13 | 3.9 | 3.6× | 3.1 (est.) |  |
| rho=0.9 | column propagation (model) | 5.277 + 0.421 | 0.066 (HW) | not run | 0.970 | 13.6 (est.) | 14 | 5.0 | 4.6× | 4.5 (est.) |  |
<!-- END io_roofline.py spmv -->

### Verdict per workload

<!-- BEGIN io_roofline.py summary -->
| workload | as the paper runs it | I/O ÷ chip, one product | k needed (one crossing) | k used | verdict |
|---|---|---:|---:|---:|---|
| single UP solve, chr21 | one product per crossing | 20.6 link only / 31.3 complete (HW) | 21 / 32 | 1 | link-bound 21× (31× complete): the fixed term A1 alone exceeds the solve; 8.9× / 6.0× GPU (est.) |
| single UP solve, chr1 | one product per crossing | 28.5 link only / 39.7 complete (HW) | 29 / 40 | 1 | link-bound 28× (40× complete): the fixed term A1 alone exceeds the solve; 8.3× / 6.0× GPU (GPU) |
| single UP solve, kgp1 | one product per crossing | 31.1 link only / 45.0 complete (HW) | 32 / 45 | 1 | link-bound 31× (45× complete): the fixed term A1 alone exceeds the solve; 6.0× / 4.2× GPU (est.) |
| stored-once operator, chr21 | device layout / per-launch | 4.8 (HW) | 5 | 16 per launch; Lanczos 32 (HW) | chip-bound at k ≥ 5 |
| stored-once operator, chr1 | device layout / per-launch | 1.7 (HW) | 2 | Lanczos 32 per launch (HW) | chip-bound at k ≥ 2 |
| stored-once operator, chr1_1M | device layout / per-launch | 2.4 (HW) | 3 | Lanczos 32 per launch (HW) | chip-bound at k ≥ 3 |
| power / Lanczos step, chr21 | 8-32 steps per launch; only the coefficients cross | 1.5-1.8 per launch (one dependent read, est.) | 2 | 8-32 | chip-bound: real Lanczos runs take 1.42-1.61× chip per step (HW; modeled link +0.06, the rest host work, inferred); power-step timing loop within 0.9 % of chip (HW) |
| power / Lanczos step, chr1 | 8-32 steps per launch; only the coefficients cross | 0.6-0.7 per launch (one dependent read, est.) | 1 | 8-32 | chip-bound: real Lanczos runs take 1.17-1.23× chip per step (est.; modeled link +0.02, the rest host work, inferred); power-step timing loop within 0.8 % of chip (HW) |
| genotype SpMV, rho = 1 | column propagation | 16.2 (HW time; chip of the as-built kernel) | 17 | 1 | link-bound 16×, still 4.8× 4 A100 (as built: 15,122×) |
<!-- END io_roofline.py summary -->

### Caveats

- **Clock.** 750 MHz is the paper's clock. The TSC measured 737 MHz, which makes chip times 1.8 % longer and the I/O ÷ chip
  ratios smaller: by about 1.8 % where the ratio is large, more where it is small (−8 % at 0.263).
- **GPU.** The GPU times are unverified (chr1) or pro-rated (est.). The verdicts against the ridge do not use them.
- **What the GPU timer covers.** Mikado is f64. Its kernel benchmark (`benchmark/examples/kernel/cusparse.py`, Mikado
  v0.2) excludes loading, and `--allow-residency` (on by default) keeps A in GPU memory; through `evaluate.py`,
  `--capture --native` (on by default) keeps the vectors on the GPU too. The GPU times include no transfers.
- **Job to job.** Times move ±10 % between jobs. The fit residual (7 % RMS) is mostly that.
- **SpMV.** Its I/O points are SDK 1.4.0 builds (I/O-bound: the kernel is < 0.1 % of the measured points; not rerun on SDK 2.10)
  with other transfer patterns: blocking whole-grid calls as built, and
  streaming from 16 row bands with column propagation. The ρ < 1 rows are
  model only.
- **chr1 Lanczos chip cycles are est.:** the chr1 power step + the chr21 Lanczos − power difference. The chr1 runs
  measured agree: 300,286 / 310,528 / 321,894 cycles at j = 8 / 64 / 120 (`c1_mirt`, est. 301,101 at j = 8) and
  309,211–309,365 per step over basis 0..96 (`c1_mir_std` `lzrun`, 0.412 ms; est. 0.411), `trsv/dld/twin/pca/pca_meas.csv`.
- **chr21 power step:** 111,536 cycles, the build of record. The bounds runs measured
  112,226 (+0.6 %).
- **SpMV column propagation:** its compute overlaps its x stream and was not timed apart, so its chip time is the
  as-built kernel's 50,648 cycles (SDK 2.10). Its I/O ÷ chip (16.2) is therefore approximate.
- **Cold start is not in these numbers** (table load + barrier + first solve, HW): chr21 0.357 s, chr1 0.856 s,
  1000 Genomes chr1 0.321 s. Against the GPU that pays off after 34, 24 and 32 complete UP solves. PCA pays one cold
  start for many applications.
- **One wafer.** The graph must fit on the wafer. Past one wafer the tables would stream every product, and the
  wafer loses.
