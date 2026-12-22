# DLD placement: where every row should sit (`trsv/dld/dld_place.py`)

## 0. Summary

* **What it is.** A host-only tool that reads a GRG adjacency (`.npz` + cutoffs, or a `.grg`) and gives every row its own
  class, instead of applying one stencil (tail, center, ...) to whole levels. The output is
  the `(pi, rnd)` file that `compile_dld.py --schedule` reads.
* **Is it general?** Its inputs are the matrix, the grid side and the kernel's cost constants; nothing is tuned to a
  genome (§5). Where
  placement cannot help (small grids, graphs without locality) it degrades to the default mapping, and the tool
  keeps tail unless the model puts the placement more than 8 % below it (15 % on grids below 128).
* **Is it provably optimal?** No, and no algorithm can be unless P = NP: minimizing the solve time over class maps
  is NP-hard (Theorem 1). What is proved: every step solves its own sub-problem exactly (legalization to within one class), and each run prints two
  certified lower bounds, so the distance to the optimum is bounded per input (§3).

## 1. Profile: where the time and the memory go

`trsv/dld/dld_profile.py` walks the model's critical path and splits the solve time into the kernel's cost terms. It also
breaks bytes per PE into components.

### Does the model miss anything a banded placement makes worse?

Two kernel costs sit outside the distance term (`pe_program.csl`):

* **Apply.** A PE applies a received column piece serially (`apply_chunk`, `@map`), while the next piece streams into
  the second buffer. A long apply holds the column back two pieces later. The model charges it on the critical
  dependency.
* **Pack.** Before each row reduce every PE scatters its slots of that piece (`pack_chunk`, `@map`). The model folds this
  into its fitted constants (L0 and o, and the lane rate for the per-row part).

## 2. The problem in its principal components

The kernel fixes the data movement:

* The finished value of row j is broadcast down PE column π(j).
* Nonzero N[i, j] sits on PE (π(j), π(i)), where that column crosses PE row π(i).
* Row i is reduced along PE row π(i) to the diagonal PE (π(i), π(i)).

So the only freedom is the class π(i) of each row (and its round). Nonzeros cannot be placed independently: their PE
follows from the two classes. In the model every edge j → i then costs

    fixed L0  +  4.59 × |π(i) − π(j)|  +  c_map × (nonzeros of j's piece on PE (π(j), π(i)))

and a piece waits for the latest of these over all its rows. On top come the per-class terms: c_lane cycles per row
streamed in a piece, o per piece, pieces of one class one after another.
Default constants (`sched_study.PLACER_CONSTS`): L0 70.0, c_map 18.08, c_lane 4.31 per row, o 625.5; c_dist 4.59 at S = 755;
fitted with the start term (`--skew` 7.6: lane l is free from 7.6 × (rows − 1 − l)).

The components the wafer charges for:

1. **Distance** between the classes of an edge's two ends.
2. **Serial apply**: nonzeros of one column piece on one PE.
3. **Streaming**: rows per (class, round), and pieces per class in order.
4. **Rounds**: a fixed cost per dependency hop.
5. **Memory**: the worst PE's nonzeros and slots, since every PE allocates the maxima.

Which edges matter: a row of level l waits for level l − 1. An edge from level a to level b > a + 1 has the whole
duration of rounds a + 1 … b − 1 as slack. So edges between consecutive levels ("critical" edges)
must be short, and every other internal edge gets a distance budget = 0.8 × its slack / 4.59 classes (`--slack`). Sample rows
are available at t = 0.

Placement is therefore: put the two ends of every critical edge close together on the line of classes, but spread
over a window (the apply is serial per PE), with every class holding the same share of every level (streaming) and
bounded nonzeros per PE (memory).

## 3. What is proved, and what cannot be

Full statements and proofs, including the hardness reduction with every case: `placement_proofs.md`. This
section is the summary.

Notation: G = (V, E) the row DAG with levels, S classes, π a class map, r_π its minimal legal rounds, T(π) the
event-model solve time. The checks named below are in `trsv/dld/test_place_host.py` (exhaustive on small instances).
Theorem numbers here are this section's own: in `placement_proofs.md`, 2a–2d are Theorems 2–5, 3a and 3b are Theorems 6
and 7, and 3c follows from Theorem 5.

**Theorem 1 (hardness).** With the model constants part of the input, computing min over π of T(π) is NP-hard.

*Proof.* From graph bandwidth: for a connected graph H = (U, F) with n vertices, B(H) = min over bijections
f: U → {0, …, n − 1} of max over {u, v} ∈ F of |f(u) − f(v)|. Approximating B within any constant factor is NP-hard
(Unger, FOCS 1998). Build a DLD instance with S = n and 2n rows: a source row u⁰ and a level-1 row u¹ per vertex, with
edges u⁰ → u¹ and, for every {u, v} ∈ F, u⁰ → v¹ and v⁰ → u¹. Take c_map = c_loc = 0, CHUNK ≥ 2 and
c_lane + c_out > c_dist · n.

1. If two rows of one level share a class, they share a piece, which streams one row longer. That costs more than
   c_dist · n, the largest distance any placement can save. So in an optimal π each class holds exactly one source
   and one level-1 row, and every u¹ is in round 1 (it reads a neighbour's source in another class).
2. For such π, with f(u) = π(u⁰) and g(u) = π(u¹): T(π) = A + c_dist · M(f, g), A constant, M the longest edge.
3. B/2 ≤ min M ≤ B: taking g = f gives M ≤ B; and |f(u) − f(v)| ≤ |f(u) − g(u)| + |g(u) − f(v)| ≤ 2M.

So an optimal π gives a 2-approximation of the bandwidth. ∎

*Consequence.* No polynomial-time placement algorithm can be proved optimal for all inputs unless P = NP. This is a
property of the problem, not of this tool. What can be proved is below.

**Theorem 2 (every step is optimal for its sub-problem).**

* **(a) Rounds.** For a fixed π, r_π(i) = max over inputs j of r_π(j) + [π(j) ≠ π(i)] is the pointwise smallest
  legal schedule. *Proof:* induction over a topological order; any legal r' satisfies the same inequalities. ∎
  (Check 4.)
* **(b) One row.** With its neighbours fixed at classes x_e with budgets s_e, the row's worst violation
  φ(x) = max over e of (|x − x_e| − s_e) equals max(x − hi, lo − x) with lo = max(x_e − s_e), hi = min(x_e + s_e). It is
  ≤ 0 exactly on [lo, hi] when lo ≤ hi, and otherwise minimized at (lo + hi)/2. The sweep moves the row to the
  nearest point of [lo, hi], or to the midpoint. ∎
* **(c) Legalization.** Given targets t_1 ≤ … ≤ t_n and at most cap rows per class, `legalize()` returns an
  assignment whose largest displacement is within 1 class of the minimum over all feasible assignments.
  *Proof.* Let R be the feasible assignment with every row at or right of its target and pushed right as little as
  possible (R_i = max(t_i, R_{i−cap} + 1)), Lp its mirror image, d_R = max(R_i − t_i), d_L = max(t_i − Lp_i).
  Both satisfy c_i ≥ c_{i−cap} + 1, and so does ⌊(R + Lp)/2⌋, whose displacement lies in [−d_L/2 − 1, d_R/2].
  Lower bound: let i attain d_R. Unrolling the recurrence gives j = i − m·cap with R_i = t_j + m, so
  t_i − t_j = m − d_R. The m·cap + 1 rows j … i need at least m + 1 classes, so two of them end at least m classes
  apart while their targets are at most m − d_R apart: one is displaced by at least d_R/2. The same holds for d_L. ∎
  (Check 1: 400 instances against brute force.)
* **(d) Spread.** Let a column piece put E nonzeros on consumer rows in other classes. Any placement has a consumer
  PE with c_dist · distance + c_map · nonzeros ≥ √(c_dist · c_map · E) − c_dist. Spreading uniformly over the
  w = √(c_map · E / (2 c_dist)) nearest classes on each side attains √2 times that.
  *Proof.* If every consumer PE costs at most τ, a PE at distance d holds at most (τ − c_dist d)/c_map nonzeros, two
  PEs per distance, so E ≤ τ²/(c_dist · c_map) + τ/c_map. The uniform window costs c_dist w + c_map E/(2w). ∎
  (Check 3.) The tool tries window scales 0.5 and 1 around this and lets the model pick.

**Theorem 3 (certificates printed with every run).**

* **(a) Work bound.** For every class map and every legal schedule, T ≥ (c_lane · K + o · ⌈K / CHUNK⌉) / S: a
  class streams its pieces one after another, and some class holds at least K/S rows. (Check 5.)
  The bound the tool prints also adds the staggered start (`placement_proofs.md`, Theorem 6').
* **(b) Edge-length bound.** If a class map puts at most cap_l rows of level l in one class, its longest critical
  edge is at least max over rows v, radii k, levels l of (n_l(v, k)/cap_l − 1)/(2k), where n_l(v, k) counts the rows of
  level l within k critical edges of v. *Proof:* if every critical edge is at most D classes long, those rows lie
  within kD classes of v, i.e. in at most 2kD + 1 classes. ∎ (Check 2: never above the exhaustive optimum on 60
  random layered DAGs.)
* **(c) Per-piece hop inequality.** For every producer piece, its worst hop H is at least the floor F of Theorem 2d
  for that piece's nonzeros, under every class map (Check 5). The tool prints, per consumer round, the median and
  90th percentile of H / F.

**A design rule, not a theorem.** The tool replaces tail only if the model puts another reference more than 8 %
below tail, or the placement more than 8 % below (15 % on grids below 128); otherwise it writes tail. This protects against model error; it
is not a guarantee about the chip.

**Headroom estimates (not bounds).** Two printed numbers are estimates of what is left, not proofs:
* the solve time with distance and apply zeroed on the same schedule;
* the per-round median of H against the median of F.
  The critical path need not pass through median hops, and another placement forms other
  pieces, so this is an indication only.

**What is not proved.** Global optimality of T, by Theorem 1. The steps of Theorem 2 are combined by coordinate
descent, which stops at a point no single step improves.

## 4. The algorithm

All steps are vectorized.

1. **Critical graph.** Internal edges between consecutive levels; internal edges up to 3 levels apart get a distance
   budget from the expected round durations.
2. **Order.** Reverse Cuthill–McKee on the critical graph, the standard bandwidth heuristic: one position per row.
3. **Base class.** Each level is mapped to the classes by rank along that order, so every class gets the same number
   of rows of every level.
4. **Sweeps.** Level by level, up then down: each row moves to the best class for its own edges (Theorem 2b), then
   the level is legalized (Theorem 2c). Rows are legalized in four in-degree tiers, so heavy rows are spread evenly
   too. Sweeps stop when the mean critical-edge length improves by less than 1 % twice.
5. **Spread.** Each row is shifted by an offset inside the window of Theorem 2d, the offsets dealt round-robin
   within each (level, base class), so the rows per (class, level) stay near the mean. No critical edge stays inside
   one class (a collision is re-drawn), so rounds equal levels and nothing is solved locally.
   If the window is as wide as the grid, the level is dealt round-robin per in-degree tier, like the default mapping.
6. **Fill.** Rows without constrained edges fill every class to the same count per level, dealt by proportional
   interleaving (`deal()`: consecutive rows go to different classes, `placement_proofs.md` Theorem 9). Sample rows stay cyclic.
7. **Choose, with memory in the search.** The model evaluates window scales 0.5 and 1. If the worst
   PE does not fit the budget, the window is doubled until it does (the limit, a window as wide as the grid, is the default mapping,
   which fits whenever tail does). Each candidate also gets the largest piece size (CHUNK, CHUNK/2, CHUNK/4) at
   which it fits, since smaller pieces free buffer bytes for tables, and is timed at that size. Once a window fits
   at the full piece size, the next wider one is tried, and the search stops when it is not faster.
   The design rule of §3 decides what is written; the file carries the piece size to compile with.
   Under `dld_autofill.py` the windows are 0.5, 1, 2 and 4, and the one that fits at the full piece size with the lowest
   lane-model time (`lane_fit.py`, schedule.md) replaces the placer's choice, also a reference schedule.

## 5. Generality

* **No matrix-specific constants.** Distance cost comes from the grid, the other costs from the kernel
  (`kernel_costs()`); windows, budgets and capacities are computed from the input's own edge counts and level sizes.
* **Memory is part of the search** (§4, step 7): the worst PE's tables and buffers must fit `--budget` (38,000 bytes).

## 6. How to run

```bash
cd trsv/dld
python3 dld_place.py --file A.npz --cutoffs c.npy --out sched.npz          # or --grg x.grg [--fill 8]
python3 dld_autofill.py --base <prefix>_red --out sched.npz               # the default: rung, collapse cut and window
python3 compile_dld.py --S 755 --file A.npz --cutoffs c.npy --schedule sched.npz --outputs o.npy --b-sources \
    --combine 1 --autozero 1 --colbuf 2
python3 dld_profile.py --file A.npz --cutoffs c.npy --scheds tail,center:256:128:32 --schedule sched.npz
python3 dld_collapse.py --file A.npz --cutoffs c.npy --study               # fill of the top-level collapse
python3 test_place_host.py                                                  # the formal claims, by exhaustion
```

`dld_autoplan.py` accepts `place:LAM` as a candidate. It is not in its default list.
