# Latency lower bounds for the solve, the power step and the Lanczos step

Tool: `trsv/dld/bound_study.py` (host test `test_bound_host.py`). Logs: kernel
`--prof` (whole grid, every stage), `trsv/dld/prof_cp.py`.

Two lower bounds of a launch's cycles:
- **P, our placement**: no run of *this schedule* (class map π, rounds, CHUNK) on this kernel is faster.
- **U, all placements**: no class map, round assignment or CHUNK is faster, on this kernel, this reduced system and
  the square S × S layout, S = 755.

## 1. What is bounded

The reduced system `N` (K rows, nnz edges, unit lower triangular) is solved on an S × S grid. A class map π sends
every row to a class 0..S−1. PE (x, y) (x = PE column, y = PE row) holds the nonzeros `N[i, j]` with π(j) = x and
π(i) = y; class c's rows are solved on the diagonal PE (c, c). A *piece* is the rows of one class in one round, cut
at CHUNK rows; a piece of L rows costs, in this order:

| step | where | what moves or runs |
|---|---|---|
| pack | every PE (u, c) of PE row c | main thread: its slots of the piece into an L-word buffer |
| row reduce | PE row c, from both ends to (c, c) | a stream of L words; every PE adds its buffer with one DSD op (a segment leader, every G = 27 PEs, and the diagonal: two ops) |
| local solve | (c, c) | main thread |
| multicast | (c, c) down PE column c, both ways | a stream of L words; every PE (c, j) receives it with one DSD op |
| apply | every PE (c, j) | main thread: `@map` over its nonzeros of the piece (scatter-add into slots of PE row j) |

So the value of row j reaches row i (an edge j → i) over **2 |π(i) − π(j)| PEs**: |Δπ| down PE column π(j) to the PE
that holds the nonzero, and |Δπ| along PE row π(i) to its diagonal. That is the mesh travel distance of an edge: the
Manhattan distance between the two diagonals. The operator stored once runs
DOWN on the same tables with rows and columns exchanged (reduce along the PE column, multicast along the PE row),
each PE when its own UP half is done. An all-reduce (the scalars of a power or Lanczos step) is two passes; a pass is
a one-piece solve of B words on the UP routes (power step: B = nf + 4; a Lanczos step has two all-reduces, the first
with B = min(j, 2) + 4, the second with B = j + 4).

**What the drivers measure, and the start.** A launch's cycles are the largest (end − own start) over the PEs, each
on that PE's clock. `--align AX,AY` makes PE (x, y) wait (AX (S − 1 − x) + AY y) cycles after its launch (the launch
reaches the PEs as a wave), re-reading its clock about every 30 cycles, so that the PEs start together. A PE whose
launch handler takes longer than its wait starts when the handler ends. The handler zeroes the PE's buffers.
So the grid's top-right corner (x large, y small) starts up to (handler − wait) cycles after the others.

The bounds are derived for a common start. With the real starts:

- **They hold as they are for the span from the first start to the last end, T_wall.** A later start of a PE only
  delays events: every recurrence takes maxima and adds constants, so it is monotone in each PE's start (host
  test). And measured ≤ T_wall ≤ measured + D, D = latest − earliest start.
- **On every PE's own clock**, which is what the measured cycles are, a PE's end is at least (its floor − how late
  it started). With D ≥ latest − earliest start: **measured ≥ P3 − D**. P2 and the diagonal's op-words in U are one
  PE's own work after its own start and need no correction; a pass's travel in U is a path and takes D off.
  `bound_study.py --start ALIGN,ALIGNX,T,D` gives it (the `ANY START` line): D below P3 for
  a launch and D per launch for a run.
- If the wait made up for the launch wave exactly, a waiting PE would start within the poll's 30 cycles of the
  first and only the corner would be late; the bound would be max over PEs of (floor − max(0, handler − wait) − 30)
  (the tool's `WAIT FORMULA` line). That is not assumed: the launch wave's rate need not equal the wait's, which
  leaves a tilt across the PEs that wait.
- Every logged event of every PE is at or after its common-start floor on the PE's own clock; an event that
  passes there passes on a common clock too (a late PE's clock reads less).

### Constants

A bound uses only floors: values no run can beat. They are of three kinds, and P uses all three:

| | meaning | physical | floor (`--calibrate` on the logged chr21 and chr1 builds) | kind |
|---|---|---|---|---|
| h | cycles per PE a wavelet passes | 1 | 1 | physics: one PE per cycle at best. The logs' travel rate is 1.8–2.1 per PE at the median (the hop's 2.07), 1.5–1.9 at the 1st percentile; the starts' own spread can produce that, so the logs neither certify 2.07 as a floor nor show a faster hop |
| w | cycles per word on a link | 1 | 1 | physics: one wavelet per cycle per color |
| e | cycles per word of a DSD op on its PE | 1 | 1 | timed alone: a PE moves one op-word per cycle whatever the number of ops in flight (opbench); no op in the logs is shorter than (words − 1) |
| a, p | UP: apply per nonzero, pack per slot | 1 | 17.0 (chr1: 16.9), 7.0 | timed alone (opbench: 17.000, 7.000); the logs' lower envelopes are 17.07–17.19 and 7.17–7.22 and are capped at these |
| g, u | DOWN: gather per nonzero, unpack per slot | 1 | 16.1, 8.6 (chr1: 16.1, 8.7) | from the logs: lower envelope of every interval, less 5 % (not timed alone; UP's envelopes sit 1.1 % and 3.2 % above the isolated costs) |
| pk0, is0, lc0, bc0, ap0, rt0 | what a task costs before its loop | 0 | solve builds: 44, 57, 41, 16, 71, 0 (chr1: 61); stored once, chr21: UP 70, 69, 59, 28, 111, 0; DOWN 83, 69, 45, 28, 114, 0; chr1: UP 66, 71, 61, 31, 109, 78; DOWN 79, 71, 49, 31, 112, 85 | from the logs: shortest interval between the two events, less (the log entries between them) × (one `ev()`, the log's 99th percentile: 36–37 cycles; 44 in chr1's stored-once logs), less 5 |
| pass pack / take | a pass's two tasks, by its words B | B | chr21: 6: 494 / 299; 12: 638 / 493; 34: 1,166 / 1,195; 68: 1,982 / 2,285; 124: 3,326 / 4,077; chr1 (windowed logs): 487 / 298; 631 / 490; 1,159 / 1,194; 1,975 / 2,282; 3,319 / 4,074 | from the logs: the same rule, over all 570,025 PEs of the pass (pack ≈ 350 + 24 B, take ≈ 107 + 32 B) |
| loc | local solve per edge inside a piece | 1 | 1 | not measured: the logged builds' schedules have 0 (chr21) and 6 (chr1) such edges |

"From the logs" means the smallest value the logged build showed in any interval, with the log's own cost taken
out; every event of every log is then checked against the model built from them. Three sets are computed:
*physical* (every constant 1, nothing fixed), *timed alone* (physics, e, a, p; DOWN's loops at 1, nothing fixed, no
pass costs) and the full set.

Fixed floors are per build: the stored-once kernel's tasks are longer. The values in the table are those of the
logged builds of the bounds study, before the byte-offset `@map`; the same calibration on the final kernel's logs is
`trsv/dld/twin/frozen/bo_floors.json` (UP: a 14.9, p 6.0; pk0 41, is0 46, lc0 40, bc0 19, ap0 71, rt0 0).

The main thread (tasks: pack, apply, local solve) and the stream ops of a PE are **two resources**. A `@map` and
stream ops on one PE overlap in time (each slows the other by 10–60 %, opbench), so their work is never added.

## 2. Our placement

**P1, path (depth × mesh travel).** Let f(i) be the instant row i's value exists on its diagonal. For an edge j → i,
the value of j has to pass 2 |Δπ| PEs and be applied once: f(i) ≥ f(j) + 2 h |π(i) − π(j)| + a (inside a class:
min(a, loc)). So T ≥ the longest path of the DAG with these edge weights.
For the operator, the DOWN path starts from each row's UP
path.

**P2, the busiest PE.** Two bounds per PE, the larger counts:
- *op-words*: PE (x, y) moves nops(x, y) · R_y words of row reduces and R_x words of multicasts it receives
  (R_c = rows of class c; the diagonal: (nops + 1) · R_c), one per cycle.
- *main thread*: its tasks run one at a time: a · (its nonzeros) + p · (its slots) + ap0 per apply + pk0 per pack
  (diagonal: + lc0 + rt0 per piece); a pass adds its pack and its take.

**P3, the kernel's event graph.** Every wait in `pe_program.csl` is a precedence with a floor latency; the earliest
times that satisfy all of them are a lower bound for every event of every run (induction over the events). For piece
p of class c (L rows), PE u of its row, PE j of its column (`prev` = the class's piece before):

```
ready[p,u]     ≥ release[u,c]                       the stage before is done on this PE
               ≥ apply_end[need[p,u], (u,c)]         the pack waits for the last piece it needs from class u
               ≥ pack_end[prev,u]                    packs in order
               ≥ done[prev prev,u]                   two row buffers
pack_end[p,u]  = ready + pk0 + p·slots[p,u]
issue[p,u]     ≥ pack_end + is0,  ≥ done[prev,u]     one reduce op (pair) at a time
done[p,u]      = issue + (nops(u,c)·L − 1)·e         (diagonal: its apply end; its next issue waits for it)
red[p]         ≥ max_u(issue[p,u] + h·|u − c|) + (L − 1)·w,  ≥ issue[p,c] + (nops·L − 1)·e
loc[p]         = red + lc0 + loc·edges
bc[p]          ≥ loc + bc0,  ≥ bcd[prev]             one multicast at a time;  bcd = bc + (L − 1)·w
col[p,j]       ≥ bc + h·|j − c| + (L − 1)·w          the receive is done
               ≥ col[prev,j] + (L − 1)·w,  ≥ apply_end[prev,j]      issued by the task of the piece before
apply_end[p,j] = col + ap0 + a·nnz[p,j]              (diagonal: loc + rt0 + a·nnz)
end[x,y]       = max(release, last done, last apply_end; diagonal: last bcd)
```

Left out, so P3 stays a lower bound: one task at a time per PE (a task waits for
the main thread; a task switch is 38–41 cycles), the sharing of a PE's op-words between its reduce, its receive and
its multicast, the slowdown of streams through a PE that runs a `@map`, one stream per link, the hop's 2.07 cycles
against the floor 1. `test_bound_host.py` checks the vectorized recurrences against a scalar event-by-event run
(equal), and that adding the PE's serial task order only moves events later.

P = max(P1, P2, P3, U). P1 ≤ P3 by construction (P3 holds P1's edges).

## 3. All placements

For every class map (and every assignment of rounds and every CHUNK), on this kernel and grid:

- **U_diag, the fullest diagonal.** The diagonal of class c moves 3 R_c op-words (two reduce ops, the multicast;
  2 R_c on the two edge classes). The rows are in S classes, so max(3 R_c interior, 2 R_c edge) ≥ 3K / (S + 1):
  **T ≥ 3 e K / (S + 1)** per solve half.
- **U_stream, U_main (means).** Every row of class c costs Σ_u nops(u, c) + S op-words over the grid, at least 1,537
  for any c; every edge costs one cycle of the main thread at least: T ≥ e · 1,537 · K / S² and T ≥ nnz / S² (the
  busiest PE does at least the mean; two resources, not added).
- **U_depth.** The longest chain, min(a, loc) per edge (a placement may put a chain inside one class).
- **U_dist, depth × travel for any π.** By U_diag's argument with 2 in place of 3, a class holds at most T / (2e)
  rows. A row with A ancestors therefore has one at least (2eA/T − 1)/2 classes away, and that value travels 2h per
  class: T ≥ h (2eA/T − 1), so T ≥ (−h + √(h² + 8 e A h)) / 2. A = the largest cone found.

U = max of these.

Scope. U holds for all class maps on *this reduced matrix* (the rung: U_diag moves with its K) and *this kernel*
(routes, roles, one piece at a time per lane, three op-words per row on a diagonal) on the square layout. It is not a
bound for other algorithms, and the auxiliary-row layout needs its own nops and diagonal count. The part of U that
holds for any machine that applies one update per cycle per PE is nnz / S² and
the chain. The smallest P1 over all π is a linear-arrangement problem; U_dist is its simple relaxation.

## 4. Operator stored once, power step, Lanczos step, a run

A launch is a sequence of stages on every PE; a PE starts a stage when it has ended the one before (`release`).

| launch | stages |
|---|---|
| solve | UP |
| operator stored once (`dld_solve`, `--mirror`) | UP, DOWN |
| power step (`dld_pca(1, nf)`) | UP, DOWN, pass 1, pass 2 (B = nf + 4) |
| Lanczos step (`dld_lanczos(1, j)`) | UP, DOWN, pass A1, A2 (B = min(j, 2) + 4), pass B1, B2 (B = j + 4) |

- **P3** composes the stages on every PE: each stage's `release` is the end of the stage before on that PE. DOWN is
  the same recurrence with rows and columns exchanged, pieces in reverse order, `need` = the first piece of the other
  class that takes a nonzero from this one, and the gather / unpack constants (g, u). A pass is the recurrence with
  one piece of B words per class and no nonzeros; its pack and its take cost what the logs of that B show at least.
  The bound is the composite path against the launch's total; stage sums are not used (the stages overlap across
  PEs).
- **P2** adds a PE's op-words, and its main-thread work, over the stages.
- **U**: U_diag, U_stream, U_main count both halves (the same class map serves both: the graph is stored once).
  An all-reduce carries a value of the PE that ends its solve last, (a, b), to every PE: on the solve's routes,
  (a, b) → (b, b) → (b, c) → (c, c) → (c, d), |a − b| + 2|c − b| + |d − c| PEs; with c at the end of the grid farther
  from b and d at the other end that is at least 2 (S − 1), whatever (a, b). On that path each pass adds its pack,
  the B − 1 later words of its reduce and of its multicast, and its take; the passes do not depend on π. So
  **U = U_solve + (all-reduces) · 2 (S − 1) h + Σ_passes (2 (B − 1) w + pack(B) + take(B))**. For any reduce on a
  mesh whose data spans the grid the travel term is (S − 1) h per all-reduce.
- The bounds of a power or Lanczos step are **per step**, for a single-step launch from the aligned start.
  **A run** chains the steps on every PE. The recurrences only take maxima and add constants, so
  with m_j = the earliest PE's end of step j begun at 0 and T_j = the last PE's: a launch of the steps j₀..j₁ takes
  at least m_j₀ + … + m_(j₁−1) + T_j₁ (`bound_study.py --run lz:0-95:32`; pass floors for a B no log has: the line
  between the two nearest, `--pass-interp`). For all placements the fullest diagonal's op-words add up: steps ·
  2 · 3 e K / (S + 1).

## 5. The logs

Kernel log (`--prof N`): every PE stores (event, piece, TSC) for 14 events of a piece (pack start / end, reduce op
issue / done per stage, local solve end, multicast issue / done, receive issue / done, apply end, root apply end,
task end) and
a phase marker (event 14) at every stage's begin, so a DOWN half, a pass or a projection can be cut
out of a step; `--prof-words 1` packs an entry into one word; `prof_window` logs a step in windows of N entries (one
launch per window) when a PE makes more events than its memory holds. `run_pca.py --prof-steps op,pca:30,lz:8,...`
launches single steps from the aligned start: on the build without the log for the cycles, on the logged build for
the whole grid's log of each step.

A windowed log is several launches put together by entry number, and two launches of a step do not order every PE's
events alike: at a window's edge an event can be stored twice or not at all.
Intervals with their two events in different windows are left out of the constants.

Caveats.
- Constants are floors of this kernel build on this machine, read from the logged build. The logged build is slower
  than its twin; every interval used has the log's own calls taken
  out.
- Every check is on the PE's own clock, from its own start (§1, the start).
- The auxiliary-row layout is not covered: the model and the log reader are
  for the square kernel.

## 6. Reproduce

```bash
cd trsv/dld && python3 test_bound_host.py                        # the model against a scalar event run (host)
# logged build + twin (CS-3): compile_dld.py ... --align 2.55,2.14 [--prof N --prof-words 1]
#   single solve: run_dld_test.py --barrier --prof-cp --prof-save          -> prof_events.npz
#   stored once + PCA: run_pca.py ... --prof-steps op,pca:30,lz:8,lz:64,lz:120  -> PROFSTEP lines, prof_<kind>_<n>.npz
python3 bound_study.py --file <A.npz> --cutoffs <cutoffs.npy> --schedule <build>/schedule.npz --chunk <CHUNK> \
    --modes mirror,pca:30,lz:64 --measured mirror=<cycles>,pca:30=<cycles>,lz:64=<cycles> \
    --log mirror=<build>/prof_op_0.npz,pca:30=<build>/prof_pca_30.npz,lz:64=<build>/prof_lz_64.npz --calibrate \
    --floors cs3,isolated,cs3:h=2.07,physical [--run lz:0-95:32=<cycles of the run's step launches> --pass-interp] \
    [--start <ALIGN>,<ALIGNX>,<handler cycles>,<D>]    # the build's two align parameters; the handler from the log's markers
CSLC=... CS_PYTHON=... bash sim_prof.sh                          # the log, markers, compact format, windows (simulator)
```
