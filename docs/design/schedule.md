# The schedule: reduction, collapse, start and the lane model

After the placement (placement.md), what is left of a solve is (a) rows streamed through the
busiest PE of every PE row ("the floor"), (b) a fixed cost per round, (c) a start-up cost. This document is about
the host-side schedule the default tools build against those three, and the lane model that chooses it.

Theorem and proposition numbers refer to placement_proofs.md.

## 1. Where the time of a solve goes

### 1.1 Inside a fat round: the compute engine of the busiest PE is full

* **Streams share the compute engine** (opbench, 3 × 3 PEs, n = 1,024): 1.09 / 2.12 / 3.16 cycles per element for
  1 / 2 / 3 streams on one PE.
* **Who runs how many streams per row** (square kernel): a class PE that is neither a segment leader nor on the
  diagonal: 2 (its row chain, its column). A segment leader: 3 (two to join its segment with the leader chain, its
  column). The diagonal: 3 (two to join the halves, the multicast).

So in a fat round the time per row is set by the PEs with three streams, and the fixed part of a piece by what the
diagonal does between two pieces.

### 1.2 The start: the PEs do not start together

**What is measured (`run_dld_test.py` prints it from every run as `LAUNCH_STAGGER`).** Each PE's clock starts
at its own launch. Round 0 ends on PE (x, y) when the first piece of class x has arrived. A least-squares fit of
that time on the PE's coordinates, over all PEs, gives one slope per PE column and one per PE row.

**What the two slopes are.**
* *Per PE row, 1.67–2.14:* the launch climbs the PE rows from the last one at about router speed.
* *Per PE column, 5.07–5.54, is two things added:* the launch running along each PE row from west to east (a), and
  the row reduce's own transit (r): the first piece of class x leaves its root when the stream from the row's east
  end, which starts last, has travelled the 754 − x columns to the root, at about 2.07 + 12.1 / 27 = 2.5 cycles per
  column in the model.

So **the launch runs along a PE row at 2.1 to 2.9 cycles per PE column and up the rows at 2.2** (router speed in both
directions; the last PE starts about 3.5k cycles after the first), and **the reduce's round-0 transit is the rest of
the 5.1–5.5, 2.2 to 3.0 cycles per column** (the model's h_red is 2.52). The sum of the three is measured to 0.01;
the split to about ±0.4.

**What the launch does to a reported time.** Each PE's clock starts at its own launch and a lane waits for its east
end, so the reported time carries about a · (754 − x) for the class column x that finishes last. The transit part,
r · (754 − x), up to 2k, is real latency of round 0 and is in the solve whatever the launch does.

## 2. The model

### 2.1 The start in the model: launch stagger and round-0 transit (`sched_study.LAUNCH_STAGGER`)

Two terms, both from §1.2:

* **Launch.** PE (x, y) starts at a x + b (rows − 1 − y). A lane streams through all its PEs, so in round 0 it waits
  for its east end.
* **Round-0 transit.** In round 0 every PE of a lane starts its stream at its own launch, and the root has the
  piece when the stream of the end that started last has reached it: r cycles per PE column on the way (r = the
  reduce's transit, 2.07 + 12.1 / G). Later pieces ride a pipeline that is already full, and a dependency's own way
  along the row is already in its latency. This term is in the solve with or without a launch stagger.

      lane l is free from   b (rows − 1 − l) + max( a (columns − 1) + r (columns − 1 − x_l),  r x_l )
      reported time       = max over pieces of ( available − a · x(class of the piece) )

  (x_l: the PE column of lane l's root. The second line is the chip's "largest finish − own launch": the PEs that
  finish with a class sit in its PE column and started that much after the west edge.) `dld_place.py --stagger a,b`,
  `model_refit.py --stagger=a,b`; `0,0` is an aligned start, which keeps the transit.

The constants: (a, b) = (2.55, 2.15) (`sched_study.CS3_STAGGER`, the default of `lane_fit.py predict`) and r =
2.52, the model's own h_red, as the transit.

The row-only skew (`--skew 7.6`: lane l is free from 7.6 · (rows − 1 − l)) has nearly the same effect on a
host-launched lane as launch and transit together (7.6 per lane against about 1.9k + 4.7 per lane). **The placer's default is the row-only form** (`--skew 7.6`): valid for
host-launched solves on the square and the aux-column layouts; use
`--stagger 2.55,2.15` (or `0,0` for an aligned start) for anything else.

## 3. Fewer rows and fewer rounds: reduce the GRG further

The exact reduction (`grg_reduce.py --fill F`) removes a row that is neither a sample nor an output when that adds
at most F edges. The solve after it is the same solve (the outputs are exact); only intermediate sums disappear.
A row costs every PE of its PE row and of its PE column a stream element; an edge
costs one PE about 15 cycles. With 755 PEs on a line a row is worth on the order of a hundred edges, as long as the tables fit.

* **`dld_autofill.py`** runs the placer on every rung of a ladder and keeps the one the model puts lowest among
  those that fit the PE memory (a higher rung must be 2 % better).

**Collapsing the thin top (B = A^c + …) on top of the reduction** (`dld_collapse.py`: exact; the
block's entries are path counts, and `dld_autofill.py` takes only cuts whose block stays binary).

The optimum is where the edges added start to cost more than the round removed. `dld_autofill.py --collapse-max
0.05` does this search by itself (deepest cut within the edge budget first, then shallower while better) and
keeps a cut only if the model has it 3 % ahead. 

## 4. Fewer streams per row: auxiliary join columns

An optional kernel (`compile_dld.py --aux g`: `layout_aux.csl`, `pe_program_aux.csl`); the default build is the square kernel.

**The idea.** The floor is set by PEs that run three streams per row: two of them only because the PE joins two row
streams. A join costs two stream passes wherever it happens (an operation takes one fabric input), so it should
happen on a PE that has nothing else to stream. In the square every PE has a column. So make some PEs without one:
every (g + 1)-th PE column holds no class.

**Layout** (`trsv/dld/aux_geom.py`; W = 755, g = 28: 27 auxiliary columns, 728 classes, 755 × 728 PEs). On PE row y:

```
 aux      class PEs ............ aux       class PEs ... D ... class PEs      aux = R      class PEs ...     aux
 e_0  <---chain---  <---chain--- e_1  <----chain----  (skips D) <--chain---   e_r   ---chain--->  ---chain--> e_r+1
  |                               |                                             ^   |                           |
  +=========== L ================>+=================== L ======================>+   +<=========== L ===========+
                                                                                |
                                                             D <====== X =======+     D: + own part, local solve,
                                                                                         multicast down its column
```

* class PEs chain *away from* the join R into the auxiliary PE at the far end of their segment (one stream:
  out = mine + in), skipping the diagonal D, whose router passes the chain;
* an auxiliary PE sends (the auxiliary chain from further out) + (its segment) towards R, past the class PEs'
  routers: two streams, and it has no tables, no column, no packing;
* R, the auxiliary PE nearest the diagonal, sends (west) + (east) to D on a sixth color: two streams;
* D receives the piece, adds its own contributions (the nonzeros between rows of its class) and the homed b~ *after*
  the reduce, runs the local solve, multicasts, applies its own nonzeros: receive + multicast = two streams.

Nobody runs three streams, and nobody clears a piece buffer per piece (member sends clear their buffer as they
stream; R and the auxiliary PEs have no buffer; D's buffer is overwritten by the receive).

**Cost.** 27 of 755 PE columns hold no nonzeros: 3.6 % fewer classes, so 3.7 % more rows per class and 7.6 % more
nonzeros per class PE. A value's way to D: out to the far end of its segment (at most g store-and-forward hops, as
many as to a segment leader in the square), the auxiliary chain to R, R to D.

**Checks.**
* `aux_geom.py`: on every PE row, one route configuration per (PE, color), exactly one sender per receive
  queue, every class PE's row stream reaches R, R reaches D, the multicast reaches every class PE of its column.
  17 grid sizes and 755 × 728.
* `test_aux_host.py`: the CSL's role and route formulas, written out again line by line in Python, agree
  with `aux_geom` on every PE (755 × 728 included); `emulate_aux` (the kernel's float32 operation order on the
  plan's tables) matches the float64 reference, binary and valued.

## 5. The fixed cost of a round and of a solve

### 5.1 What a thin round costs, and why

A thin round is one dependency hop: a diagonal multicasts a small piece, some PE applies it, packs its row piece,
and the reduce carries the result to the next diagonal. Where the cycles go (event logs and the
simulator's cost of single operations):

| step | cycles |
|---|---:|
| diagonal: reduce done → multicast issued (local-solve call, issue) | 130 |
| receiver: "piece received" task, next receive issued, apply set up | 257 fixed |
| pack: scatter the slots (one `@map`), issue the send | 150–220 |
| the chain to the segment leader: 12.1 per PE, 13 PEs on average | 160 |
| leader and diagonal joins, tasks | 100–150 |

Every DSD operation that is started costs on the order of 100–200 cycles before its first element. A round has about five of them on
its critical path, so 800–900 cycles is what this data movement costs per hop; trimming single calls buys tens of
cycles, not hundreds. **Rounds have to be removed, not made cheaper:**

* **the reduction ladder** removes rounds (§3);
* **the collapse** of the thin top removes more for a few percent of edges (§3).

### 5.2 What a solve costs before it does anything

* **The launch stagger** (§1.2): 2.1 to 2.9 cycles per PE column to the east and 2.2 per PE row up; the last PE
  starts about 3.5k cycles after the first. It is in a reported time as about a · (754 − x) for the class column x
  that finishes last.
* **It belongs to the host launch, not to the solve.** A solve that is started on the fabric, as inside an on-chip
  pipeline (operator applications chained without the host), has no such stagger. `compile_dld.py --align AX,AY`
  measures that solve: PE (x, y) waits AX · (width − 1 − x) + AY · y cycles after its own launch, so all PEs
  start together, and the clock starts after the wait. The driver prints the time from the aligned start, the time
  from each PE's own launch, and the stagger that is left (`LAUNCH_STAGGER` again, which should be near zero).
  Aligning cannot shorten the time from the host's first launch.

* **Start-up work on every PE, about 1.5k cycles** in the square kernel: two row buffers and the accumulators are
  cleared, the piece counts summed, the role computed.
* **The start wave** (`compile_dld.py --go-start N`): the launch only arms the PEs (the start-up work above) and one corner sends a
  wavelet N cycles after its own launch, east along the last PE row and north up every PE column.
  It needs a spare color and queue (the square has one); with `--align` the wait
  counts from the wavelet's arrival.

## 6. Per lane and per round: the lane model

### 6.1 The instrument: the end of every round on the root of every class

The per-round table of a run follows one PE, the slowest. That is not enough to see where a model is wrong: the
slowest PE is not on the critical lane in every round. The driver prints, for each of the 755 classes, when its
root PE ended each round (`ROUNDS_ROOT` lines, 755 × rounds numbers per run).
`root_cmp.py` compares that field with the model class by class and round by round; `lane_fit.py` fits a model to it.

### 6.2 The lane model

    done(p) = max( ready(p) + c_L · rows + o_L ,                         the piece waited for an input (latency)
                   done(previous piece of the lane) + o_T + cycle(p) )   the lane was busy          (cycle time)
    cycle(p) = max( c_T · rows + c_app · A_lead(p) ,                     a segment leader or the diagonal
                    (c_T − 1.04) · rows + c_app · A_other(p) )           any other class PE of the lane
    total    = max over classes of  last piece multicast + its way to the far PE of the column + one apply

`ready(p)` is the one-rate model's (`sched_study.simulate`: multicast, distance, the apply of the binding input) + L0. The cycle time is the
compute of the lane's busiest PE (Theorem 16): its streams, three on a segment leader or the diagonal and two on every
other class PE (one stream less is 1.04 cycles per row, opbench), plus the apply cycles A of the column pieces that
arrive in the same round, shared over the lane's pieces by rows. The last line is the finish term: a solve ends
when the last PE has applied its last column piece, which is one column of router hops (up to 1.5k cycles) after
the root sent it.

The objective of a fit (`lane_fit.py fit`) is the per-lane, per-round residual,
so errors cannot cancel. `lane_fit.py` holds the constants
(§8.2), `lane_fit.py predict` scores a schedule, `dld_autofill.py` chooses rung, cut and window by it.

* The placer optimises with its own one-rate cost table; the lane model scores schedules, it does not make them.

## 7. Memory: what fills a PE

When the tables of a window cannot fit, the placer widens the window ("worst PE … nonzeros cannot fit 38,000 bytes: widening the window").

**The placer's budget of 38,000 bytes for tables and buffers is the real limit.**

### 7.1 Where the bytes go (every table is as large as its largest instance on any PE)

* **The buffers are the largest item on every genome** (two row pieces and two column pieces of 1,024 f32).
  They are "content outside the placement": no schedule changes them.
* **The tables follow the busiest PE, not the average.**

### 7.2 Memory and the window

Memory and speed ask for the same thing: fewer nonzeros on the busiest PE. That quantity is the table's size, and it
is the apply term of the lane's cycle time (Theorem 16, §6.2).

### 7.3 The slot position table in 16 bits (`--rp16 1`)

`red_pos` tells the pack where each accumulator slot sits in its row piece. A position is below CHUNK ≤ 1,024, so
with `--rp16 1` (square kernel; the default for the wafer) it is a u16 table, written by a 16-bit memcpy; the pack maps
over it as before. The pack is not on the per-nonzero path, so nothing gets slower.

## 8. The window and the lane model's constants

### 8.1 The window: chosen by the lane model

* A wide window spreads a column's nonzeros over more PEs, so the busiest PE holds fewer of them.
  That is the apply term of the lane model (§6.2), which the placer's one-rate model does not have: it
  sees the longer distances and the change in the rows per class, and on the dense matrices it cannot rank the
  windows (Proposition 17).
* **Tool:** `dld_autofill.py` asks the placer for windows 0.5, 1, 2 and 4, keeps every schedule
  (`dld_place.py --keep-windows`) and takes the one that fits at the full piece size and that the lane model puts lowest.

### 8.2 The lane model's constants (`lane_fit.py --build sdk210`, `CS3_SQUARE_210`, the default)

| | cycle time | latency | apply factor |
|---|---|---|---|
| **SDK 2.10 builds (`CS3_SQUARE_210`)** | **3.306 per row + 314 per piece** | 3.849 per row + 902 | **0.947** |
| the final (byte-offset) kernel (`--build sdk210bo`, `CS3_SQUARE_210_BO`) | 3.560 per row + 429 per piece | 3.587 per row + 911 | 0.519 |

Fitted on the per-lane fields of four SDK 2.10 runs (chr21 fill 8 at CHUNK 1,024 and 256, which separate per row
from per piece; chr1 fill 32 at windows 2 and 4), five constants, three starts, one optimum. `CS3_SQUARE_210_BO` is the
same fit on the byte-offset kernel; the predictions of the final kernel use it, and `dld_autofill.py` chooses with
`CS3_SQUARE_210`.

## 9. The defaults of `compile_dld.py` and `dld_autofill.py`

* `compile_dld.py` without speed flags builds the kernel of record (`COMBINE 1, AUTOZERO 1, COLBUF 2,
  PACKNZ 1`, `RP16 1` on the square kernel for the wafer); `test_dld_host.py` checks the resolution.
* `dld_autofill.py` chooses by the lane model with the constants of the compiler in use (`lane_fit.default_build`:
  SDK 2.10), tries the collapse, and asks for windows
  0.5, 1, 2, 4.
* Every rung
  within the margin of the lowest gets its collapse and the margin rule decides among them
  (`pick_with_collapse`).
