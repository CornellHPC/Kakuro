# General SpTRSV on WSE-3: diagonal-rooted 2D line dataflow ("DLD")

## 0. Summary

* **Premise.** On WSE-3 a color route has one injector (one `rx` per color per
  PE, no CE-inject). Hence the only cheap communication primitives are
  (a) **multicast along a line from one root** (router-only,
  1 wavelet/cycle) and (b) **reduce along a line into one root** (CE hop,
  1 wavelet/cycle once filled). Anything else is a software
  relay. A general solver must therefore be
  built *only* from lines; the irregularity of the matrix has to be absorbed
  inside PEs and in the *choice of which row/column goes to which line*.
* **Lemma (§1).** If every column `j` is confined to one PE column and every
  row `i` to one PE row (so that "deliver `x_j` to the holders of column
  `j`" is a column multicast and "sum the partials of row `i`" is a row
  reduce), and each line has a single root, then the row map and the column
  map must coincide: `L_ij → PE(π(j), π(i))`, `x_i` produced on the diagonal
  `(π(i), π(i))`. **The entire
  design freedom of a line-only solver is the class map `π` and the order in
  which chunks are fired.**
* **Algorithm (§2).** Unit-diagonal prescaling (`N = −D⁻¹(L − D)`) so the reduced
  row sum is `x` itself; **rounds** instead of levels
  — `r(i) = max_j (r(j) + [π(j) ≠ π(i)])`, so intra-class dependencies are
  free and solved locally on the diagonal PE at memory speed; chunk `(class,
  round)` fires when its external inputs are in (counts known statically);
  two-phase row reduce; pipelined pieces; column
  multicast; `b` and `y` homed on the
  grid.

## 1. The layout lemma

Let `C(j)` be the PE column holding column `j` and `R(i)` the PE row holding
row `i`, so `L_ij` sits at `PE(C(j), R(i))`. Row `i`'s partials are summed by
a reduce along PE row `R(i)` into a root; the root must then multicast `x_i`
along PE column `C(i)`, so the root is `PE(C(i), R(i))`. A multicast color on
PE column `c` has one root; all `x_i` with `C(i) = c` are injected there, so
`R(i)` is the same for every `i` in column class `c`: `R = ρ∘C` for a
bijection `ρ`, i.e. after relabelling **`R = C = π`** and the root is the
diagonal.

So every line-only solver is: pick `π: rows → {0..S−1}`; nonzero `L_ij` on
`PE(π(j), π(i))`; `x_i` born on `(π(i), π(i))`; traffic = column multicasts
rooted at diagonals + row reduces into diagonals. Properties that come free:

* **Hubs are split by construction.** A row with 40k inputs is spread over
  755 PEs of its PE row (53 each); a value with 990 consumers reaches 755 PEs
  of its column by one multicast.
* **Balance has two constraints:** rows per class (`N/S` each: sets the
  diagonal's injection floor and each column's link floor) and nonzeros per
  PE cell `(π(j), π(i))`.
* **Locality has one lever:** `|π(j) − π(i)|`, the class distance, which is
  both the multicast distance and the reduce distance.
  Edges with `π(j) = π(i)` live
  on the diagonal and need no fabric at all.

## 2. The algorithm

### 2.1 Prescaling

Store `N_ij = −L_ij / L_ii` and feed `b̃_i = b_i / L_ii` into the reduce stream
from the PE that homes `b_i`. The reduced row sum (with the local solve's terms, §2.3)
is then `x_i = b̃_i + Σ_j N_ij x_j`: no division or sign flip on the diagonal, nothing
stored per row. For the GRG (`y = x + A y`, binary `A`), `N = A`.
A general matrix costs what the binary one
costs, plus 4 B per nonzero of memory for `N`.

### 2.2 Placement of data

Per PE `(c, v)`:

* `nnz` list grouped by **source chunk** `(c, r)` (`nz_seg`): per nonzero one word
  `(local row slot, position in the source chunk)` (`nz_slot`, 2 + 2 B), and `N_ij` (`nz_val`, 4 B) if valued.
* accumulator slot per touched local row (≤ nnz/PE), `red_pos` to scatter
  slots into the dense chunk at reduce time (memory is
  independent of `N/S`).
* homes for `b̃` and `y`: about `N/S²` values each, spread evenly over a line: `b̃_i` on a PE
  of PE row `π(i)`, added at pack time (`x_pos`), `y_j` captured from the column stream by a PE
  of PE column `π(j)` (`y_pos`).
* chunk tables: per piece, the length of the column chunk (`len_col`) and of
  the row chunk (`len_row`), and `need(p)` = the number of column chunks this
  PE must apply before it packs row piece `p`.
* buffers: two column receive buffers and two reduce chunk buffers
  (4 × CHUNK × 4 B).

Diagonal PE `(v, v)` additionally holds the **intra-class nonzeros** of class
`v` (sources and targets both in class `v`); those whose source and target share a piece
are stored as `(dst, src)` position pairs for the local solve (`loc_pair`, `loc_val`).

### 2.3 Rounds and chunks (levels generalised so intra-class edges are free)

```
r(i) = 0                                   if i has no inputs
r(i) = max_{j: L_ij ≠ 0} ( r(j) + [π(j) ≠ π(i)] )   otherwise
chunk(v, r) = { i : π(i) = v, r(i) = r }, rows in topological order
```

A schedule (`compile_dld.py --schedule`) may give a row a later round; the plan requires only
`r(i) ≥ r(j) + [π(j) ≠ π(i)]` on every edge `j → i` (`dld_plan.py`).

* Inter-class edges go to a strictly larger round; intra-class edges to the
  same or a later round. Hence the chunk DAG is acyclic, and the number of
  rounds `D = max r + 1` is the **longest path counting only inter-class
  edges**. With cyclic `π` on a GRG, `r = level` (every edge is inter-class
  w.h.p.); with chains packed into classes, `D ≪ H`.
* **Firing rule, PE `(c, v)`:** for each piece `p` of class `v`, in `(round, piece)` order:
  1. consume column chunks of class `c` in order as they arrive, independently of `p`
     (DSD sink into the buffer; count known), scatter-add each value into
     its slots (one `@map` over the chunk's nonzeros);
  2. once `need(p)` column chunks are applied, pack piece `p`: zero it, scatter the touched slots,
     add homed `b̃`;
  3. issue the row-reduce op for piece `p`.
  Everything is data-driven: step 1 blocks on the column stream, step 3
  blocks on the chain's upstream neighbour, routers forward regardless. No
  barrier, no global state; deadlock argument in §3 (program
  order is round order on every PE, chains on E–W links, multicasts on N–S).
* **Diagonal `(v, v)` per piece of `(v, r)`:** add the reduced west and east halves
  (two `@fadds` from the fabric) to its own packed piece, then in topological order apply the
  intra-piece edges `x[dst] += N·x[src]` (one `@map` over the `(dst, src)` pairs),
  then one `@fmovs` (`bc_out_v`) multicasts the
  piece down column `v`, and the diagonal applies it to its own nonzeros.
  The local solve *is* where consecutive
  levels of a chain collapse into one round.
* Chunk size policy: a chunk is one DSD op per PE on the row and one on the
  column; fat rounds are split into
  CHUNK-sized pieces (double-buffered so the reduce of piece `t+1` overlaps
  the multicast of piece `t`); thin rounds on a class are one short op.

### 2.4 The reduce (two-phase chain)

Row `v`, chunk `(v, r)`: PEs `(c, v)` for all `c` contribute, root `(v, v)`.

* **Two phases**: on each side of the diagonal, segments of `G` PEs (`G` odd, `≈ √S`);
  inside a segment a CE chain on color pair `C0/C1` into the segment's leader
  (its PE nearest the diagonal), each PE adding its piece to the passing stream with one `@fadds`; segment leaders chain to the
  diagonal on a second color pair `L0/L1` whose route passes the other PEs' routers only.
  Fill latency `≈ 12·G + (d/G)·(12 + 2·G)` cycles for a row whose farthest PE is `d` PEs from the diagonal.

### 2.5 The multicast (capture)

* Root `(c, c)` sends each piece of `(c, r)` as one stream north and south down PE column `c` (`BC`).
* `y_j` is captured at its home PE from the stream (position known).

### 2.6 Placement = depth-constrained linear arrangement

Inputs: the DAG, `nnz` per row/column, topological depth. Output: `π`.

The placement that computes `π` and the rounds is described in placement.md and schedule.md.

## 3. Deadlock freedom with bounded queues

Every PE processes pieces in one global static order `(round, piece)`. The
column sink runs on a microthread into a double buffer and never waits on the
chain; a chain op is issued only when its own inputs (`need(p)` column chunks) are
in; routers forward regardless of CE state. Induction on `(r, p)`: assume all
pieces before `(r, p)` complete everywhere. A blocked op at `(r, p)` waits on
(a) column data of pieces `< (r, p)` — complete by hypothesis and drained
because the sink never waits on the chain, or (b) the upstream chain op for
`(r, p)` — which waits on (a) at that PE. A full input queue stalls the
*sender's* op for the same or an earlier piece, never a later one, so no
wait-for edge crosses the order and no cycle exists.
Buffer requirement: two
column pieces and two packed chunks per PE.
