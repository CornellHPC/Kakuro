# DLD placement: formal statements and proofs

Companion to `placement.md`. Every claim here is either proved below or marked as not
provable, with the reason. The numerical checks named "Check n" are in `trsv/dld/test_place_host.py` (exhaustive search
on instances small enough to enumerate).

## 0. What is and is not proved

| claim | status |
|---|---|
| The placement the tool returns minimizes the solve time over all class maps | **Cannot be proved, by any polynomial algorithm, unless P = NP** (Theorem 1) |
| Rounds are the earliest legal ones for a given class map | proved (Theorem 2) |
| Each row move is the best class for that row's own edges | proved (Theorem 3) |
| The capacity legalizer moves rows as little as possible | proved, up to 1 class (Theorem 4) |
| The spread window is within √2 of the best possible hop for a piece | proved (Theorem 5) |
| A lower bound on the solve time of any schedule | proved (Theorem 6) |
| A lower bound on the longest critical edge of any balanced class map | proved (Theorem 7) |
| The fill keeps consecutive free rows apart: of any m of them at most (m + C)·g_c/n + 1 share class c | proved (Theorem 9) |

## 1. The problem

**Input.** A DAG G = (V, E) on K rows (an edge j → i means row i reads row j), S classes 0 … S − 1, a piece size
C, and non-negative constants L0, o, c_lane, c_out, c_loc, c_map, c_dist.

**Decision.** A class map π: V → {0, …, S − 1} and a round r: V → ℕ that is *legal*:
r(i) ≥ r(j) + [π(i) ≠ π(j)] for every edge j → i.

**Pieces.** The rows of one (class, round) in index order, cut into consecutive groups of at most C rows. Pieces of one
class are ordered by round, then by position; this is the order in which the class streams them.

**Time (the event model, `sched_study.simulate`).** For a piece p with n_p rows, ℓ_p edges with both ends in p, and
class v:

    ready(p) = max over classes u feeding p of [ avail(q_u) + L0 + c_dist · |u − v| + c_map · a(q_u, v) ]
    start(p) = max(ready(p), done(previous piece of class v))
    done(p)  = start(p) + c_lane · n_p + o
    avail(p) = done(p) + c_loc · ℓ_p + c_out · n_p

where q_u is the last piece of class u that p reads and a(q, v) is the number of nonzeros of q on PE (u, v).
T(π, r) = max over pieces of avail(p). OPT = min over legal (π, r) of T.

## 2. Hardness

**Theorem 1.** Computing OPT is NP-hard (with the constants part of the input).

*Proof.* Reduction from graph bandwidth. For a connected graph H = (U, F) with n ≥ 2 vertices, the bandwidth is
B(H) = min over bijections f: U → {0, …, n − 1} of max over {u, v} ∈ F of |f(u) − f(v)|. It is NP-hard to approximate
B within any constant factor (Unger, FOCS 1998. The weaker
fact used by many texts, that deciding B(H) ≤ k is NP-complete, is Papadimitriou 1976.)

Given H, build an instance with S = n classes and 2n rows: for each vertex u a row u⁰ without inputs and a row u¹,
with edges u⁰ → u¹ and, for every {u, v} ∈ F, the edges u⁰ → v¹ and v⁰ → u¹. Set C = 2, c_dist = 1,
c_lane = Δ with Δ > n, and L0 = o = c_out = c_loc = c_map = 0.

*Step 1: in an optimal solution the maps f(u) = π(u⁰) and g(u) = π(u¹) are bijections.* Call such a solution
*regular*. In a regular solution every (class, round) holds at most one row unless some u¹ shares the round of its own
u⁰ (excluded below), so every piece has one row: a source piece is available at Δ, and a row u¹ at
Δ + (longest edge into u¹) + Δ. Hence

    T = 2Δ + M(f, g),   M(f, g) = the longest edge in classes ≤ n − 1,   so T ≤ 2Δ + n − 1 < 3Δ.

Now a solution that is not regular has T ≥ 3Δ:

* *Two sources share a class.* They share a round-0 group, whose first piece then has two rows (C = 2) and is
  available at 2Δ. A consumer u¹ of one of them is in another piece (this one is full), so it is available no
  earlier than 2Δ + Δ.
* *The sources are in distinct classes, but two rows u¹, w¹ share a class.* Each reads a source in another class
  (its own or a neighbour's; H is connected, n ≥ 2), so both are in rounds ≥ 1 and start no earlier than Δ. If
  they share a round, their piece has two rows and is available at ≥ Δ + 2Δ. If not, the later one starts after
  the earlier one is done, at ≥ Δ + Δ, and is available at ≥ 3Δ.
* *f and g are bijections, but some u¹ shares the class and round of u⁰.* Then that piece has two rows and reads a
  neighbour's source in another class: available at ≥ Δ + 2Δ.

So every optimal solution is regular (rounds beyond the earliest change no time here).

*Step 2.* Hence OPT = 2Δ + M*, with M* = min over bijections f, g of M(f, g).

*Step 3: B/2 ≤ M* ≤ B.* Taking g = f gives M(f, f) = max over {u,v} ∈ F of |f(u) − f(v)|, so M* ≤ B. Conversely
for any f, g and any {u, v} ∈ F: |f(u) − f(v)| ≤ |f(u) − g(u)| + |g(u) − f(v)| ≤ 2 M(f, g), because u⁰ → u¹ and
v⁰ → u¹ are both edges. So B ≤ 2M*.

Hence an algorithm for OPT yields M*, a 2-approximation of the bandwidth, which is NP-hard. ∎

**Consequence.** Unless P = NP, no polynomial-time algorithm returns an optimal class map for every input, so no
such algorithm can carry a proof of optimality. This holds for this tool and for any replacement of it. Exact
methods (enumeration, branch and bound) can prove optimality only on small inputs; Check 2 does that on 60 graphs of
12 rows.

## 3. The steps that are optimal

**Theorem 2 (rounds).** For a fixed π let r_π(i) = 0 for rows without inputs and otherwise
r_π(i) = max over inputs j of r_π(j) + [π(i) ≠ π(j)]. Then r_π is legal, and every legal r satisfies r ≥ r_π
pointwise.

*Proof.* Legality is the definition. Let r be legal and process rows in a topological order. A row without inputs
has r ≥ 0 = r_π. Otherwise r(i) ≥ r(j) + [π(i) ≠ π(j)] ≥ r_π(j) + [π(i) ≠ π(j)] for every input j by induction;
taking the maximum over j gives r(i) ≥ r_π(i). ∎ (Check 4.)

**Theorem 3 (one row).** Let a row have neighbours at classes x_e with budgets s_e ≥ 0, and let
φ(x) = max over e of (|x − x_e| − s_e) be its worst budget violation at class x. With lo = max_e (x_e − s_e) and
hi = min_e (x_e + s_e): φ(x) = max(x − hi, lo − x). So φ ≤ 0 exactly on [lo, hi] when lo ≤ hi, and otherwise φ is
minimized at (lo + hi)/2 with value (lo − hi)/2.

*Proof.* |x − x_e| − s_e = max(x − (x_e + s_e), (x_e − s_e) − x). Taking the maximum over e gives
max(x − min_e(x_e + s_e), max_e(x_e − s_e) − x). The two terms are an increasing and a decreasing line of slope
±1, so their maximum is minimized where they cross. ∎

The sweep moves the row to the point of [lo, hi] nearest its current class, or to the midpoint.

**Theorem 4 (legalization).** Let cap ≥ 1, n ≤ cap · S and t_1 ≤ … ≤ t_n integer targets in the range each rank
can occupy, ⌊(i−1)/cap⌋ ≤ t_i ≤ S − 1 − ⌊(n−i)/cap⌋. Call an assignment
c: {1..n} → {0..S−1} *feasible* if at most cap rows share a class. Define
R_i = max(t_i, R_{i−cap} + 1) and Lp_i = min(t_i, Lp_{i+cap} − 1) (with the out-of-range terms dropped), and
d_R = max_i (R_i − t_i), d_L = max_i (t_i − Lp_i). Then

1. c_i = ⌊(R_i + Lp_i)/2⌋ is feasible and keeps the order of the targets;
2. max_i |c_i − t_i| ≤ max(d_R, d_L)/2 + 1;
3. every feasible assignment has max_i |c_i − t_i| ≥ max(d_R, d_L)/2.

*Proof.* A non-decreasing sequence is feasible iff c_i ≥ c_{i−cap} + 1 for all i (among any cap + 1 consecutive
rows the first and last differ). R and Lp are non-decreasing and satisfy this inequality by construction, so
R_i + Lp_i ≥ R_{i−cap} + Lp_{i−cap} + 2, and flooring half of it keeps a difference of at least 1. The range of the
targets gives R_i ≤ S − 1 and Lp_i ≥ 0 (R_i = t_j + m with j = i − m·cap, and t_j ≤ S − 1 − ⌊(n−i)/cap⌋ − m), so
every c_i is a class. That is (1).
(2): R_i − t_i ∈ [0, d_R] and t_i − Lp_i ∈ [0, d_L], so (R_i + Lp_i)/2 − t_i ∈ [−d_L/2, d_R/2]; flooring costs
less than 1. (3): let i attain d_R > 0. Unrolling the recurrence, there are m ≥ 1 and j = i − m·cap with
R_i = t_j + m, i.e. t_i − t_j = m − d_R. The m·cap + 1 rows j, …, i cannot fit in m classes, so in any feasible
assignment two of them, a and b, sit at least m classes apart, c_a − c_b ≥ m, while t_a − t_b ≤ t_i − t_j = m − d_R.
Then (c_a − t_a) + (t_b − c_b) ≥ d_R, so one of the two is displaced by at least d_R/2. The argument for d_L is
the mirror image. ∎ (Check 1: 400 random instances against brute force over all S^n assignments; largest excess
exactly 1.)

Without the range, (1) fails (S = 3, cap = 1, t = (2, 2, 2) gives c_3 = 3). The implementation clips the targets to
it first, which no feasible order-preserving assignment violates.

**Theorem 5 (spread).** Let a piece of class u put E nonzeros on consumer rows whose classes are v ≠ u, a_v of them
on PE (u, v), and let the cost of consumer class v be h(v) = c_dist · |u − v| + c_map · a_v. Then

1. for every placement of those consumers, max over v with a_v > 0 of h(v) ≥ √(c_dist · c_map · E) − c_dist;
2. putting E/(2w) nonzeros on each of the w nearest classes on either side, with w = √(c_map E / (2 c_dist)),
   gives max h = √2 · √(c_dist · c_map · E).

*Proof.* (1) Let τ be the maximum. A class at distance d ≥ 1 holds a_v ≤ (τ − c_dist d)/c_map nonzeros, there are at
most two classes per distance, and only distances d ≤ τ/c_dist contribute. So
E ≤ 2 Σ_{d=1}^{⌊τ/c_dist⌋} (τ − c_dist d)/c_map ≤ τ²/(c_dist c_map), i.e. τ ≥ √(c_dist c_map E); the − c_dist
covers rounding of the distances. (2) The farthest used class costs c_dist w + c_map E/(2w), which the stated w
minimizes at 2√(c_dist c_map E/2). ∎ (Check 3; Check 5 verifies (1) on every piece of real schedules.)

Theorem 5 is why the placement does not put consumers as close as possible: the apply is serial per PE, so there is
an optimal amount of spreading, and it is known in closed form.

## 4. Certificates

**Theorem 6 (work bound).** For every legal (π, r): T ≥ W := (c_lane · K + o · ⌈K/C⌉) / S.

*Proof.* Every row is in exactly one piece and pieces hold at most C rows, so there are at least ⌈K/C⌉ pieces and
Σ_p (c_lane n_p + o) ≥ c_lane K + o ⌈K/C⌉. Pieces of one class run one after another (start(p) ≥ done of the
previous piece), so the last piece of class v is done no earlier than the sum over its pieces. Some class has at
least the average, and T ≥ done of its last piece. ∎ (Check 5.)

**Theorem 7 (edge-length bound).** Let H be the undirected graph of critical edges (internal edges between
consecutive levels). Suppose a class map puts at most cap_l rows of level l in any one class. Then its longest
critical edge D satisfies, for every row v, radius k ≥ 1 and level l,

    D ≥ (n_l(v, k) / cap_l − 1) / (2k),

where n_l(v, k) is the number of level-l rows within graph distance k of v in H.

*Proof.* A row at graph distance at most k from v is joined to v by at most k critical edges, each at most D
classes long, so its class is within kD of π(v). All those rows lie in at most 2kD + 1 classes, which hold at most
(2kD + 1) cap_l rows of level l. ∎ (Check 2: on 60 random layered DAGs the bound never exceeds the exhaustive
optimum.)

## 5. The fill

Rows without an edge inside the placement's horizon (no input or consumer within three levels) have no preferred
class. Step 6 gives class c a share g_c of them so that every class ends with the same number of rows of the level.

**Theorem 9 (dealing).** Let class c receive g_c ≥ 0 of n = Σ_c g_c rows and let C be the number of classes with
g_c > 0. Put the k-th row of class c (k = 0, …, g_c − 1) at position (k + ½) / g_c of the unit interval, and give
the rows, in their order, the classes of the positions in increasing order (ties by class). Then of any m
consecutive rows at most

    (m + C) · g_c / n + 1

go to class c. With equal shares that is m / C + 2; the cyclic map gives ⌈m / C⌉.

*Proof.* For x in [0, 1] let N_c(x) be the number of positions of class c up to x in the tie-broken order. The
positions of class c are equally spaced by 1 / g_c starting at 1 / (2 g_c), so |N_c(x) − x g_c| ≤ ½. The rank of x
in the merged order is R(x) = Σ_c N_c(x), hence |R(x) − x n| ≤ C / 2. Take m consecutive rows; let x_1 be the
position of the row before them (0 if there is none) and x_2 the position of the last. Then
m = R(x_2) − R(x_1) ≥ (x_2 − x_1) n − C, so x_2 − x_1 ≤ (m + C) / n. The rows of class c among them number
N_c(x_2) − N_c(x_1) ≤ (x_2 − x_1) g_c + 1 ≤ (m + C) g_c / n + 1. ∎

*What it gives.* If a row reads free rows that lie within a run of m consecutive free rows of their level, at most
(m + C) g_c / n + 1 of its nonzeros from that run are in column class c, whatever the run.

*What it does not give.* A bound on the applies caused by rows that do have a preferred class. Those are spread by
step 5 inside their window.

## 6. The kernel's side: streams per PE, and the start

Sections 2 to 5 take the kernel as given. The statements below are about the kernel itself; Theorem 11 is what the
auxiliary-column layout (`schedule.md` §4, `trsv/dld/aux_geom.py`) rests on.

**Setting.** One PE row reduces the pieces of one class: every class PE of the row holds a partial sum per row of
the piece, and the sum of all of them must reach the diagonal. A PE combines streams with operations that take at
most one fabric input each (WSE-3), so a PE that takes k ≥ 1 fabric streams of a piece runs k stream passes over it
(`out = mine + in` for one; a join of two takes two). The compute engine does about one wavelet per cycle shared
over its concurrent streams (CS-3 opbench: 1.09 / 2.12 / 3.16 cycles per element for 1 / 2 / 3). A class PE also
receives the multicast of its column's class: one more pass per row of that class. Classes have equal row counts
up to rounding, so "streams per row" is the pass count.

**Theorem 11 (two is attainable with column-free PEs, and two is the minimum).** (1) A class PE that holds
nonzeros of a piece and receives its column runs at least two streams per row in any layout with this data
movement. (2) In the auxiliary-column layout every PE runs at most two.

*Proof.* (1) Its partial sum must leave it (one pass) and its column's values must reach it (one pass). (2) By
roles (`aux_geom.Geom.role`, the same rules as the CSL): a class PE that is not the diagonal has at most one chain
input (one pass) and its column (one); an auxiliary PE has no column and at most two inputs (its segment's chain
and the auxiliary chain from further out); the join R has no column and at most two inputs (the two auxiliary
chains); the diagonal D takes one stream from R and sends one down its column. That the roles form, on every PE
row, a tree rooted at R that contains every class PE except D, that R reaches D and nobody else, and that no
receive queue has two senders is a finite statement about (W, g); `aux_geom.check` verifies it exhaustively for
the sizes that are built (755 × 728, g = 28, and the simulator sizes), and `test_aux_host.py` verifies that the
CSL's integer formulas give the same roles and routes on every PE. ∎

**Theorem 6' (work bound with a staggered start).** Let lane l be unable to start before σ_l. For every legal
(π, r), if the right side is at least max_l σ_l,

    T ≥ (c_lane + o / C) · K / S + (Σ_l σ_l) / S .

*Proof.* Lane l streams n_l rows in at least n_l / C pieces after σ_l, so it ends no earlier than σ_l +
(c_lane + o / C) · n_l, and T is at least that for every l. Then n_l ≤ (T − σ_l) / (c_lane + o / C) for every l
(the right side is non-negative by the assumption), and summing over the S lanes with Σ n_l = K gives the claim. ∎

**Proposition 14 (a diagonal super-PE that only relays cannot be faster than the square).** Let the diagonal PE of
PE row i be replaced by w PEs (i, i) … (i, i + w − 1) that relay (no stream is joined or split inside them; the
diagonal's work stays on one of them), the classes j > i moving w − 1 columns east. For every legal schedule (π, r),
in the kernel's cost model, T_diag(π, r) ≥ T_square(π, r).

*Proof.* The class PEs keep their order along every PE row and their PE rows, so the distance between two class PEs
of a row and the distance along a class column are those of the square, except that a path which passes the
diagonal block is longer by w − 1 routers (ρ cycles each). The column of class j is x = j below its diagonal and x = j + w − 1 above
it, so its multicast leaves from the two ends of the block, and the row reduce of class i arrives at the two ends
(west part at x = i, east part at x = i + w − 1). A piece is finished when both partial sums are in one PE, and
its values are needed at both ends: every dependency u → v → x of the square exists with a latency that is the
square's or the square's plus (w − 1) ρ (when the chain turns: u < v > x or u > v < x, or when the partial sum of
the other side is the later one). The rates, the fixed costs per piece and per hop and the apply are unchanged
(the same PEs do the same work). The event model is monotone in every latency, so no completion time decreases. ∎

**Proposition 15 (a rate per row that is fitted to totals hides the apply work).** Let the pieces of round r of a busy
lane take c_T B_r + o_T n_r + α A_r cycles (B_r rows in n_r pieces; A_r the apply cycles of the lane's busiest PE
in that round), and let a model charge them c B_r + o n_r. The model's error on the lane is

    E = Σ_r E_r ,     E_r = (c − c_T) B_r + (o − o_T) n_r − α A_r .

(i) E = 0 exactly when α Σ A_r = (c − c_T) Σ B_r + (o − o_T) Σ n_r: the model is right on a lane whose applies per
row and per piece are those its constants stand for. (ii) Even then E_r ≠ 0 round by round unless A_r is the same
combination of B_r and n_r in every round: E_r > 0 (model too slow) where a round has many rows per apply cycle,
E_r < 0 where it has few. (iii) For a matrix with more apply cycles per row than the fit set, E < 0.

*Proof.* Sum over the rounds; (i) to (iii) are the sign of the sum and of its terms. ∎

**Theorem 16 (work bound with the applies).** Let PE (x, v) run k_x streams of c_1 cycles per row for every row of
lane v (k_x = 3 for a segment leader or the diagonal of the square, 2 otherwise) and apply the nonzeros N[v, x] at
a cycles each. For every legal schedule with class map π,

    T ≥ max over PEs (x, v) of  ( k_x c_1 R_v + a · nnz(N[v, x]) ) ,        R_v = rows of class v.

*Proof.* In this model a PE has one compute engine. Every row of lane v passes each of its PEs as k_x stream elements, and every
nonzero of the block N[v, x] is applied once on PE (x, v): the engine of that PE is busy for at least the sum, in
any order and with any overlap of the operations in time. ∎ On the CS-3 the applies (main thread) and the stream
operations of a PE overlap in time (`latency_bounds.md`: two resources), so there only the larger of the two terms
is a floor; Proposition 17 (1) uses the same model.

*What it adds to Theorem 6.* Theorem 6 is the first term on a leader (k = 3). The apply term depends on π through
the blocks: it is what a reduction ladder trades. A higher fill removes rows (R_v falls) and adds nonzeros
(nnz rises); the bound says where that stops paying, and it is the reason the lane's cycle time has an apply term
in the fitted model (c_app · A, `schedule.md` §6).

**Proposition 17 (what a busy lane pays for a narrow window; why the one-rate model cannot see it).** Let lane v
stream the B rows of its n pieces of a round back to back (the lane is *busy*), and let its PEs apply E nonzeros
during that time, on the PEs (x, v) of the column classes x that feed the lane. Let those classes lie in a window of
W classes.

1. Some PE of the lane applies at least E/W of the nonzeros, and the lane cannot finish the round's rows in less than
   k c_1 B + a E/W cycles (k streams of c_1 per row on that PE, a per nonzero). An even spread attains E/W on every
   PE of the window.
2. In the lane model the round therefore costs the busy lane at least c_T B + n o_T + α a E/W, which falls with W,
   while the window's price, the longer way of an input (at most c_dist W), enters a piece's finish only through
   the latency term of done(p) = max(ready + latency, previous piece + cycle): a lane that is busy for the whole
   round does not pay it. So a throughput-bound (fat) round wants the widest window the grid has, and only a
   latency-bound (thin) round wants the window of Theorem 5.
3. In the one-rate model the apply work of the busiest PE is a constant share of the rate per row (Proposition 15):
   α = 0. With the rows per class and round fixed, its time is non-decreasing in every input latency, so it never
   prefers the wider of two placements that differ only in distance.

*Proof.* (1) The E nonzeros are on W PEs: one holds at least E/W. In the model, that PE has one compute engine; every row of the
lane passes it as k stream elements and each of its nonzeros is applied once (the argument of Theorem 16, for the
round instead of the solve). Even spread: E/W each. (2) Summing cycle(p) ≥ c_T rows(p) + α A(p) over the lane's n
pieces of the round, with Σ A(p) = the round's apply cycles on the lane's busiest PE ≥ a E/W, and adding the n
fixed parts o_T; done(p) is the maximum of the two chains, and for a lane whose pieces follow one another the
second chain is the larger one, which contains no distance. (3) The one-rate recursion is a max-plus recursion in
the input latencies with non-negative coefficients; raising one of them cannot lower any done(p). ∎

## 7. What the tests check

`python3 trsv/dld/aux_geom.py --full` and `python3 trsv/dld/test_aux_host.py` check the finite statement of
Theorem 11 (2) on 17 grids and on 755 × 728, and the kernel's operation order against the float64 reference.

`python3 trsv/dld/test_place_host.py`:

1. Theorem 4 against brute force (400 instances): excess at most 1 class.
2. Theorem 7 against the exhaustive optimum of the longest critical edge (60 random layered DAGs, all (4!)³ class
   maps each): the bound never exceeds it.
3. Theorem 5 (1) on 2,000 random allocations.
4. Theorem 2 on 50 random DAGs and class maps.
5. Theorem 6 and Theorem 5 (1) on tail, center and the placement for the presets.
6. Theorem 9 on 300 random share vectors (even, uneven, a few large and many empty): every class gets its share and
   no window breaks the bound. End
   to end: a row with 400 inputs that are consecutive free rows gets at most 25 of them in one of 16 classes.
