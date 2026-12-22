# hopbench — what does one chain hop cost?

Microbenchmark for the constant the triangular-solve model leans on: the
per-PE-hop latency of an `fadds` reduction chain.

`W × 1` PEs. Round trip timed on **PE0's own TSC**, so no cross-PE clock
alignment is needed.

* **mode 0, chain**: PE0 pushes `n` wavelets EAST. Each PE `0 < px < k`
  does exactly the chain step: `fabin` (down the ramp) → `@fadds` with a local
  vector → `fabout` (up the ramp) EAST. PE `k` turns around (same op, WEST),
  PEs `k-1..1` repeat it westbound, PE0 receives and adds. `2k` link hops,
  `2k−1` PE-processed hops. Sweeping `k` gives `T(k) = a + b·k`,
  **per-hop cost = b/2**, independent of the fixed issue/launch overhead `a`.
* **mode 1, router**: same round trip to PE `W−1`, but the intermediate PEs'
  routers forward the color (`rx WEST → tx EAST`), the CE never sees it.
  Gives the **router/link-only hop cost**, i.e. the broadcast constant.
* **mode 4, chain one op per PE** (the headline number):
  the same chain, but each PE runs **one** fabric op at a time, exactly the
  SpMV chain step (`cerebras/pe_program.csl`, `recv_west_and_accumulate`:
  `@fadds(fabout, mem, fabin, .{.async, .activate})`, oq/iq 2, parity colors
  0/1, `rx WEST→RAMP` / `rx RAMP→EAST`) and the trsv row-chain step. The
  westbound op is issued by the eastbound op's completion task. Mode 0 runs
  both directions *concurrently* on two microthreads, which the SpMV/trsv
  chains never do; mode 0 − mode 4 is the cost of that second op.
* **mode 2, relay** (one op at a time): every PE does `fabin → @fmovs →
  fabout`: down the ramp, through the CE, up the ramp, no arithmetic, no
  memory. `relay − router` = ramp round trip + microthread forwarding;
  `chain1 − relay` = the `fadds` itself.
* **mode 3, store-and-forward** (one op at a time): land the `n` wavelets in a
  local array (`fabin → mem`), the completion task re-sends it (`mem →
  fabout`). `store&fwd − relay` = memory landing + task activation + op
  re-issue (for `n > 1` also the cut-through loss, ≈ `n` per hop): the cost of
  forwarding *through* a buffer instead of streaming through a DSD.
* The `n` sweep separates pipeline-fill latency (per hop) from streaming
  (per wavelet; ideally 1 cycle/wavelet). Modes 2 and 4 run only `n ≤ 8`:
  issuing the return op after the forward op deadlocks once `n` exceeds the
  queue depths (below).

Per-hop breakdown printed by `run_hop.py` (`--modes 4,1,2,3,0`, default):
SpMV chain hop (mode 4), `link + router` (1), `ramp down + CE forward + ramp
up` (2 − 1), `fadds in the stream` (4 − 2), `array landing + task + re-issue`
(3 − 2), `second concurrent op` (0 − 4).

**Limits.** Ramp-down and ramp-up come as a pair: splitting them needs two
PEs' clocks aligned, and `enable_tsc()` resets each PE's counter when that PE
receives the launch, at different times per PE. Everything is timed as a
round trip on PE0's clock. In the one-op modes PE k−1 may issue its return op
after the echo arrives (the echo comes back ~2 hops after its forward op
ends); that delay depends only on the distance to the turnaround, so it lands
in the intercept, not the per-hop slope. The bench is E–W on one row; the
trsv column broadcast (N–S multicast `rx NORTH → tx {RAMP, SOUTH}`, each PE
`fmovs` into memory) is not the same construct as mode 1 and is not covered.

```bash
source $SDK_VENV/bin/activate && cd trsv/hopbench
./run_hop.sh --W 32 --nmax 256 --sim -- --ns 1 --reps 1     # simulator, single wavelet, all k
./run_hop.sh --W 32 --nmax 256 --sim -- --ns 16,64,256      # larger payloads
./run_hop.sh --W 32 --nmax 256                              # hardware, full sweep, all 5 modes
./run_hop.sh --W 32 --nmax 256 -- --modes 4,1 --ns 1,4      # subset
python3 launch_hop.py --ks 1,2,4,8,16,31 --ns 1,16,256 --reps 5   # re-launch only
```

`run_hop.sh` tees everything to `$LOGS/hop_<stamp>.log` (same as the
SpMV scripts). The log holds what the launcher prints: the worker's stdout
(returned by `launcher.run()`, or inside its error text on a stall; the scripts
line-buffer so rows printed before a stall survive). Simulator fabric traces are
not retrieved (`suppress_simfab_trace=True`).

A PE that forwards the outbound stream *and* relays the echo runs the two ops
concurrently on separate queues (two microthreads). Doing them one after the
other deadlocks once `n` exceeds the queue depths (4 in + 8 out wavelets): the
turnaround PE stalls on its output, stops consuming the outbound stream, and
the forward op that would unblock the return op never completes.

Output: a table of `T` per `(k, n)`, then the fits.

Interpretation for `trsv/`: `chain1` (mode 4, one op per PE) is `c_hop` in
`predict_trsv.py`, `router` (mode 1, link + router transit) is `c_route`.
Each PE also stamps its own issue/mid/done times (`time_buf`) for debugging;
only PE0's are used for the fit. Correctness of every run is checked against
the expected echo (`buf0 + 2·Σ local[1..k-1] + local[k]`).
