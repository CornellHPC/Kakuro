# spmv-hypersparse on WSE-3: what the port changes

Source: `Cerebras/sdk-examples` tag `v1.4.0`, `benchmarks/spmv-hypersparse` (Apache-2.0, Cerebras
Systems). The published example only ships `commands_wse2.sh`, and it does not compile for WSE-3.

The edits below change only the plumbing: queue IDs, microthread IDs, queue-to-color bindings,
local task IDs and the allreduce library. The algorithm is unchanged: the 2D block partition, the
local CSC format, the x "trains" moving north and south, the sparse west/east reduction trains, the
switch-driven routing and the timing method (allreduce sync + reference clock). The full diff
against v1.4.0 is in `port_vs_v1.4.0.diff`. `preprocess.py`, `memory_usage.py` and
`hypersparse_spmv/layout.csl` are unmodified copies.

| # | WSE-2 original | WSE-3 port | why |
|---|---|---|---|
| 1 | `input_queues = {4, 1, 6, 7}` | `{4, 2, 6, 7}` (RX_SOUTH 1 → 2) | memcpy owns input queues 0 **and 1** on WSE-3 (only 0 on WSE-2) |
| 2 | `output_queues = {2, 3}`; TX_WEST shares 2 with TX_NORTH, TX_EAST shares 3 with TX_SOUTH | `{2, 3, 4, 6}`: one output queue per train color | on WSE-3 an output queue is bound to one color (`@initialize_queue(oq, .{.color})`), so time-sharing a queue between two colors does not work |
| 3 | no output-queue initialization | `@initialize_queue(oq, .{.color = ...})` for the 4 tx queues | required on WSE-3 (same as Cerebras' WSE-3 tutorials, e.g. topic-15) |
| 4 | microthread = queue ID | explicit `.ut_id` on `@load_to_dsr` for rx_south (6), tx_west (2), tx_east (3) | on WSE-3 the default microthread is the queue ID. Moving RX_SOUTH to queue 2 would collide with TX_NORTH's microthread 2 in the compute phase. The IDs keep the original sharing: tx_west/tx_north and tx_east/tx_south share a microthread, as they share a queue in the original, and rx_south borrows rx_west's. All of these pairs fall in the two mutually exclusive phases, as the original comments state. |
| 5 | `allreduce2R1E/` (2 colors, 1 entrypoint) | Cerebras' `benchmarks/benchmark-libs/allreduce` (v1.4.0, unmodified; 1 color, 4 local tasks) | allreduce2R1E writes WSE-2 fabric configuration registers directly (`0x7f20`, `0x7f40`). The benchmark-libs version is Cerebras' WSE-3-capable version of the same allreduce, with the same queue/DSR parameters and `tscRefBuffer`, and conjugate-gradient uses it on WSE-3. It is called only for `f_sync`, the chip-wide sync before tic. |
| 6 | allreduce local task 9 | local tasks 9, 8, 22, 23 | the new library needs 4. On WSE-3, memcpy binds local task 21 (D2H data) and 27. |

The switch control wavelets (`switch_wavelet()`) are checked and unchanged: their encoding
is bit-for-bit the one the WSE-3 memcpy library builds (`<memcpy/memcpy_switches>`, `ctrl()`).

Host side (`../hypersparse_worker.py`, our driver; it mirrors their `run.appliance.py`):

- Every memcpy is blocking (theirs uses `nonblock=True`), so each copy can be timed.
- It adds `RESULT_E2E` (data on + kernel + data off) and `--reps` repeated solves, with the matrix
  resident and every repeat verified.

## Status

- Simulator (Perlmutter, SDK 1.4.0), 8×8, 3000×24000 GRG-like, 51,392 nnz: PASS (max rel err
  3.2e-7), 119,524 cycles. One repeated solve also PASS.
- PE memory: a 3000×48000 matrix (37.2 KB/PE by their model) fails to link with
  "ran out of PE memory". Their model was written for WSE-2, and WSE-3 code and memcpy take
  more space. 22.7 KB/PE fits.
