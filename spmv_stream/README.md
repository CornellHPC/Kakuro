# spmv_stream — SpMV with streaming x in / y out

Same partition and math as `cerebras/` (y = A·x, binary A, W×H PEs, PE(px,py) holds rows
`py·R…` and columns `px·C…`). Only the vector I/O changes.

| | `cerebras/` (as built) | `spmv_stream/` |
|---|---|---|
| x in | copy mode into **every** PE: W·H·C words (6.86 GB at ρ = 1, 755×1170) | streaming into **row 0** once: W·C words (5.86 MB); routers multicast down each column |
| compute | after all of x has landed (separate launch) | data task per x value: that column's nonzeros run as the value arrives |
| y zero | host copy of W·H·R words | on chip, after each solve |
| y out | copy mode of all W·H·R words; host keeps column W−1 | PE(W−1,py) streams its R values out as soon as row py's reduce ends |
| A | copy mode, one u32 of byte offsets per nonzero + count (`--rcb 0`: row and col indices) | copy mode, row and col indices + count (8 B per nonzero); each PE's nonzeros sorted by local column |

Phases per run: (i) copy A (copy mode), then launch `arm()`; (ii) each solve streams x in while
the PEs compute; (iii) y streams out, overlapped with (ii) row by row.

This is still the memcpy library, in streaming mode: all of this kernel's host↔wafer data goes
through memcpy. The memcpy-free API (`SdkLayout` + `SdkRuntime.send/receive`, beta)
can't be mixed with memcpy copy mode or launches.

## Files

- `layout.csl` — colors: reduce 0/1 (east chain, by column parity), x broadcast 5, memcpy
  H2D 2 (x) and D2H 4 (y). Routes for x: row 0 RAMP→{RAMP,SOUTH}, middle NORTH→{RAMP,SOUTH},
  bottom NORTH→RAMP. SDK 2.10: `get_params` takes the color IDs (`MEMCPY_IDS` 1, the default).
- `pe_program.csl` — `recv_x` (data task on iq4), row-0 relay (async fabin iq2 → fabout oq2,
  re-armed per solve), `reduce` (column W−1 `fadds` into the D2H queue oq4), `done` (zero y,
  reopen `recv_x`), `arm()` (opens `recv_x` after A has landed; memcpy runs each PE's commands in
  order). `stat_buf` and `time_buf_u16` hold debug and timing data.
- Host: `testing/run_stream_test.py` (driver), `testing/stream_buffers.py` (A builder, kernel
  emulator), `testing/test_stream_host.py` (host checks).

## Run

```bash
cd testing && python3 test_stream_host.py                                   # host checks, seconds
# simulator (SDK 2.10.1 container: export CSLC=<cslc wrapper> CS_PYTHON=<cs_python wrapper>):
python3 compile.py --local --stream --W 4 --H 3 --num_rows 50 --num_cols 70 --sparsity 0.95 --seed 1
python3 launch.py --reps 2 [--serial] [--x-order col] [--y-order col]
# hardware: appliance compile (compile.py without --local; SDK 2.10.0) or a local --local-hw build (2.10.1) +
# trsv/sdk_tools/package_artifact.py, then launch.py on the usernode
```

The driver prints one line per solve (x call, y call, total, error), the PE stats (all must be
`OK`), TSC per PE (x window = first to last x value; tail = last x value to reduce done), then
`RESULT_STREAM,…` and a `RESULT_E2E,ours-stream,…` line in `run_test.py`'s field order.

## Limits

- Per-value data task plus a scalar loop costs more cycles than the `@map` of `cerebras/`. This
  is hidden while the host link is the bottleneck.
