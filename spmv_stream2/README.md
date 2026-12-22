# spmv_stream2 — streaming x/y SpMV with packed A (copy or streamed)

Same as `../spmv_stream/` (x streamed once into row 0 and multicast down each column, compute as
x arrives, y streamed out of column W−1), with A stored and loaded differently.

## Packed A

Each PE's nonzeros are sorted by local column, because x arrives in column order. So each
nonzero only needs its row and how far the column moved since the previous one:

```
entry (16 bits) = (gap << row_bits) | row        gap = column − previous entry's column
row == 2^row_bits − 1                            escape: advance the column by gap, add nothing
a_words[0] = entry count; entry k in a_words[1 + k/2] (low half even k, high half odd k)
```

- row_bits = ⌈log₂(R+1)⌉, where R is rows per PE. At ρ = 1, R = 100, so 7 row bits and 9 gap
  bits (gap ≤ 511).
- Escapes per PE are at most (C−1) // gap_max. That gives `max_words` with no extra pass over
  the matrix.
- At ρ = 1 this is 4,788 B per PE instead of 19,116 (i32 row + i32 col): about 4.2 GB instead of
  16.9 GB over the wafer.

## Multi-row x ingress (`compile.py --x-bands XB`)

With XB = 1 (default) all of x enters through row 0, which bounds a full-wafer solve at 1.13 GB/s
(5.86 MB in 5.18 ms at 750 MHz). With XB > 1 the columns are split into XB contiguous groups,
g(px) = px·XB / W, and group g's x is streamed into row r(g) = (2g+1)·H / (2·XB), the centre of row
band g. Each group is a separate nonblocking `memcpy_h2d` streaming call (ROI = its columns × 1 row), and
each column multicasts north and south from its entry row.

- The g / r rule is in `layout.csl` (routes), `pe_program.csl` (which PE relays) and
  `testing/stream_buffers.x_band_groups` (host ROIs). Keep the three in sync.
- Before the first solve the driver checks `stat_buf` and stops if any PE other than the expected entry
  PEs started the relay. A mismatch would leave a column without x and hang the y stream.
- At 755 × 1170 with XB = 16 the entry rows are 36, 109, …, 1133.

## Loading A (`run_stream_test.py --a-modes`)

| mode | how |
|---|---|
| `c<k><b\|n>` | copy mode into `a_words`, split into k bands of PE rows, blocking or nonblocking calls |
| `s<k><b\|n>` | `launch(a_recv_start)` (async fabin → `a_words` move on color 3 / iq3), memcpy **streaming** of the k bands, then `launch(a_sync)` |

`a_sync` holds the PE's command stream until its move is done. So `arm()` (which opens the x data
task) and the barrier queued after it only run once that PE's A is in memory. Several modes can
run back to back in one job; each is timed to call return and, with the barrier, to landed.

## Run

```bash
cd testing && python3 test_stream_host.py                 # host checks incl. packing + escapes
python3 compile.py --local --packed --W 4 --H 3 --num_rows 50 --num_cols 70 --sparsity 0.95 --seed 1 [--row-bits 14] [--x-bands 2]
python3 launch.py --reps 2 --a-modes c1b,c2n,s1b,s3n
trsv/sdk_tools/build_offqueue.sh <work> spmv-stream2 --W 755 --H 1170 --file <A.npz> --channels 16
SPMV_ARGS="--a-modes c1b,c8n,c16n" REPS=5 trsv/launch_offqueue.sh <build dir>      # usernode
```
