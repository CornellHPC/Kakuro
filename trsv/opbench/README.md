# opbench: op-level microbenchmark

3 x 3 PEs. The centre PE sees the streams of a DLD leader or diagonal: SEG from the west, LEAD from the east, BC or BCF from the north, OUT
to the south. `run_op.py` prints cycles per element for each (mode, n) and checks the arithmetic.

| mode | what the centre runs |
|---|---|
| 5 / 6 | member: `out = buf + SEG`; 6 adds a concurrent column sink |
| 1 / 3 | leader, two passes in sequence; 3 adds the column sink |
| 2 / 4 | leader, FIFO combine: `fifo = buf + SEG` with `out = LEAD + fifo`; 4 adds the column sink |
| 8 | member with `.zero` on the output; `buf` must read 0 afterwards |
| 12 | counter filter on BCF: the CE takes one wavelet per period, the PE behind it takes all of them |
| 20 / 22 | `@fmovs(mem, 0.0)`; `@map` scatter-add |
| 23 | the scatter-add of mode 22 as a plain `while` loop |
| 25 | one DSD operation per nonzero with an explicit index offset (`.index`, `wavelet_index_offset`; `compile_op.py --idx 0` leaves it out) |
| 26 / 27 | run operations (`--ls`): one source into L consecutive accumulators / L consecutive sources into one accumulator (27 is not a reduction as written: wrong sums for L ≥ 2) |
| 30 | column apply: receive a piece of n values from the north into `buf2`, then `@map` its m nonzeros `z[slot] += x[pos]` |
| 31 | column apply in sub-blocks: 2-block ring of B values; block b+1 lands while `@map` applies block b (`--bs`) |
| 32 | column apply by a data task per arriving value (color 5, iq/oq 7): adds it to its nonzeros |

Modes 30-32 take `--ns` (piece length n), `--ms` (nonzeros m on the centre) and `--bs` (mode 31). The accumulator is checked exactly.

- The ring gains nothing, because the receive and `@map` share the CE.

Filter semantics, measured: `limit1 = K, max_counter = 0` delivers positions 0, K+1, 2(K+1), ... The counter keeps its phase between runs.

```bash
python3 compile_op.py --local && $CS_PYTHON run_op.py --name out    # simulator (usernode SDK 2.10.1 container: CSLC / CS_PYTHON)
python3 compile_op.py && python3 launch_op.py --reps 3               # appliance compile (SDK 2.10), CS-3
```

Apply variants, appliance simulator, SDK 2.10, cycles per nonzero at n = 1,024: `@map` 18.06 with element indices (this tree's byte-offset callback: 15.06 on the
CS-3, 15.2 on the simulator at n = 256); `while`
loop 34.05; DSD operation per nonzero with an index offset 32.05; run operation 41 per operation + 0.37 per element
(41.2 / 20.7 / 13.9 / 10.4 / 5.4 / 2.9 / 1.65 for L = 1 / 2 / 3 / 4 / 8 / 16 / 32). Of these only the `@map` was
repeated on the chip.

```bash
python3 compile_op.py --sim && python3 launch_op.py --modes 22,23,25,26,27 --ns 256,1024 --ls 1,2,3,4,8,16,32 --reps 2
```
