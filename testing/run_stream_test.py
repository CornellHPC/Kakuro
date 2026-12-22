#!/usr/bin/env cs_python
"""
run_stream_test.py — driver for spmv_stream/ and spmv_stream2/ (SpMV with streaming x in / y out).
spmv_stream2 (out.json has row_bits) stores A packed, 16 bits per nonzero, in one array a_words, and
can load it by copy or by memcpy streaming (--a-modes).

Flow (A resident after step 1):
  1. copy A in (copy mode, blocking, each array timed): row_indices, col_indices (each PE's
     nonzeros sorted by local column), nnz_count
  2. launch arm(): opens each PE's x data task once that PE's A has landed (memcpy runs a PE's
     commands in order), enables the TSC, starts the row-0 relay
  3. per solve: memcpy_h2d STREAMING of x once into row 0 (W PEs x C values; the routers multicast
     it down each column, PEs compute as values arrive), then memcpy_d2h STREAMING of y from
     column W-1 (H PEs x R values; each PE row's y leaves as soon as that row's reduce ends).
     The x call is nonblocking by default so the host issues both at once (--serial: blocking x).
     spmv_stream2 built with --x-bands XB > 1: x goes in as XB nonblocking calls, one per column group,
     each into the centre row of its own row band (stream_buffers.x_band_groups); --serial makes them
     all blocking. Before the first solve the driver reads stat_buf and checks that exactly the
     expected entry PEs started the relay (a mismatch would hang the y stream), else it stops.
  4. read per-PE stats + TSC stamps (copy mode), verify every solve against scipy.

Old flow (cerebras/ + run_test.py) for comparison: x copied into every PE (W*H*C values),
y zeroed by a host copy (W*H*R), all of y_partial read back (W*H*R).

Usage (inside cs_python; launch.py builds this command):
  cs_python run_stream_test.py --name out [--cmaddr IP:port] [--file A.npz | --sparsity s --seed n]
      [--dist grg] [--balance-cols] [--balance-rows] [--K k] [--reps N] [--serial]
      [--x-order row|col] [--y-order row|col] [--barrier] [--a-modes c1b,c8n,s1b,s8n]
"""

import argparse
import json
import time
import numpy as np
from scipy import sparse
from cerebras.sdk.runtime.sdkruntimepybind import (
    SdkRuntime, MemcpyDataType, MemcpyOrder
)
from spmv_utils import generate_binary_sparse
from stream_buffers import (build_buffers, check_sorted, x_stream_array, y_from_stream, pack_buffers,
                            band_rows, band_array, x_band_groups)

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True, help="compile output dir")
parser.add_argument("--cmaddr", default=None, help="IP:port for CS system (omit for simulator)")
parser.add_argument("--file", default=None, help=".npz or .mtx CSR file")
parser.add_argument("--sparsity", type=float, default=0.9)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--permute", action="store_true", default=False)
parser.add_argument("--permute-trials", type=int, default=10)
parser.add_argument("--permute-seed", type=int, default=None)
parser.add_argument("--dist", type=str, default="uniform", choices=["uniform", "grg"])
parser.add_argument("--balance-cols", action="store_true", default=False)
parser.add_argument("--balance-rows", action="store_true", default=False)
parser.add_argument("--K", type=int, default=1)
parser.add_argument("--reps", type=int, default=3, help="solves after the first (A resident)")
parser.add_argument("--serial", action="store_true",
                    help="blocking x stream, then y (default: x nonblocking so x and y overlap)")
parser.add_argument("--x-order", choices=["row", "col"], default="row",
                    help="memcpy order for the x stream (row: PE by PE; col: interleaved across PEs)")
parser.add_argument("--y-order", choices=["row", "col"], default="row")
parser.add_argument("--barrier", action="store_true",
                    help="1-word copy-mode D2H from all PEs between the A copy and arm(): returns only once every "
                         "PE holds its A, so solve 0 starts with A landed. Without it, correctness relies on "
                         "recv_x staying blocked (comptime @block) until arm() runs after the PE's A copy; the "
                         "simulator lands A instantly and cannot test that, so a hardware solve 0 FAIL with "
                         "solves 1+ PASS points at the gate")
parser.add_argument("--a-modes", default="c1b",
                    help="comma list of A loads, run in order (A is identical each time; the last one stays): "
                         "c|s = copy|stream (stream: spmv_stream2 only), then the number of PE-row bands, then "
                         "b|n = blocking|nonblocking calls. Each is timed to call return and, with a barrier, to "
                         "landed. More than one mode or any stream mode implies --barrier.")
parser.add_argument("--no-barrier", action="store_true",
                    help="never barrier after A loads (tests the arm()/a_sync gates alone; times are call returns)")
args = parser.parse_args()

try:
    with open("/proc/meminfo") as _f:
        print("worker " + _f.readline().strip(), flush=True)
except Exception:
    pass

with open(f"{args.name}/out.json", encoding="utf-8") as f:
    compile_data = json.load(f)
P = compile_data["params"]
W, H = int(P["W"]), int(P["H"])
max_nnz = int(P["max_nnz"])
R, C = int(P["rows_per_PE"]), int(P["cols_per_PE"])
PACKED = "row_bits" in P
RB = int(P["row_bits"]) if PACKED else 0
MAX_WORDS = int(P["max_words"]) if PACKED else 0
A_H2D_ID = int(P["MEMCPYH2D_DATA_2_ID"]) if PACKED else None
H2D_ID = int(P["MEMCPYH2D_DATA_1_ID"])
XB = int(P.get("x_bands", 1))           # builds before multi-row ingress have no x_bands: row 0
XGROUPS = x_band_groups(W, H, XB)
D2H_ID = int(P["MEMCPYD2H_DATA_1_ID"])
n_pes = W * H
ORD = {"row": MemcpyOrder.ROW_MAJOR, "col": MemcpyOrder.COL_MAJOR}

print("=" * 60)
print(f" SpMV, streaming I/O ({'spmv_stream2/, packed A' if PACKED else 'spmv_stream/'})")
print("=" * 60)
print(f"  grid W={W} x H={H} ({n_pes} PEs), per PE R={R} rows x C={C} cols, max_nnz={max_nnz}")
_xg = ", ".join(f"cols {c0}-{c1 - 1} -> row {r}" for c0, c1, r in XGROUPS[:4]) + (" ..." if XB > 4 else "")
print(f"  streams: x H2D color {H2D_ID}, {XB} group(s) ({C} values per PE): {_xg}; y D2H color {D2H_ID} "
      f"<- column {W-1} ({H} PEs x {R})")
if PACKED:
    print(f"  packed A: row_bits={RB} (gap field {16 - RB} bits, max gap {(1 << (16 - RB)) - 1}), {MAX_WORDS} words "
          f"+ count per PE; A stream color {A_H2D_ID}")
print(f"  reps={args.reps} serial={args.serial} x-order={args.x_order} y-order={args.y_order} "
      f"a-modes={args.a_modes} barrier={args.barrier}", flush=True)
MODES = []
for _tok in args.a_modes.split(","):
    _tok = _tok.strip()
    assert len(_tok) >= 3 and _tok[0] in "cs" and _tok[-1] in "bn" and _tok[1:-1].isdigit(), f"bad a-mode {_tok}"
    assert _tok[0] == "c" or PACKED, "stream A modes need the spmv_stream2 build"
    MODES.append((_tok, _tok[0], int(_tok[1:-1]), _tok[-1] == "n"))
BARRIER = (args.barrier or len(MODES) > 1 or any(m[1] == "s" for m in MODES)) and not args.no_barrier

# ----------------------------------------------------------------------------- matrix
t0 = time.perf_counter()
if args.file is not None:
    import os
    ext = os.path.splitext(args.file)[1].lower()
    if ext == ".npz":
        A_csr = sparse.load_npz(args.file).tocsr()
    else:
        from scipy.io import mmread
        A_csr = mmread(args.file).tocsr()
    A_csr = A_csr.astype(np.float32)
    assert A_csr.shape == (int(P["num_rows"]), int(P["num_cols"])), (A_csr.shape, P["num_rows"], P["num_cols"])
else:
    num_rows, num_cols = int(P["num_rows"]), int(P["num_cols"])
    if args.dist == "grg":
        from grg_gen import generate_grg_like
        A_csr = generate_grg_like(num_rows, num_cols, density=1.0 - args.sparsity, seed=args.seed)
    else:
        A_csr = generate_binary_sparse(num_rows, num_cols, args.sparsity, args.seed)
num_rows, num_cols = A_csr.shape
assert num_rows <= H * R and num_cols <= W * C, (A_csr.shape, H * R, W * C)
print(f"  matrix {num_rows} x {num_cols}, nnz {A_csr.nnz} ({time.perf_counter() - t0:.2f} s)", flush=True)

rng_x = np.random.default_rng(args.seed + 1)
x_full = rng_x.random(num_cols).astype(np.float32)
y_expected = (A_csr @ x_full).astype(np.float32)

pi_r_inv = None
if args.permute:
    from permute_search import best_permutation
    A_csr, x_full, pi_r_inv, _score = best_permutation(
        A_csr, x_full, H=H, W=W, n_trials=args.permute_trials,
        seed=args.permute_seed if args.permute_seed is not None else args.seed)
row_map = col_map = None
if args.balance_rows:
    from grg_gen import balanced_row_perm
    _rp = balanced_row_perm(A_csr.getnnz(axis=1), H)
    row_map = np.empty(num_rows, dtype=np.int32)
    row_map[_rp] = np.arange(num_rows, dtype=np.int32)
    pi_r_inv = row_map
if args.balance_cols:
    from grg_gen import balanced_col_perm
    _perm = balanced_col_perm(A_csr.getnnz(axis=0), W * args.K)
    col_map = np.empty(num_cols, dtype=np.int32)
    col_map[_perm] = np.arange(num_cols, dtype=np.int32)
    x_full = x_full[_perm]


# ----------------------------------------------------------------------------- buffers
t_b0 = time.perf_counter()
_indptr, _indices, _nnz = A_csr.indptr, A_csr.indices, A_csr.nnz
del A_csr
row_f, col_f, nnz_counts = build_buffers(_indptr, _indices, _nnz, W, H, R, C, max_nnz, row_map, col_map)
del _indptr, _indices
t_b1 = time.perf_counter()
print(f"  per-PE nnz min {nnz_counts.min()} max {nnz_counts.max()} mean {nnz_counts.mean():.1f}; "
      f"buffers {t_b1 - t_b0:.2f} s", flush=True)
check_sorted(col_f, nnz_counts, n_pes, max_nnz)   # cheap; catches builder bugs before the device run

if PACKED:
    t_p0 = time.perf_counter()
    a_flat, n_ent, n_esc = pack_buffers(row_f, col_f, nnz_counts, W, H, max_nnz, RB, MAX_WORDS)
    del row_f, col_f
    count_expect = n_ent.astype(np.int64)
    A_ARRAYS = [("a_words", a_flat, MAX_WORDS + 1)]
    COUNT_SYM = "a_words"
    print(f"  packed: entries per PE max {int(n_ent.max())} (cap {2 * MAX_WORDS}), escapes {n_esc}; "
          f"{a_flat.nbytes / 1e9:.3f} GB vs {2 * 4 * max_nnz * n_pes / 1e9:.3f} GB unpacked; "
          f"{time.perf_counter() - t_p0:.2f} s", flush=True)
else:
    count_expect = nnz_counts.astype(np.int64)
    A_ARRAYS = [("row_indices", row_f, max_nnz), ("col_indices", col_f, max_nnz), ("nnz_count", nnz_counts, 1)]
    COUNT_SYM = "nnz_count"
A_BYTES = sum(f.nbytes for _, f, _ in A_ARRAYS)

x_pad = np.zeros(W * C, dtype=np.float32)
x_pad[:num_cols] = x_full
x_host = x_stream_array(x_pad, W, C, args.x_order)
x_parts = [(c0, r, c1 - c0, x_stream_array(x_pad[c0 * C:c1 * C], c1 - c0, C, args.x_order))
           for c0, c1, r in XGROUPS]
ENTRY = np.zeros(n_pes, dtype=bool)          # entry PEs, index px*H + py (copy-mode COL_MAJOR order)
for _c0, _c1, _r in XGROUPS:
    ENTRY[np.arange(_c0, _c1) * H + _r] = True
y_host = np.zeros(H * R, dtype=np.float32)


def y_from_host(buf):
    y = y_from_stream(buf, H, R, args.y_order)[:num_rows].copy()
    return y[pi_r_inv] if pi_r_inv is not None else y


_band_cache = {}


def bands_for(name, flat, L, nb):
    key = (name, nb)
    if key not in _band_cache:
        big = max(y1 - y0 for y0, y1 in band_rows(H, nb)) * W * L
        assert big < 2**31, (f"{name}: a {nb}-band load moves {big:,} elements in one memcpy call (>= 2^31); "
                             f"use more bands (compile.py prints the minimum)")
        _band_cache[key] = [(y0, y1, band_array(flat, L, W, H, y0, y1)) for y0, y1 in band_rows(H, nb)]
    return _band_cache[key]


# ----------------------------------------------------------------------------- device
runner = SdkRuntime(args.name, cmaddr=args.cmaddr, suppress_simfab_trace=True)
runner.load()
runner.run()
_bar = np.zeros(n_pes, dtype=np.uint32)


def load_A(tok, kind, nb, nonblock):
    """One A load. Returns dict of times (s). Stream: a_recv_start, streams, a_sync (holds each PE's
    command stream until its A is in memory). Barrier (1-word copy-mode D2H of the count word from
    all PEs) returns once every PE has run every command before it, i.e. A has landed."""
    # host-side band copies (strided numpy copies, ~1 s for 4.2 GB) are built before the timed window;
    # earlier HW runs built them inside it, which inflated c8n/c16n call_s by ~1.0-1.2 s
    tp = time.perf_counter()
    banded = [(name, L, bands_for(name, flat, L, nb)) for name, flat, L in A_ARRAYS]
    prep_s = time.perf_counter() - tp
    t0 = time.perf_counter()
    r = {"tok": tok, "start_s": 0.0, "sync_s": 0.0, "bar_s": 0.0, "bar_ok": None, "calls": [], "prep_s": prep_s}
    if kind == "s":
        runner.launch("a_recv_start", nonblock=False)
        r["start_s"] = time.perf_counter() - t0
    for name, L, bl in banded:
        for y0, y1, arr in bl:
            tc = time.perf_counter()
            if kind == "c":
                runner.memcpy_h2d(runner.get_id(name), arr, 0, y0, W, y1 - y0, L, streaming=False,
                                  order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT,
                                  nonblock=nonblock)
            else:
                runner.memcpy_h2d(A_H2D_ID, arr, 0, y0, W, y1 - y0, L, streaming=True,
                                  order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT,
                                  nonblock=nonblock)
            r["calls"].append((name, y0, y1, arr.nbytes, time.perf_counter() - tc))
    r["call_s"] = time.perf_counter() - t0
    if kind == "s":
        t = time.perf_counter()
        runner.launch("a_sync", nonblock=False)
        r["sync_s"] = time.perf_counter() - t
    if BARRIER:
        t = time.perf_counter()
        runner.memcpy_d2h(_bar, runner.get_id(COUNT_SYM), 0, 0, W, H, 1, streaming=False,
                          order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
        r["bar_s"] = time.perf_counter() - t
        r["bar_ok"] = bool(np.array_equal(_bar.astype(np.int64), count_expect))
    r["landed_s"] = time.perf_counter() - t0
    return r


aloads = []
for tok, kind, nb, nonblock in MODES:
    r = load_A(tok, kind, nb, nonblock)
    aloads.append(r)
    if BARRIER:          # every call of this mode has landed: band copies can go (bounds host memory)
        _band_cache.clear()
    per = ", ".join(f"{n}[{y0}:{y1}] {b / 1e6:.1f} MB {t * 1e3:.1f} ms" for n, y0, y1, b, t in r["calls"][:4])
    more = f" (+{len(r['calls']) - 4} more)" if len(r["calls"]) > 4 else ""
    parts = [f"host band prep {r['prep_s'] * 1e3:.1f} ms (untimed)",
             f"calls {r['call_s'] * 1e3:.3f} ms (sum of call returns {sum(c[4] for c in r['calls']) * 1e3:.3f} ms)"]
    if kind == "s":
        parts.append(f"a_recv_start {r['start_s'] * 1e3:.3f} ms")
        parts.append(f"a_sync {r['sync_s'] * 1e3:.3f} ms")
    if BARRIER:
        parts.append(f"barrier {r['bar_s'] * 1e3:.3f} ms (count words {'match' if r['bar_ok'] else 'DIFFER'})")
    what = "landed" if BARRIER else "call return"
    print(f"  A load {tok}: {A_BYTES / 1e6:.3f} MB, " + ", ".join(parts)
          + f" -> {what} {r['landed_s'] * 1e3:.3f} ms = {A_BYTES / r['landed_s'] / 1e9:.3f} GB/s; {per}{more}",
          flush=True)

t = time.perf_counter()
runner.launch("arm", nonblock=False)
arm_s = time.perf_counter() - t
print(f"  arm launch {arm_s * 1e3:.3f} ms", flush=True)

# relay roles: stat_buf[5] counts relay starts; after arm() it must be 1 on the entry PEs and 0 elsewhere.
# A mismatch between the layout routes, the PE rule and the host ROIs would leave some column without x
# and block the y stream forever, so check before streaming anything.
NST = 8 if PACKED else 6
_st0 = np.zeros(n_pes * NST, dtype=np.uint32)
runner.memcpy_d2h(_st0, runner.get_id("stat_buf"), 0, 0, W, H, NST, streaming=False,
                  order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
_relay0 = _st0.reshape(NST, n_pes)[5].astype(np.int64)
_want0 = ENTRY.astype(np.int64)
if not np.array_equal(_relay0, _want0):
    _bad = np.flatnonzero(_relay0 != _want0)
    print(f"  RELAY CHECK FAILED: {len(_bad)} PEs differ; first " +
          ", ".join(f"({p // H},{p % H}) got {_relay0[p]} want {_want0[p]}" for p in _bad[:8]), flush=True)
    runner.stop()
    print(f"RESULT_STREAM_ABORT,{W},{H},x_bands={XB},relay_check=FAIL")
    raise SystemExit(1)
print(f"  relay check: relay started on exactly the {int(ENTRY.sum())} entry PEs ({XB} group(s)) -> OK", flush=True)


def solve():
    ta = time.perf_counter()
    for c0, r, wg, arr in x_parts:          # one streaming call per column group, into its entry row
        runner.memcpy_h2d(H2D_ID, arr, c0, r, wg, 1, C, streaming=True, order=ORD[args.x_order],
                          data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=not args.serial)
    tb = time.perf_counter()
    runner.memcpy_d2h(y_host, D2H_ID, W - 1, 0, 1, H, R, streaming=True, order=ORD[args.y_order],
                      data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
    tc = time.perf_counter()
    return tb - ta, tc - tb, tc - ta, y_from_host(y_host)


rows = []   # (x_call_s, y_call_s, solve_s, max_abs_err, ok)
for r in range(1 + args.reps):
    xs, ys, ss, y = solve()
    err = float(np.abs(y - y_expected).max()) if num_rows else 0.0
    ok = bool(np.allclose(y, y_expected, atol=1e-3, rtol=1e-3))
    rows.append((xs, ys, ss, err, ok))
    print(f"  solve {r}{' (first)' if r == 0 else ''}: x call {xs * 1e3:.3f} ms, y call {ys * 1e3:.3f} ms, "
          f"total {ss * 1e3:.3f} ms, max abs err {err:.3e} {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        bad = np.flatnonzero(~np.isclose(y, y_expected, atol=1e-3, rtol=1e-3))
        print(f"    {len(bad)} / {num_rows} rows wrong; first {bad[:8].tolist()}: got {y[bad[:8]].tolist()} "
              f"want {y_expected[bad[:8]].tolist()}", flush=True)

# per-PE stats and TSC stamps (copy mode; read after all solves so they do not perturb timing)
NTB = 24 if PACKED else 18
stat = np.zeros(n_pes * NST, dtype=np.uint32)
runner.memcpy_d2h(stat, runner.get_id("stat_buf"), 0, 0, W, H, NST, streaming=False,
                  order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
tb_raw = np.zeros(n_pes * NTB, dtype=np.uint32)
runner.memcpy_d2h(tb_raw, runner.get_id("time_buf_u16"), 0, 0, W, H, NTB, streaming=False,
                  order=MemcpyOrder.COL_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
runner.stop()

stat = stat.reshape(NST, n_pes).astype(np.int64)        # [field, px*H+py]
nsolve = 1 + args.reps
n_stream = sum(1 for m in MODES if m[1] == "s")
stat_ok = bool((stat[0] == nsolve).all() and (stat[1] == 0).all() and (stat[2] == count_expect).all()
               and (stat[4] == 1).all() and (stat[5][ENTRY] == nsolve + 1).all() and (stat[5][~ENTRY] == 0).all())
if PACKED:
    stat_ok = stat_ok and bool((stat[6] == n_stream).all() and (stat[7] == n_stream).all())
print(f"  PE stats: solves min {stat[0].min()} max {stat[0].max()} (want {nsolve}); cursor errors "
      f"{int(stat[1].sum())}; cursor==count on {int((stat[2] == count_expect).sum())}/{n_pes}; arm calls "
      f"{stat[4].min()}..{stat[4].max()}; relay ops on entry PEs {stat[5][ENTRY].min()}.."
      f"{stat[5][ENTRY].max()} (want {nsolve + 1}), elsewhere max {stat[5][~ENTRY].max() if (~ENTRY).any() else 0}"
      + (f"; A stream starts {stat[6].min()}..{stat[6].max()}, moves done {stat[7].min()}..{stat[7].max()} "
         f"(want {n_stream})" if PACKED else "") + f" -> {'OK' if stat_ok else 'BAD'}")
if not stat_ok:
    names = ("solves", "cursor_err", "cursor", "count", "arm", "relay", "a_start", "a_done")[:NST]
    for f_i, nm in enumerate(names):
        print(f"    {nm}: " + " ".join(f"({p // H},{p % H})={stat[f_i, p]}" for p in range(min(n_pes, 16))))

w = (tb_raw.reshape(NTB, n_pes).astype(np.int64) & 0xFFFF)
stamps = w[0::3] + (w[1::3] << 16) + (w[2::3] << 32)   # slot0 first,last,done; slot1 ...; [packed] a start, a done
tsc = {}
for s, nm in ((0, "first"), (1, "latest")):
    f_, l_, d_ = stamps[3 * s], stamps[3 * s + 1], stamps[3 * s + 2]
    tsc[nm] = (l_ - f_, d_ - l_, d_ - f_)
    xw, tail, tot = tsc[nm]
    bp = int(tot.argmax())
    print(f"  TSC {nm} solve (per PE, cycles): x window (first->last x value) max {int(xw.max()):,} "
          f"mean {xw.mean():,.0f}; tail (last x -> reduce op done) max {int(tail.max()):,}; total max "
          f"{int(tot.max()):,} at PE ({bp // H},{bp % H})")
if nsolve == 1:
    tsc["latest"] = tsc["first"]
_pe_px = np.arange(n_pes) // H
for nm in ("first", "latest"):            # x window per ingress group: uneven groups = shared channels / bad rows
    xw = tsc[nm][0]
    per = [int(xw[(_pe_px >= c0) & (_pe_px < c1)].max()) for c0, c1, _ in XGROUPS]
    print(f"  TSC {nm} solve x window per group (max cycles, {XB} group(s)): min {min(per):,} max {max(per):,}; "
          + " ".join(f"g{g}:r{XGROUPS[g][2]}={v:,}" for g, v in enumerate(per[:16])) + (" ..." if XB > 16 else ""))
a_win_max = 0
if PACKED and n_stream:
    aw = stamps[7] - stamps[6]
    a_win_max = int(aw.max())
    print(f"  TSC latest A stream (per PE, a_recv_start -> move done, cycles): max {a_win_max:,} mean {aw.mean():,.0f} "
          f"min {int(aw.min()):,}")

ok_all = all(r[4] for r in rows) and stat_ok and all(a["bar_ok"] in (None, True) for a in aloads)
status = "PASS" if ok_all else "FAIL"
first = rows[0]
rep = np.array([r[2] for r in rows[1:]]) if args.reps else np.array([first[2]])
xcall = np.array([r[0] for r in rows[1:]]) if args.reps else np.array([first[0]])
x_bytes, y_bytes = x_host.nbytes, y_host.nbytes
p0 = aloads[0]
a_s = p0["call_s"]
bar_s = p0["landed_s"] - p0["call_s"]          # a_sync + barrier (0 without barrier)
first_total = a_s + bar_s + arm_s + first[2]
print(f"  end to end ({p0['tok']}): A {a_s * 1e3:.3f} ms ({A_BYTES / 1e6:.3f} MB) + sync/barrier {bar_s * 1e3:.3f} ms "
      f"+ arm {arm_s * 1e3:.3f} ms + first solve {first[2] * 1e3:.3f} ms = {first_total * 1e3:.3f} ms; per solve with "
      f"A resident: min {rep.min() * 1e3:.3f} median {np.median(rep) * 1e3:.3f} ms (x {x_bytes / 1e6:.3f} MB in, "
      f"y {y_bytes / 1e6:.3f} MB out) -> {status}")
# RESULT_ALOAD,kernel,W,H,mode,A_MB,call_s,start_s,sync_s,bar_s,landed_s,GBps(landed or call),bar_ok,prep_s,
#   sum_call_s   (prep_s = untimed host band build; sum_call_s = sum of the individual memcpy call returns)
for a in aloads:
    print(f"RESULT_ALOAD,{'stream2' if PACKED else 'stream'},{W},{H},{a['tok']},{A_BYTES / 1e6:.3f},{a['call_s']:.5f},"
          f"{a['start_s']:.5f},{a['sync_s']:.5f},{a['bar_s']:.5f},{a['landed_s']:.5f},"
          f"{A_BYTES / a['landed_s'] / 1e9:.3f},{a['bar_ok']},{a['prep_s']:.5f},"
          f"{sum(c[4] for c in a['calls']):.5f}")
# RESULT_STREAM,W,H,nnz,max_nnz,A_s,A_MB,arm_s,first_solve_s,first_total_s,solve_min_s,solve_median_s,
#   xcall_min_s,x_MB,y_MB,reps,serial,x_order,y_order,tsc_first_total_max,tsc_latest_total_max,
#   tsc_latest_xwin_max,tsc_latest_tail_max,barrier,bar_s,x_bands,status   (barrier,bar_s added later;
#   x_bands after that)
#   A_s / bar_s / first_total use the FIRST a-mode; bar_s includes a_sync for a stream mode.
print(f"RESULT_STREAM,{W},{H},{int(nnz_counts.sum())},{max_nnz},{a_s:.5f},{A_BYTES / 1e6:.3f},{arm_s:.5f},"
      f"{first[2]:.5f},{first_total:.5f},{rep.min():.5f},{np.median(rep):.5f},{xcall.min():.5f},"
      f"{x_bytes / 1e6:.4f},{y_bytes / 1e6:.4f},{args.reps},{int(args.serial)},{args.x_order},{args.y_order},"
      f"{int(tsc['first'][2].max())},{int(tsc['latest'][2].max())},{int(tsc['latest'][0].max())},"
      f"{int(tsc['latest'][1].max())},{int(BARRIER)},{bar_s:.5f},{XB},{status}")
# same fields as run_test.py's RESULT_E2E (init_s = sync/barrier + arm launch, kernel_s = 0: compute overlaps the streams)
print(f"RESULT_E2E,{'ours-stream2' if PACKED else 'ours-stream'},{W},{H},{int(nnz_counts.sum())},{a_s:.5f},"
      f"{first[0]:.5f},{bar_s + arm_s:.5f},0.00000,{first[1]:.5f},{first_total:.5f},{rep.min():.5f},"
      f"{np.median(rep):.5f},{args.reps},{status}")
