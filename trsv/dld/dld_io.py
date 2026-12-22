"""
dld_io.py — the per-solve host I/O of a DLD build: which PEs the right-hand side goes to and the
outputs come from, as memcpy regions in PHYSICAL PE coordinates, and the index maps between host vectors and the
memcpy arrays. Host only (numpy, optionally io_native.so); run_dld_test.py drives the device with it,
test_io_host.py checks it against build_buffers / gather_y.

What the CS-3 link does (streambench link and pipe tests; docs/io_optimization.md):
  * a transfer runs at (number of memcpy channel bands its region covers) x 0.45-0.59 GB/s; 16 channels 7.1 GB/s.
    A region should therefore cover every band evenly: full PE columns. Rows-only regions use few channels.
  * the time is the bytes of the busiest band over that rate: every padded word costs like a useful one.
  * a blocking call adds 0.05-0.07 ms; nonblocking calls queue for free.
  * an H2D and a D2H that do not depend on each other overlap: K queued solves cost max(in, out) per solve, not the
    sum. Inside one solve they cannot overlap (the D2H of a PE waits for its H2D and its solve).

Arrays are COL_MAJOR, which is the order of the wire (PE row fastest, then PE column, then word):
    flat[(word * w + X) * h + Y]   for the PE at column X, row Y of a w x h region.
Half-precision I/O (compile_dld.py --io16, kernel IO16): the PE keeps f16 copies y_half / x_half, two values per
32-bit word. The memcpy arrays stay 32-bit words; value v of a PE is half v % 2 of its word v // 2, i.e. element
2 * (word index) + v % 2 of the array viewed as float16 (little endian: element 0 is the low half).
Layouts (logical = the plan's S x S class grid; class column c is device column cols[c]):
    square        physical (X, Y) = (c, r)
    aux columns   physical (X, Y) = (cols[c], r)           W x S device, auxiliary columns between class columns
    aux rows      physical (X, Y) = (r, cols[c])           the same turned by 90 degrees: S x W device
"""
import ctypes
import os
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property

import numpy as np

# The host permutation of a solve's vectors costs as much as the link if done naively (CS-3 worker, 1.65 M outputs
# in row order: 1.5 ms with numpy, where 8 Python threads gained nothing; a laptop gained 3x from them).
#   * io_native.so (io_native.c, build_io_native.sh): the same loops on a pthread pool, used when the file is there;
#   * else numpy fancy indexing, split over threads (it releases the GIL). `np.take(..., out=)` is 3x slower than
#     `a[idx]` and is not used.
try:
    _NCPU = len(os.sched_getaffinity(0))
except AttributeError:                                   # not on Linux
    _NCPU = os.cpu_count() or 1
_NT = max(1, min(8, _NCPU))
_POOL = ThreadPoolExecutor(_NT) if _NT > 1 else None
_PAR_MIN = 200_000                                       # below this a single call is as fast
_LIB = None
_COLS = False                                            # io_native.so has io_gather_cols_f32


def load_native(path=None):
    """Load io_native.so (next to this file by default); returns True if the native loops are in use."""
    global _LIB, _COLS
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "io_native.so")
    if not os.path.exists(path):
        return False
    try:
        lib = ctypes.CDLL(path)
    except OSError:
        return False
    P, I64, F = ctypes.c_void_p, ctypes.c_int64, ctypes.c_float
    try:
        lib.io_threads.argtypes, lib.io_threads.restype = [ctypes.c_int], ctypes.c_int
        lib.io_f16c.argtypes, lib.io_f16c.restype = [ctypes.c_int], ctypes.c_int
        lib.io_simd.argtypes, lib.io_simd.restype = [ctypes.c_int], ctypes.c_int
        lib.io_prefetch.argtypes, lib.io_prefetch.restype = [ctypes.c_int], ctypes.c_int
        lib.io_gather_f32.argtypes = lib.io_gather_h2f.argtypes = [P, P, I64, P, F]
        lib.io_gather_p24.argtypes = lib.io_gather_p21.argtypes = [P, P, I64, P, F]
        lib.io_gather_p24.restype = lib.io_gather_p21.restype = None
        lib.io_scatter_f32.argtypes = lib.io_scatter_f2h.argtypes = [P, P, I64, P]
        lib.io_permute_f32.argtypes = lib.io_permute_f2h.argtypes = [P, P, I64, P, P]
        for f in (lib.io_gather_f32, lib.io_gather_h2f, lib.io_scatter_f32, lib.io_scatter_f2h, lib.io_permute_f32,
                  lib.io_permute_f2h):
            f.restype = None
    except AttributeError:                               # a library built from an older io_native.c: numpy instead
        return False
    lib.io_threads(_NT)
    _LIB = lib
    try:                                                 # newer than some built libraries: optional
        lib.io_gather_cols_f32.argtypes = [P, P, I64, P, I64, I64]
        lib.io_gather_cols_f32.restype = None
        _COLS = True
    except AttributeError:
        _COLS = False
    return True


def set_threads(nt):
    """Force the thread count of the host pack / unpack (after calibrate): e.g. fewer threads for pipelined solves,
    where the runtime's channel threads want the CPUs too."""
    global _NT, _POOL
    _NT = max(1, int(nt))
    if _LIB is not None:
        _NT = max(1, min(_NT, _LIB.io_threads(_NT)))
    _POOL = ThreadPoolExecutor(_NT) if _NT > 1 else None
    return _NT


def f16c(on=-1):
    """1 if the native half -> float gather converts with F16C (x86-64); on = 0 / 1 switches it."""
    return int(_LIB.io_f16c(int(on))) if _LIB is not None else 0


def prefetch(dist=-1):
    """Elements the native gathers prefetch ahead (0 = off); dist >= 0 sets it."""
    return int(_LIB.io_prefetch(int(dist))) if _LIB is not None else 0


def simd(on=-1):
    """1 if the native decode of packed outputs uses AVX2 (x86-64); on = 0 / 1 switches it."""
    return int(_LIB.io_simd(int(on))) if _LIB is not None else 0


def _native_ok(*arrs):
    return _LIB is not None and all(a.flags.c_contiguous for a in arrs)


def _cuts(n):
    return [(n * i // _NT, n * (i + 1) // _NT) for i in range(_NT)]


def calibrate(n_idx, n_src, log=print, yp=0, fn=None, what="gather"):
    """Pick the thread count that gathers fastest on this host (the CS-3 worker gained nothing from 8 threads,
    a laptop gained 3x): times a random gather of n_idx values out of n_src with 1, 2, 4, 8, 16 (32)
    threads. fn: time this call instead (the caller's own pack, `what` names it in the log line): a DOWN solve packs
    more values than it unpacks, and a gather of a few thousand outputs times the same on every count."""
    global _NT, _POOL
    import time
    rng = np.random.default_rng(0)
    n_idx, n_src = int(max(1, n_idx)), int(max(2, n_src))
    src = rng.random(n_src, dtype=np.float32)
    idx = rng.integers(0, n_src, n_idx)
    out = np.zeros(n_idx, dtype=np.float32)
    if yp:
        # packed outputs: the decode is arithmetic, not memory: time that loop (it takes more threads than a gather)
        n16 = 2 * n_src
        src = (rng.random(n16 // 2, dtype=np.float32) + np.float32(0.5)).view(np.uint16)[:n16].copy()
        idx = (4 * ((rng.integers(0, max(1, n16 // (yp + 1) - 1), n_idx)) * (yp + 1)) + rng.integers(0, yp, n_idx)).astype(np.int64)
    ncpu = _NCPU
    best, res = None, []
    # 32 only with the native loops and on a host with CPUs to spare (the worker has 64: chr1's 9.2 M outputs took
    # 1.8 ms on 16 threads), and only if it is clearly faster
    for nt in (1, 2, 4, 8, 16) + ((32,) if (_LIB is not None and ncpu >= 64) else ()) \
            + ((48,) if (yp and _LIB is not None and ncpu >= 64) else ()):
        if nt > max(1, ncpu):
            break
        _NT = nt
        if _LIB is not None:
            if _LIB.io_threads(nt) < nt:
                break
        _POOL = ThreadPoolExecutor(nt) if nt > 1 else None
        ts = []
        for _ in range(5):
            t = time.perf_counter()
            if fn is not None:
                fn()
            elif yp:
                par_gather_pack(src, idx, out, 1.0, yp)
            else:
                par_gather(src, idx, out)
            ts.append(time.perf_counter() - t)
        res.append((nt, min(ts) * 1e3))
        if best is None or min(ts) < best[1] * (0.9 if nt > 16 else 1.0):
            best = (nt, min(ts))
    _NT = best[0]
    _POOL = ThreadPoolExecutor(_NT) if _NT > 1 else None
    if _LIB is not None:
        _LIB.io_threads(_NT)
    log(f"  host {what} of {n_idx:,} of {n_src:,} values ({'io_native.so' if _LIB is not None else 'numpy'}; "
        f"ms by threads, {ncpu} CPUs): "
        + ", ".join(f"{nt}: {ms:.3f}" for nt, ms in res) + f" -> {_NT} thread(s)")
    return _NT


def par_gather(src, idx, out, scale=1.0):
    """out[:] = src[idx] * scale   (src float32, or float16 converted to float32; out float32)"""
    n = len(idx)
    if (_native_ok(src, idx, out) and idx.dtype == np.int64 and out.dtype == np.float32
            and src.dtype in (np.float32, np.float16)):
        f = _LIB.io_gather_f32 if src.dtype == np.float32 else _LIB.io_gather_h2f
        f(src.ctypes.data, idx.ctypes.data, n, out.ctypes.data, float(scale))
        return out
    if _POOL is None or n < _PAR_MIN:
        out[:] = src[idx]
    else:
        list(_POOL.map(lambda ab: out.__setitem__(slice(ab[0], ab[1]), src[idx[ab[0]:ab[1]]]), _cuts(n)))
    if scale != 1.0:
        out *= np.float32(scale)
    return out


def par_gather_cols(src, idx, outs, step):
    """outs[q][:] = src[idx + q * step] for q < len(outs) (src, outs float32): several vectors stored interleaved
    (the Lanczos Ritz read: word t * SMP + j of each PE) in ONE pass over the samples, instead of one strided pass
    over the whole array per vector."""
    kk = len(outs)
    if (_COLS and _native_ok(src, idx, *outs) and idx.dtype == np.int64 and src.dtype == np.float32
            and all(o.dtype == np.float32 and len(o) == len(idx) for o in outs)):
        ptrs = (ctypes.c_void_p * kk)(*[o.ctypes.data for o in outs])
        _LIB.io_gather_cols_f32(src.ctypes.data, idx.ctypes.data, len(idx), ptrs, kk, int(step))
        return outs
    for q, o in enumerate(outs):
        par_gather(src[q * step:], idx, o)
    return outs


def unpack_bits(src16, code, yp):
    """Packed outputs -> the float32 bit patterns (numpy; the native loops do the same). code = 4 * (half-word index
    of the value's group) + position in the group; yp = 2: 24 bits per value, yp = 3: 21 bits per value. The low
    bits the PE dropped come back as their midpoint; a value whose kept bits are all zero stays zero."""
    i0, pos = code >> 2, (code & 3).astype(np.uint32)
    if yp == 2:
        o0, o1, o2 = (src16[i0 + j].astype(np.uint32) for j in range(3))
        bits = np.where(pos == 0, (o0 << 16) | (o1 & 0xFF00), ((o1 & 0xFF) << 24) | (o2 << 8)).astype(np.uint32)
        mid = np.uint32(0x80)
    else:
        hi = src16[i0 + pos].astype(np.uint32)
        o3 = src16[i0 + 3].astype(np.uint32)
        bits = ((hi << 16) | (((o3 >> (10 - 5 * pos)) & 31) << 11)).astype(np.uint32)
        mid = np.uint32(0x400)
    return np.where(bits != 0, bits | mid, 0).astype(np.uint32)


def par_gather_pack(src16, code, out, scale, yp):
    """out[:] = (packed values of src16 at code) * scale   (src16 uint16, out float32)"""
    if _native_ok(src16, code, out) and code.dtype == np.int64 and out.dtype == np.float32 and src16.dtype == np.uint16:
        (_LIB.io_gather_p24 if yp == 2 else _LIB.io_gather_p21)(src16.ctypes.data, code.ctypes.data, len(code),
                                                              out.ctypes.data, float(scale))
        return out
    out[:] = unpack_bits(src16, code, yp).view(np.float32)
    if scale != 1.0:
        out *= np.float32(scale)
    return out


def par_permute(dst, didx, vals, sidx):
    """dst[didx] = vals[sidx] (didx ascending, no repeats: every thread writes its own stretch of dst; dst float32,
    or float16: rounded to nearest even)"""
    n = len(didx)
    if (_native_ok(dst, didx, vals, sidx) and didx.dtype == np.int64 and sidx.dtype == np.int64
            and vals.dtype == np.float32 and dst.dtype in (np.float32, np.float16)):
        f = _LIB.io_permute_f32 if dst.dtype == np.float32 else _LIB.io_permute_f2h
        f(dst.ctypes.data, didx.ctypes.data, n, vals.ctypes.data, sidx.ctypes.data)
        return dst
    if _POOL is None or n < _PAR_MIN:
        dst[didx] = vals[sidx]
        return dst
    list(_POOL.map(lambda ab: dst.__setitem__(didx[ab[0]:ab[1]], vals[sidx[ab[0]:ab[1]]]), _cuts(n)))
    return dst


def par_scatter(dst, idx, vals):
    """dst[idx] = vals (idx has no repeats; dst float32, or float16: vals are rounded to nearest even)"""
    n = len(idx)
    if (_native_ok(dst, idx, vals) and idx.dtype == np.int64 and vals.dtype == np.float32
            and dst.dtype in (np.float32, np.float16)):
        f = _LIB.io_scatter_f32 if dst.dtype == np.float32 else _LIB.io_scatter_f2h
        f(dst.ctypes.data, idx.ctypes.data, n, vals.ctypes.data)
        return dst
    if _POOL is None or n < _PAR_MIN:
        dst[idx] = vals
        return dst
    list(_POOL.map(lambda ab: dst.__setitem__(idx[ab[0]:ab[1]], vals[ab[0]:ab[1]]), _cuts(n)))
    return dst


class DevIO:
    def __init__(self, pl, W=None, cols=None, turned=False, order=None, y_parts=None, channels=None, crop=True,
                 prepare_output_orders=True):
        # order: the layout of the host arrays of the per-solve transfers, memcpy's COL_MAJOR ("col": the wire
        # order, [word][PE column][PE row]) or ROW_MAJOR ("row": [PE row][PE column][word]). The caller's memcpy
        # keywords must name the same order (self.memcpy_order; check_mkw refuses the other one).
        #   CS-3: ROW_MAJOR reads are 5-17 % faster at 16 channels and about 10 % at 48 for one solve
        #   (a channel carries a band of PE rows and fills one contiguous block of the array), against the SDK's
        #   note. The gather into ascending ROW order then depends on the output homes: with round-robin homes it
        #   is slower from a ROW_MAJOR array (chr21: 0.51 ms against 0.37) and the gain is lost; with homes in row
        #   order (plan_dld y_order="natural") and for device-order outputs it costs the same.
        #   Default (None): "row" for a plan with y_order "natural", else "col".
        # y_parts: the y read of a solve issued as that many back-to-back reads of column ranges (every range covers
        # all PE rows, so all channels). On the CS-3 at 48 channels one read of 38.8 MB took 4.39 ms and four ranges
        # 3.61 ms (two ranges of an 11.4 MB read: -12 to -14 %; nothing at 6.8 MB, and nothing at 16 channels, where the
        # channels set the rate): the next range is on the wire while the host finishes the one before.
        #   Default (None): auto_y_parts(bytes of the read, channels) if `channels` is given, else 1.
        #   Packed outputs (plan io16 bit 2 / 3: 24 or 21 bits per value, kernel array y_pack): the values of a PE
        #   share words, so the PE's words must be contiguous in the array: ROW_MAJOR only.
        # mirror (compile_dld.py --mirror, kernel MIRROR): the operator's outputs are w_out at the x
        # homes, one value per sample in the slot of its input, so the y side IS the x side: the same region, words
        # and index map (the y array of an application is the x array of the next one, as with --same-homes).
        # UP's own outputs (y_local, the mutation rows) stay on the wafer.
        self.mirror = bool(getattr(pl, "mirror", False))
        _i16 = int(getattr(pl, "io16", 0))
        self.yp = 2 if _i16 & 4 else (3 if _i16 & 8 else 0)          # values per group of a packed transfer
        if order is None:
            order = "row" if (getattr(pl, "y_order", "plan") in ("natural", "xhome") or self.yp
                              or getattr(pl, "y_homes", "") == "paired" or self.mirror) else "col"
        assert not self.yp or order == "row", "packed outputs (y24 / y21): ROW_MAJOR arrays only"
        assert order in ("col", "row")
        self.order = order
        self.memcpy_order = "ROW_MAJOR" if order == "row" else "COL_MAJOR"
        S, K = pl.S, pl.K
        W = S if W is None else int(W)
        square = cols is None and W == S and not turned
        cols = np.arange(S, dtype=np.int64) if cols is None else np.asarray(cols, dtype=np.int64)
        assert len(cols) == S and int(cols.max()) < W
        self.S, self.W, self.turned = S, W, bool(turned)
        self.dev = (S, W) if turned else (W, S)                    # device rectangle (PE columns, PE rows)
        xc = int(getattr(pl, "x_cols", S))
        c0 = int(cols[0])                                           # leading auxiliary lanes hold nothing: skip them
        wx = int(cols[xc - 1]) + 1 - c0                             # device columns that hold b~
        wy = int(cols[S - 1]) + 1 - c0                              # ... and outputs (trailing auxiliary lanes skipped)
        assert not (turned and xc < S), "x in few logical columns = few PE rows on a turned layout (slow region)"
        self.c0 = c0
        # regions (x0, y0, w, h)
        self.xr = (0, c0, S, wx) if turned else (c0, 0, wx, S)
        self.yr = (0, c0, S, wy) if turned else (c0, 0, wy, S)
        # ... cut to the PE columns (PE rows when turned) that hold a home: balanced homes are dealt
        # round-robin from the first PE of a class's PE row, so when the busiest class has fewer rows than S the last
        # columns hold nothing. chr21 and chr1 (400,000 samples, 530 per class): the x region was 755 columns for
        # 530 used (mirror: w_out too). The kernel never reads x_local outside the homes (x_seg), so the PEs left out
        # need nothing; --y-range / --same-homes set their own regions below.
        # crop=False: the full width (the regions before; driver sequence letter 'f' for A/B runs)
        rows_ = np.arange(K, dtype=np.int64) if pl.src_rows is None else np.asarray(pl.src_rows, dtype=np.int64)
        self.crop = bool(crop)
        if crop:
            self.xr = self._crop(self.xr, cols[np.asarray(pl.x_pe)[rows_] // S])
            if not self.mirror:
                self.yr = self._crop(self.yr, cols[np.asarray(pl.y_pe) // S])
        # --y-range (dld_plan.output_range): every output home is in the PE columns of a class range: read those
        yrng = getattr(pl, "y_range", None)
        if yrng is not None:
            assert square, "--y-range: the square kernel only"
            self.yr = (c0 + int(yrng[0]), 0, int(yrng[1]), S)
        self.same_layout = False                       # set by operator_map (True with --same-homes)
        self.paired = getattr(pl, "x_homes", "") == "paired"       # --same-homes: what apply_iter needs
        # --same-homes (dld_plan.paired_homes): the inputs' homes are the outputs' homes: the same PE columns
        xrng = getattr(pl, "x_range", None)
        if xrng is not None:
            assert square, "--same-homes: the square kernel only"
            self.xr = (c0 + int(xrng[0]), 0, int(xrng[1]), S)
            # same homes over a range of PE rows (several words per PE): both regions cover only those rows
            rrng = getattr(pl, "xy_rows", None)
            if rrng is not None:
                self.xr = (self.xr[0], int(rrng[0]), self.xr[2], int(rrng[1]))
                self.yr = (self.yr[0], int(rrng[0]), self.yr[2], int(rrng[1]))
        if self.mirror:
            assert square and not _i16 and getattr(pl, "y_tail", None) is None and yrng is None and xrng is None, \
                "mirror: the square kernel, f32 I/O, one output region"
            self.yr = self.xr
        i16 = int(getattr(pl, "io16", 0))
        self.y16, self.x16 = bool(i16 & 1), bool(i16 & 2)
        self.x_sym, self.y_sym = ("x_half" if self.x16 else "x_local"), ("y_half" if self.y16 else "y_local")
        # words per PE on the link
        self.xL = (int(pl.MAX_X) + 1) // 2 if self.x16 else int(pl.MAX_X)
        self.yL = (int(pl.MAX_Y) + 1) // 2 if self.y16 else int(pl.MAX_Y)
        if self.mirror:
            self.y_sym, self.yL = "w_out", self.xL
        if self.yp:
            assert not self.y16 and square, "packed outputs: the square kernel, not together with f16 outputs"
            self.y_sym = "y_pack"
            self.yL = ((self.yp + 1) * (-(-int(pl.MAX_Y) // self.yp)) + 1) // 2
            self.y_bits = 24 if self.yp == 2 else 21
        else:
            self.y_bits = 16 if self.y16 else 32
        self.x_words = self.xL * self.xr[2] * self.xr[3]
        # two-region y read (compile_dld --y-tail): yL - 1 words from every PE of yr, the last word from the PE
        # columns of a class range only; the y array is the two transfers one after the other
        tail = getattr(pl, "y_tail", None)
        self.yt, self.yL_head = None, self.yL
        if tail is not None and len(tail) > 2 and int(tail[2]) != self.yL:
            tail = None                 # the swaps left every PE with fewer words than before: one region is enough
        if tail is not None:
            assert square, "--y-tail: the square kernel only"
            assert not self.yp, "--y-tail: not with packed outputs"
            a0, k = int(tail[0]), int(tail[1])
            self.yt = (c0 + a0, 0, k, S)
            self.yL_head = self.yL - 1
            self.y_tail_sym = "yh_tail" if self.y16 else "y_tail"
        self.y_head_words = self.yL_head * self.yr[2] * self.yr[3]
        # column ranges of the head read: (first column of the range in the region, columns, first word in the array)
        if y_parts is None:
            y_parts = self.auto_y_parts(4 * self.y_head_words, channels) if channels else 1
        if self.mirror:
            y_parts = 1                     # column ranges would change the array's layout away from the x array's
        m = max(1, min(int(y_parts), self.yr[2]))
        ed = [self.yr[2] * i // m for i in range(m + 1)]
        per_col = self.yL_head * self.yr[3]
        self.y_parts = [(ed[i], ed[i + 1] - ed[i], ed[i] * per_col) for i in range(m)]
        self._y_edges = np.asarray(ed, dtype=np.int64)
        self.y_words = self.y_head_words + (self.yt[2] * self.yt[3] if self.yt else 0)
        # right-hand side: the rows that carry b, and where each one goes
        rows = np.arange(K, dtype=np.int64) if pl.src_rows is None else np.asarray(pl.src_rows, dtype=np.int64)
        self.x_rows = rows
        self.x_dst = self._flat(pl.x_idx[rows], cols[pl.x_pe[rows] // S], pl.x_pe[rows] % S, self.xr, self.x16,
                                L=self.xL)
        assert len(np.unique(self.x_dst)) == len(rows)
        # the same map with ascending destinations (and where each one comes from): what pack_x uses
        self.x_from = np.argsort(self.x_dst, kind="stable").astype(np.int64)
        self.x_dst_sorted = np.ascontiguousarray(self.x_dst[self.x_from])
        assert len(rows) == 0 or int(self.x_dst.max()) < self.x_words * (2 if self.x16 else 1)
        # outputs: pl.y_sel order (mirror: the samples, self.x_rows order, at their x homes)
        self.y_rows = rows if self.mirror else pl.y_sel
        if self.mirror:
            self.y_src = self.x_dst
        elif self.yp:
            # code = 4 * (half-word index of the value's group in the array) + position in the group
            v = np.asarray(getattr(pl, "y_slot", pl.y_local_idx), dtype=np.int64)
            pe0 = self._flat(np.zeros(len(v), dtype=np.int64), cols[pl.y_pe // S], pl.y_pe % S, self.yr, L=self.yL,
                             parts=self.y_parts)
            self.y_src = (4 * (2 * pe0 + (self.yp + 1) * (v // self.yp)) + v % self.yp).astype(np.int64)
            assert len(v) == 0 or int((self.y_src >> 2).max()) + self.yp < 2 * self.y_words
        else:
            self.y_src = self._flat_y(getattr(pl, "y_slot", pl.y_local_idx), cols[pl.y_pe // S], pl.y_pe % S)
            assert len(self.y_src) == 0 or int(self.y_src.max()) < self.y_words * (2 if self.y16 else 1)
        self.x_useful, self.y_useful = len(rows), len(self.y_rows)
        # the full-precision outputs (y_local, MAX_Y words) stay on the PE also with half-precision I/O: their map,
        # for the check y_half == f16(y_local)
        if self.mirror:
            self.yL_full = self.xL
            self.y_src_full = self._flat(pl.x_idx[rows], cols[pl.x_pe[rows] // S], pl.x_pe[rows] % S, self.yr,
                                         order="col")
        else:
            self.yL_full = int(pl.MAX_Y)
            self.y_src_full = self._flat(getattr(pl, "y_slot", pl.y_local_idx), cols[pl.y_pe // S], pl.y_pe % S,
                                         self.yr, order="col")
        # batched launch (kernel NB > 1, compile_dld --batch): NB right-hand sides in one x array (per PE: NB blocks
        # of xL words), NB results in one y array. Element of right-hand side k = that of right-hand side 0 + k * step.
        self.NB = int(getattr(pl, "NB", 1))
        if self.NB > 1:
            assert not (self.x16 or self.y16 or self.yp) and self.yt is None, "--batch: f32 I/O, one y region"
            nb = self.NB
            self.xbL, self.ybL = nb * self.xL, nb * self.yL
            self.xb_words = self.xbL * self.xr[2] * self.xr[3]
            self.yb_words = self.ybL * self.yr[2] * self.yr[3]
            xd = self._flat(pl.x_idx[rows], cols[pl.x_pe[rows] // S], pl.x_pe[rows] % S, self.xr, L=self.xbL)
            self.xb_from = np.argsort(xd, kind="stable").astype(np.int64)
            xs = np.ascontiguousarray(xd[self.xb_from])
            xstep = self.xL if order == "row" else self.xL * self.xr[2] * self.xr[3]
            self.xb_dst = [xs + k * xstep for k in range(nb)]
            if self.mirror:                  # w_out's NB blocks follow x_local's: result k of sample j = its input
                yd, ysel = xd, np.asarray(rows)
            else:
                yd = self._flat(getattr(pl, "y_slot", pl.y_local_idx), cols[pl.y_pe // S], pl.y_pe % S, self.yr,
                                L=self.ybL)
                ysel = np.asarray(pl.y_sel)
            ystep = self.yL if order == "row" else self.yL * self.yr[2] * self.yr[3]
            self.yb_src = {
                "plan": [yd + k * ystep for k in range(nb)],
                "dev": [np.sort(yd) + k * ystep for k in range(nb)],
                "nat": [yd[np.argsort(ysel, kind="stable")] + k * ystep for k in range(nb)]}
            assert int(self.xb_dst[-1].max(initial=0)) < self.xb_words and int(self.yb_src["plan"][-1].max(initial=0)) < self.yb_words
        # Benchmark callers time repeated unpacking after constructor setup. Query
        # and PCA callers opt out because their outputs use the plan's own maps.
        if prepare_output_orders:
            _ = self._device_outputs, self._natural_outputs

    def _ordered_outputs(self, key):
        order = np.argsort(key, kind="stable")
        return self.y_src[order], np.asarray(self.y_rows)[order]

    @cached_property
    def _device_outputs(self):
        return self._ordered_outputs(self.y_src)

    @cached_property
    def _natural_outputs(self):
        return self._ordered_outputs(self.y_rows)

    @property
    def y_src_dev(self):
        return self._device_outputs[0]

    @property
    def y_rows_dev(self):
        return self._device_outputs[1]

    @property
    def y_src_nat(self):
        return self._natural_outputs[0]

    @property
    def y_rows_nat(self):
        return self._natural_outputs[1]

    def _crop(self, region, c_dev):
        """region cut to the device columns (turned: rows) c_dev that hold homes; full height (width) kept."""
        if len(c_dev) == 0:
            return region
        lo, hi = int(np.min(c_dev)), int(np.max(c_dev)) + 1
        return (region[0], lo, region[2], hi - lo) if self.turned else (lo, region[1], hi - lo, region[3])

    def _flat(self, val, c_dev, r, region, half=False, order=None, L=None, parts=None):
        """Element of the memcpy array that holds value number `val` of the PE: a word, or with half-precision I/O
        a float16 element of the array viewed as float16. L: words per PE of the transfer (ROW_MAJOR needs it)."""
        _x0, _y0, w, h = region
        X, Y = (r - _x0, c_dev - _y0) if self.turned else (c_dev - _x0, r - _y0)
        assert (X >= 0).all() and (Y >= 0).all() and (X < w).all() and (Y < h).all(), "a home lies outside its region"
        val = np.asarray(val, dtype=np.int64)
        word = val // 2 if half else val
        off = 0
        if parts is not None and len(parts) > 1:                  # the read is issued as column ranges
            pi_ = np.searchsorted(self._y_edges, X, side="right") - 1
            X = X - self._y_edges[pi_]
            w = (self._y_edges[1:] - self._y_edges[:-1])[pi_]
            off = self._y_edges[pi_] * (L * h)
        if (self.order if order is None else order) == "row":
            assert L is not None and (len(word) == 0 or int(word.max()) < L)
            widx = off + (Y * w + X) * L + word                   # [PE row][PE column][word]
        else:
            widx = off + (word * w + X) * h + Y                   # [word][PE column][PE row]
        return ((2 * widx + val % 2) if half else widx).astype(np.int64)

    def _flat_y(self, val, c_dev, r):
        """Element of the y array (one region, or head + tail) that holds output number `val` of the PE."""
        if self.yt is None:
            return self._flat(val, c_dev, r, self.yr, self.y16, L=self.yL, parts=self.y_parts)
        val = np.asarray(val, dtype=np.int64)
        per = 2 if self.y16 else 1
        word = val // per
        in_tail = word >= self.yL_head
        assert int(word.max()) < self.yL
        x0, _y0, k, h = self.yt
        X = c_dev - x0
        assert ((X[in_tail] >= 0) & (X[in_tail] < k)).all(), "an output in the last word lies outside the tail range"
        out = np.empty(len(val), dtype=np.int64)
        out[~in_tail] = self._flat(val[~in_tail], c_dev[~in_tail], r[~in_tail], self.yr, self.y16, L=self.yL_head,
                                   parts=self.y_parts)
        if self.order == "row":                                            # word of the tail transfer (1 word per PE)
            tw = self.y_head_words + r[in_tail] * k + X[in_tail]
        else:
            tw = self.y_head_words + X[in_tail] * h + r[in_tail]
        out[in_tail] = (2 * tw + val[in_tail] % 2) if self.y16 else tw
        return out

    @staticmethod
    def auto_y_parts(y_bytes, channels):
        """Column ranges for a y read of y_bytes, one solve at a time (CS-3): ranges of at least 5 MB,
        at most 4, and only past 16 channels (at 16 the channels set the rate and a split gains nothing)."""
        return 1 if int(channels) <= 16 else max(1, min(4, int(y_bytes) // 5_000_000))

    def check_mkw(self, mkw):
        """The caller's memcpy keywords must name this object's array order: with the other order the transfer
        succeeds and the values land permuted."""
        o = mkw.get("order")
        nm = getattr(o, "name", None) or str(o).split(".")[-1]
        assert nm == self.memcpy_order, f"memcpy order {nm} given to a DevIO built for {self.memcpy_order}"

    def d2h_y(self, runner, ybuf, y_id, mkw, nonblock=True, yt_id=None):
        """The y read of one solve into ybuf (from new_y()): one call per column range (y_parts), plus one for a
        tail. Returns the handles."""
        self.check_mkw(mkw)
        x0, y0, _w, h = self.yr
        per_col = self.yL_head * h
        hs = [runner.memcpy_d2h(ybuf[o:o + wp * per_col], y_id, x0 + e, y0, wp, h, self.yL_head, nonblock=nonblock,
                                **mkw) for e, wp, o in self.y_parts]
        if self.yt is not None:
            if yt_id is None:
                yt_id = runner.get_id(self.y_tail_sym)
            hs.append(runner.memcpy_d2h(ybuf[self.y_head_words:], yt_id, *self.yt, 1, nonblock=nonblock, **mkw))
        return hs

    # ---- host vectors <-> memcpy arrays ----
    def new_x(self):
        return np.zeros(self.x_words, dtype=np.uint32 if self.x16 else np.float32)

    def new_y(self):
        return np.zeros(self.y_words, dtype=np.uint32 if (self.y16 or self.yp) else np.float32)

    def pack_x(self, vals, out):
        """vals: b~ on self.x_rows (float32, that order) -> the x region array (padding stays zero).
        Half-precision x: the values are rounded to float16 here."""
        vals = np.ascontiguousarray(vals, dtype=np.float32)
        par_permute(out.view(np.float16) if self.x16 else out, self.x_dst_sorted, vals, self.x_from)
        return out

    def pack_x_full(self, bt, out):
        """bt: b~ on all K rows."""
        return self.pack_x(np.asarray(bt, dtype=np.float32)[self.x_rows], out)

    def unpack_y(self, ydev, out=None, scale=1.0):
        """The y region array -> x at the output rows self.y_rows (the plan's pl.y_sel order), times `scale`."""
        return self._gather(ydev, self.y_src, out, scale)

    def unpack_y_nat(self, ydev, out=None, scale=1.0):
        """The y region array -> x at the output rows in ascending row order (self.y_rows_nat)."""
        return self._gather(ydev, self.y_src_nat, out, scale)

    def unpack_y_dev(self, ydev, out=None, scale=1.0):
        """The y region array -> x at the output rows self.y_rows_dev (device order: the cheap gather)."""
        return self._gather(ydev, self.y_src_dev, out, scale)

    def _gather(self, ydev, idx, out, scale=1.0):
        if out is None:
            out = np.empty(len(idx), dtype=np.float32)
        if self.yp:
            return par_gather_pack(ydev.view(np.uint16), idx, out, scale, self.yp)
        src = ydev.view(np.float16) if self.y16 else ydev
        return par_gather(src, idx, out, scale)              # float16 -> float32 on the way

    # one word of a D2H copy from one PE of a row: the PEs of a row send one word each in turn (CS-3:
    # a row alone delivers 78-82 MB/s)
    ROW_WORD_CYCLES = 42

    def row_read_cycles(self):
        """Cycles a PE row needs to hand its outputs to the mux (the y read of one solve)."""
        return self.ROW_WORD_CYCLES * self.yr[2] * self.yL_head

    def can_queue(self, kernel_cycles):
        """True if queued solves keep every PE row in ONE solve at a time: a row gets the next solve when all its
        PEs have finished and been read, and the other rows finish within one kernel time, so a row read that
        takes at least as long as the kernel is enough (chr21: 95 k against 49 k cycles; chr1: 539 k against
        131 k). False means a row can start solve k + 1 while others are still in solve k (DOWN: 32 k against
        81 k): the kernel's streams are consumed in order by fixed-length receives and 160 queued DOWN solves
        were correct on the wafer, so this is information, not a limit; solve_queued(queue=False) is there for a
        caller who wants one solve on the wafer at a time."""
        return self.row_read_cycles() >= int(kernel_cycles)

    # ---- K independent right-hand sides, everything queued (what an application calls) ----
    def solve_queued(self, runner, x_id, y_id, bs, outs, xbufs, ybufs, mkw, scales=None, order="nat",
                     launch="dld_solve", queue=True):
        """Solve for the right-hand sides bs[k] (b~ on self.x_rows, float32) and write the outputs to outs[k].

        Every device call is nonblocking and issued at once, so the link never waits for the host: solve k + 1 is
        packed while the link carries solve k, and solve k is unpacked as soon as its D2H is done, while the later
        ones are still on the link. Only for right-hand sides that do not depend on each other's results.
          runner       the SdkRuntime (loaded and running, tables in place)
          x_id, y_id   runner.get_id(self.x_sym), runner.get_id(self.y_sym)
          xbufs, ybufs len(bs) arrays from new_x() / new_y(): they must stay alive until this returns
          mkw          the memcpy keywords (streaming=False, order=MemcpyOrder.<self.memcpy_order>,
                       data_type=MEMCPY_32BIT)
          scales       per right-hand side factor applied to the outputs (1 / the scale given to b for --io16 y)
          order        "nat" (ascending row number, self.y_rows_nat), "dev" (self.y_rows_dev), "plan" (self.y_rows)
          queue        False: the x of solve k + 1 is sent only when the y of solve k is in (one solve on the
                       wafer at a time; the host work still overlaps the link)
        """
        self.check_mkw(mkw)
        names = {"nat": "y_src_nat", "dev": "y_src_dev", "plan": "y_src"}
        idx = getattr(self, names[order])
        yt_id = runner.get_id(self.y_tail_sym) if self.yt is not None else None
        hx, hy = [], []
        for k, b in enumerate(bs):
            self.pack_x(b, xbufs[k])
            if not queue and k > 0:                      # one solve on the wafer at a time
                for h_ in hy[k - 1]:
                    runner.task_wait(h_)
            hx.append(runner.memcpy_h2d(x_id, xbufs[k], *self.xr, self.xL, nonblock=True, **mkw))
            runner.launch(launch, nonblock=True)
            hy.append(self.d2h_y(runner, ybufs[k], y_id, mkw, True, yt_id))
            if not queue and k > 0:                      # unpack the solve before while this one is on the link
                self._gather(ybufs[k - 1], idx, outs[k - 1], 1.0 if scales is None else scales[k - 1])
        for k in range(len(bs)):
            if not queue and k < len(bs) - 1:
                continue
            for h_ in hy[k]:
                runner.task_wait(h_)
            self._gather(ybufs[k], idx, outs[k], 1.0 if scales is None else scales[k])
        return outs

    # ---- one caller applying an operator again and again (the fused G D Gᵀ: outputs on the inputs' index set) ----
    def operator_map(self, out_row_of_input):
        """(didx, sidx) for par_permute(x_next, didx, ybuf, sidx): input j of the NEXT application (the row
        self.x_rows[j]) is the output at system row out_row_of_input[j] of this one.

        A caller whose next input depends on this output (Lanczos, power iteration) cannot queue solves, so its
        host work is in series with the link: unpack (y array -> row order), its own arithmetic, pack (row order ->
        x array): 0.3-0.4 ms on chr21 beside 0.75-0.83 ms of link and kernel. If the caller keeps its vectors in the
        x array's layout instead (padding slots are zero: dot products and axpys do not see them), the H2D takes
        the vector as it is and the D2H is followed by ONE pass, y array -> x array, in place of unpack + pack.
        f32 inputs and outputs, no y tail."""
        assert not (self.x16 or self.y16 or self.yp) and self.yt is None, "operator_map: f32 in and out, no y tail"
        yr = np.asarray(self.y_rows, dtype=np.int64)
        o = np.argsort(yr, kind="stable")
        want = np.asarray(out_row_of_input, dtype=np.int64)
        assert len(want) == len(self.x_rows)
        pos = np.searchsorted(yr[o], want)
        assert (pos < len(yr)).all() and (yr[o][pos] == want).all(), "an input's output row is not an output"
        ysrc = np.asarray(self.y_src, dtype=np.int64)[o][pos]        # y array position of the output of input j
        sidx = np.ascontiguousarray(ysrc[self.x_from])
        # --same-homes: the two regions are one rectangle and every sample has the same place in both arrays: the
        # y array of an application IS the x array of the next (no pass; the PEs without a sample hold zero in both)
        self.same_layout = bool(self.xr == self.yr and self.xL == self.yL and self.x_words == self.y_words
                                and (sidx == self.x_dst_sorted).all())
        return self.x_dst_sorted, sidx

    def apply_device(self, runner, x_id, y_id, xcur, ybuf, xnext, opmap, mkw, launch="dld_solve"):
        """One application for a caller in the x array's layout: xcur (new_x() layout) in, xnext out; ybuf from
        new_y(). Returns xnext. xnext's padding slots are never written (they stay zero)."""
        self.check_mkw(mkw)
        h = runner.memcpy_h2d(x_id, xcur, *self.xr, self.xL, nonblock=True, **mkw)
        runner.launch(launch, nonblock=True)
        hy = self.d2h_y(runner, ybuf, y_id, mkw, True)
        for h_ in [h] + hy:
            runner.task_wait(h_)
        par_permute(xnext, opmap[0], ybuf, opmap[1])
        return xnext

    # ---- m applications in ONE launch, each on the result of the one before (kernel dld_iter; --same-homes) ----
    @staticmethod
    def f32_halves(v):
        """(low, high) 16-bit halves of a float32: how dld_iter takes its two f32 parameters."""
        b = int(np.asarray(v, dtype=np.float32).view(np.uint32))
        return np.uint16(b & 0xFFFF), np.uint16(b >> 16)

    def new_yi(self, m):
        """The y array of an iterated launch read in full: [PE row][PE column][m blocks of W words], block j =
        v_{m-j} (W = the words per PE of one application: 1, or --same-words)."""
        return np.zeros(int(m) * self.yL * self.yr[2] * self.yr[3], dtype=np.float32)

    def apply_iter(self, runner, x_id, y_id, xbuf, ybuf, m, mkw, sigma=1.0, theta=0.0, wait=True):
        """v_k = sigma * (A v_{k-1} - theta * v_{k-1}), k = 1 .. m, in one launch: the H2D of v_0 (xbuf, new_x()
        layout), `dld_iter`, and one D2H. ybuf = new_y(): v_m alone (one word per PE, the same layout as xbuf, so
        it can be the xbuf of the next launch); ybuf = new_yi(m): all m results (word j of a PE = v_{m-j}).
        Between two applications nothing leaves the wafer: with --same-homes the output of a sample is on the PE
        that reads its next input. sigma keeps f32 in range (choose about 1 / the operator's norm); theta shifts
        the operator. 1 <= m <= the kernel's NB (compile_dld.py --batch). Returns the task handles."""
        self.check_mkw(mkw)
        assert (getattr(self, "paired", False) or self.mirror) and self.xr == self.yr and self.xL == self.yL, \
            "apply_iter: a kernel built with --same-homes or --mirror (f32 I/O)"
        assert self.memcpy_order == "ROW_MAJOR" and 1 <= int(m) <= max(1, self.NB), (m, self.NB)
        L = len(ybuf) // (self.yr[2] * self.yr[3])          # W words (v_m) or m * W (all of them)
        assert L in (self.yL, int(m) * self.yL) and len(ybuf) == L * self.yr[2] * self.yr[3]
        h = runner.memcpy_h2d(x_id, xbuf, *self.xr, self.xL, nonblock=True, **mkw)
        runner.launch("dld_iter", np.uint16(m), *self.f32_halves(sigma), *self.f32_halves(theta), nonblock=True)
        hy = runner.memcpy_d2h(ybuf, y_id, *self.yr, L, nonblock=True, **mkw)
        if wait:
            runner.task_wait(h)
            runner.task_wait(hy)
        return [h, hy]

    # ---- batched launch: NB right-hand sides per H2D / launch / D2H (kernel dld_batch) ----
    def new_xb(self):
        return np.zeros(self.xb_words, dtype=np.float32)

    def new_yb(self):
        return np.zeros(self.yb_words, dtype=np.float32)

    def pack_xb(self, vals, out):
        """vals: NB arrays of b~ on self.x_rows -> the x array of one batch."""
        assert len(vals) == self.NB, f"a batch is {self.NB} right-hand sides (pad with zero vectors)"
        for k, v in enumerate(vals):
            par_permute(out, self.xb_dst[k], np.ascontiguousarray(v, dtype=np.float32), self.xb_from)
        return out

    def unpack_yb(self, ybuf, outs, scales=None, order="nat"):
        """The y array of one batch -> outs[k] (NB arrays), in the given order of the output rows."""
        idx = self.yb_src[order]
        for k in range(self.NB):
            par_gather(ybuf, idx[k], outs[k], 1.0 if scales is None else scales[k])
        return outs

    def solve_batched(self, runner, x_id, y_id, bs, outs, xbufs, ybufs, mkw, scales=None, order="nat",
                      launch="dld_batch"):
        """solve_queued for a kernel built with --batch NB: the right-hand sides go NB at a time (len(bs) a multiple
        of NB; pad with zero vectors), one H2D, one launch and one D2H per NB of them, everything nonblocking.
        xbufs, ybufs: len(bs) / NB arrays from new_xb() / new_yb(). A transfer has a fixed cost of 0.1-0.2 ms, so
        this pays for small transfers (the fused operator); with large ones the bytes set the time either way."""
        self.check_mkw(mkw)
        nb = self.NB
        assert nb > 1 and len(bs) % nb == 0
        hy = []
        for j in range(len(bs) // nb):
            self.pack_xb(bs[j * nb:(j + 1) * nb], xbufs[j])
            runner.memcpy_h2d(x_id, xbufs[j], *self.xr, self.xbL, nonblock=True, **mkw)
            runner.launch(launch, nonblock=True)
            hy.append(runner.memcpy_d2h(ybufs[j], y_id, *self.yr, self.ybL, nonblock=True, **mkw))
        for j, h_ in enumerate(hy):
            runner.task_wait(h_)
            self.unpack_yb(ybufs[j], outs[j * nb:(j + 1) * nb], None if scales is None else scales[j * nb:(j + 1) * nb],
                           order)
        return outs

    def describe(self):
        mb = lambda words: words * 4e-6                                                      # noqa: E731
        return (f"  per-solve I/O regions (x0, y0, w, h), device {self.dev[0]} x {self.dev[1]} PEs"
                f"{' (turned)' if self.turned else ''}"
                f"{'; half precision: ' + '+'.join(n for n, on in (('x', self.x16), ('y', self.y16)) if on) if (self.x16 or self.y16) else ''}"
                f"{('; outputs packed, ' + str(self.y_bits) + ' bits per value') if self.yp else ''}:\n"
                f"    x in : {self.xr} x {self.xL} word(s) = {mb(self.x_words):.3f} MB for {mb(self.x_useful):.3f} MB "
                f"of b ({self.x_words / max(1, self.x_useful):.2f}x)\n"
                f"    y out{' (w_out at the x homes)' if self.mirror else ''}: {self.yr} x {self.yL_head} word(s)"
                f"{(' in ' + str(len(self.y_parts)) + ' column ranges') if len(self.y_parts) > 1 else ''}"
                f"{(' + ' + str(self.yt) + ' x 1 word (tail)') if self.yt else ''} = {mb(self.y_words):.3f} MB for "
                f"{mb(self.y_useful):.3f} MB of outputs ({self.y_words / max(1, self.y_useful):.2f}x)")
