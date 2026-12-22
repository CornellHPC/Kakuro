"""run_mb.py --name out [--modes 1,2,...] [--ns 256,512]: mapbench driver (cs_python, simulator or CS-3).
Each (mode, n): fresh tables and arrays (seeded), launch run_mode, read acc / buf / times, compare with a float32
emulation of the callback (sequential, in table order), print cycles; then cycles per element = slope over the ns.
Prints one RESULT_MB,<mode>,<name>,<slope>,<intercept>,<cycles at each n>,PASS|FAIL line per mode."""
import argparse, numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="out")
ap.add_argument("--cmaddr", default=None)
ap.add_argument("--modes", default=",".join(str(m) for m in list(range(1, 21)) + [21, 23, 25]))
ap.add_argument("--ns", default="256,512")
ap.add_argument("--N", type=int, default=512)
ap.add_argument("--NA", type=int, default=1024)
args = ap.parse_args()
N, NA = args.N, args.NA
NB = NA
NAMES = {1: "scatter_add_pk", 3: "scatter_fma_pk", 5: "loc_add", 7: "loc_fma", 9: "gather_add_pk", 11: "gather_fma_pk",
         13: "scatter_store", 15: "scatter_store16", 17: "gather_slot32", 19: "gather_slot16"}
f32 = np.float32


def emulate(mode, n, slot, pos, val, acc, buf):
    a, b = acc.copy(), buf.copy()
    base = {21: 1, 23: 3, 25: 9, 31: 1, 32: 1}.get(mode, mode - (mode + 1) % 2)   # odd = today, even = byte offsets: same result
    for k in range(n):
        s, p, v = slot[k], pos[k], val[k]
        if base == 1:   a[s] = f32(a[s] + b[p])
        elif base == 3: a[s] = f32(a[s] + f32(v * b[p]))
        elif base == 5: b[s] = f32(b[s] + b[p])
        elif base == 7: b[s] = f32(b[s] + f32(v * b[p]))
        elif base == 9: b[p] = f32(b[p] + a[s])
        elif base == 11: b[p] = f32(b[p] + f32(v * a[s]))
        elif base in (13, 15): a[p] = v
    if base in (17, 19):
        a[:n] = b[pos[:n]]
    return a, b


rt = SdkRuntime(args.name, cmaddr=args.cmaddr, suppress_simfab_trace=True)
rt.load(); rt.run()
sym = {k: rt.get_id(k) for k in ("cfg", "pk", "pku", "rci", "rc", "pos", "posb", "val", "acc", "buf", "times")}
kw = dict(streaming=False, order=MemcpyOrder.ROW_MAJOR, data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)


def h2d(name, a):
    rt.memcpy_h2d(sym[name], np.ascontiguousarray(a), 0, 0, 1, 1, len(a), **kw)


def d2h(name, L, dt):
    o = np.zeros(L, dtype=dt)
    rt.memcpy_d2h(o, sym[name], 0, 0, 1, 1, L, **kw)
    return o


rng = np.random.default_rng(5)
slot = rng.integers(0, NA, N).astype(np.int64)
pos = rng.integers(0, NA, N).astype(np.int64)
slot[1::2] = np.where(slot[1::2] == slot[0::2], (slot[0::2] + 1) % NA, slot[1::2])   # modes 31/32: a pair's slots differ
val = rng.standard_normal(N).astype(f32)
h2d("pk", (slot | (pos << 16)).astype(np.int32))
h2d("pku", (slot | (pos << 16)).astype(np.uint32))
h2d("rc", ((slot << 2) | (pos << 18)).astype(np.uint32))
h2d("rci", ((slot << 2) | (pos << 18)).astype(np.uint32).view(np.int32))
h2d("pos", pos.astype(np.int32))
h2d("posb", (pos << 2).astype(np.int32))
h2d("val", val)
h2d("cfg", np.array([99, N, 0, 0], np.uint32)); rt.launch("run_mode", nonblock=False)    # u16 tables from pos / posb

ns = [int(x) for x in args.ns.split(",")]
for mode in [int(m) for m in args.modes.split(",")]:
    cyc, ok = [], True
    for n in ns:
        acc = rng.standard_normal(NA).astype(f32)
        buf = rng.standard_normal(NB).astype(f32)
        h2d("acc", acc); h2d("buf", buf)
        h2d("cfg", np.array([mode, n, 0, 0], np.uint32))
        rt.launch("run_mode", nonblock=False)
        a, b = d2h("acc", NA, f32), d2h("buf", NB, f32)
        t = d2h("times", 8, np.uint32).astype(np.int64) & 0xFFFF
        c = (t[3] | (t[4] << 16) | (t[5] << 32)) - (t[0] | (t[1] << 16) | (t[2] << 32))
        ea, eb = emulate(mode, n, slot, pos, val, acc, buf)
        good = np.array_equal(a, ea) and np.array_equal(b, eb)
        if not good:
            print(f"  mode {mode} n {n}: acc diffs {int((a != ea).sum())}, buf diffs {int((b != eb).sum())}")
        ok &= good
        cyc.append(int(c))
    slope = (cyc[-1] - cyc[0]) / (ns[-1] - ns[0])
    icpt = cyc[0] - slope * ns[0]
    nm = {31: "scatter_add_b2seq", 32: "scatter_add_b2ld"}[mode] if mode > 30 else ((NAMES[{21: 1, 23: 3, 25: 9}[mode]] + "_bi") if mode > 20 else NAMES[mode - (mode + 1) % 2] + ("" if mode % 2 else "_b"))
    print(f"RESULT_MB,{mode},{nm},{slope:.3f},{icpt:.1f}," + ",".join(map(str, cyc)) + f",{'PASS' if ok else 'FAIL'}",
          flush=True)
rt.stop()
