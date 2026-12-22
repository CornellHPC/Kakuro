#!/usr/bin/env python3
"""emu.py <name> [--S 16] [--chunk 0] [--classes tail|cyclic] — correctness of a small instance on the host emulator.

The instance is a file of prep.py (a small lap2d factor, or `--head M` = the leading block of an IC(0) factor: the
same loader as the big ones). Two checks:
  A. the repo's own test_dld_host.run_case on the file (compile_dld's --file/--cutoffs system; balanced homes): tables
     -> N rebuild, the emulator in the device's float32 order against the float64 reference of the prescaled system,
     byte-offset tables.
  B. end to end through the converter: b random, x_ref = L^-1 b by scipy (float64, the factor in its ORIGINAL order);
     the device path = compile_dld.make_plan on the file (hardware defaults, CHUNK auto or --chunk), b~ = (D^-1 b)
     permuted, emulate, un-permute. Error |x - x_ref| / max(1, scale), scale = |L|^-1 |b| componentwise (the repo's
     metric), and the plain relative max-norm error.
Prints EMU,<json>.
"""
import argparse
import contextlib
import io
import json
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import gen_lib as g
import test_dld_host as th                                      # noqa: E402
import compile_dld as cd                                        # noqa: E402
from dld_matrix import matrix_cfg, reference_solve_N, scale_solve_N   # noqa: E402
from dld_plan import build_buffers, emulate, gather_y, bytes_per_pe, default_G, reconstruct_N   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--S", type=int, default=16)
ap.add_argument("--chunk", type=int, default=0)
ap.add_argument("--classes", default="tail")
ap.add_argument("--mem-gb", type=float, default=8.0)
args = ap.parse_args()
g.watchdog(args.mem_gb)
p = g.prefix(args.name)
S = args.S

pa = argparse.ArgumentParser()
cd.add_plan_args(pa)
cd.add_matrix_args(pa)
a = pa.parse_args(["--S", str(S), "--file", p + "_A.npz", "--cutoffs", p + "_cutoffs.npy", "--classes", args.classes,
                   "--chunk", str(args.chunk)])
mcfg, pcfg = matrix_cfg(a), cd.plan_cfg(a)
out = dict(name=args.name, S=S, classes=args.classes)

# ---- B first (it fixes CHUNK for A) ------------------------------------------------------------
t0 = time.perf_counter()
sysd, pl, ts = cd.make_plan(mcfg, pcfg, log=lambda m: None, verbose=False)
N = sysd["N"]
K = sysd["K"]
L = sp.load_npz(p + "_L.npz").tocsr()
d, perm = np.load(p + "_d.npy"), np.load(p + "_perm.npy")
rng = np.random.default_rng(7)
b = rng.random(K) * np.where(rng.random(K) < 0.5, -1.0, 1.0)
x_ref = spla.spsolve_triangular(L, b, lower=True)               # original order, float64
bt = (b[perm] / d)                                              # b~ = D^-1 b in the level order (d is in that order)
bufs = build_buffers(pl, bt.astype(np.float32))
Nr = reconstruct_N(pl, bufs)
diff = abs(Nr - N.astype(np.float32).astype(np.float64))
rebuild = bool(Nr.nnz == N.nnz and (diff.max() if diff.nnz else 0.0) == 0.0)
y = np.zeros(K)
y[pl.y_sel] = gather_y(pl, emulate(pl, bufs)).astype(np.float64)
x_dev = np.empty(K)
x_dev[perm] = y
scale = np.empty(K)
scale[perm] = scale_solve_N(N, sysd["height"], bt)
ref2 = np.empty(K)
ref2[perm] = reference_solve_N(N, sysd["height"], bt)           # the prescaled float64 reference against scipy's
err = np.abs(x_dev - x_ref) / np.maximum(1.0, scale)
out.update(K=int(K), nnz=int(N.nnz), heights=int(sysd["height"].max()) + 1, kind=sysd["kind"], rounds=int(pl.NR),
           CHUNK=int(pl.CHUNK), bytes_per_pe=int(bytes_per_pe(pl, ts)), MAX_NNZ=int(pl.MAX_NNZ),
           MAX_SLOTS=int(pl.MAX_SLOTS), MAX_LOC=int(pl.MAX_LOC), MAX_CH=int(pl.MAX_CH), rebuild_ok=rebuild,
           e2e_err_scaled_max=float(err.max()), e2e_rel_maxnorm=float(np.abs(x_dev - x_ref).max() / np.abs(x_ref).max()),
           ref_vs_scipy=float(np.abs(ref2 - x_ref).max() / np.abs(x_ref).max()),
           x_abs_max=float(np.abs(x_ref).max()), scale_max=float(scale.max()),
           e2e_pass=bool(rebuild and err.max() < 1e-4), e2e_s=round(time.perf_counter() - t0, 1))
g.log(f"B end to end: rounds {pl.NR}, CHUNK {pl.CHUNK}, rebuild {'OK' if rebuild else 'MISMATCH'}, max scaled err "
      f"{err.max():.2e}, rel max-norm {out['e2e_rel_maxnorm']:.2e} (float64 reference vs scipy {out['ref_vs_scipy']:.1e})"
      f" -> {'PASS' if out['e2e_pass'] else 'FAIL'}")
chunk = int(pl.CHUNK)
del pl, bufs

# ---- A: the repo's host test on the file -------------------------------------------------------
t0 = time.perf_counter()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    try:
        ok = bool(th.run_case(dict(mcfg), S, chunk, default_G(S), args.classes, "round", x_homes="balanced",
                              y_homes="balanced"))
        errtxt = None
    except AssertionError as e:
        ok, errtxt = False, f"AssertionError: {e}"
lines = [ln.strip() for ln in buf.getvalue().splitlines() if "->" in ln or "rebuild" in ln or "byte-offset" in ln]
out.update(run_case_ok=ok, run_case_lines=lines, run_case_error=errtxt, run_case_s=round(time.perf_counter() - t0, 1))
g.log(f"A test_dld_host.run_case: {'PASS' if ok else 'FAIL'} {errtxt or ''}")
for ln in lines:
    g.log("   " + ln)
print("EMU," + json.dumps(out))
