#!/usr/bin/env python3
"""matched_rhs.py <prep dir> <name ...> --tsv <input_digests.tsv> --factors <gen_factor_files.json> [--out <dir>]

The general factors' one right-hand side on every side: the CPU / GPU baselines (base_pm.py,
cpu.py, --rhs wafer) solve L x = b in L's original order with b[perm] = d * bt, where bt is the float32 vector the
wafer run received (run_dld_test.py: default_rng(1), U(0,1) times a sign per row, level order, d = 1 on the wafer).
Checks, per factor:
  files   <name>_L.npz, _A.npz, _perm.npy, _d.npy, _cutoffs.npy against gen_factor_files.json (the wafer build's
          matrix file is <name>_A.npz)
  wafer   bt drawn here independently of the other code; its SHA-256 = the wafer run's `b x1` row of
          input_digests.tsv (recomputed from the run's build and checked on the simulator)
  code    gen_lib.wafer_rhs and base_pm.py's inline copy give the same b and bt bytes
  map     (b[perm] / d).astype(float32) == bt, bit for bit
  solve   x = L^-1 b (original order) and y = (I - N)^-1 bt (the wafer's level-ordered system), both float64
          (scipy spsolve_triangular): max |x[perm] - y| / max |y|
--out writes <name>_rhs_f64.npy (b, original order) for a code outside this folder. Prints MATCHED,<json> per factor.
"""
import argparse
import ast
import hashlib
import json
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("names", nargs="+")
ap.add_argument("--tsv", required=True)
ap.add_argument("--factors", required=True)
ap.add_argument("--out", default="")
a = ap.parse_args()
os.environ["GEN_WORK"] = a.src
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import gen_lib as g  # noqa: E402

# base_pm.py's inline copy, taken from its source (the script parses arguments at import)
tree = ast.parse(open(os.path.join(here, "base_pm.py")).read())
fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "wafer_rhs")
ns = {"np": np}
exec(compile(ast.Module(body=[fn], type_ignores=[]), "base_pm.py:wafer_rhs", "exec"), ns)
base_pm_rhs = ns["wafer_rhs"]

expect = {}
for ln in open(a.tsv):
    c = ln.rstrip("\n").split("\t")
    if len(c) > 13 and "gen/data/" in c[5] and c[8] == "b x1":
        nm = os.path.basename(c[5])[:-len("_A.npz")]
        expect.setdefault(nm, set()).add(c[13])
facts = json.load(open(a.factors))["factors"]


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


bad = 0
for name in a.names:
    p = os.path.join(a.src, name)
    fe = facts[name]
    files = {"_L.npz": fe["L_sha256"], "_A.npz": fe["A_sha256"], **fe["extra_files"]}
    fok = {suf: sha_file(p + suf) == want for suf, want in files.items()}
    A = sp.load_npz(p + "_A.npz").tocsr()
    K = A.shape[0]
    # the wafer's draw, written out again here
    rng = np.random.default_rng(1)
    w = rng.random(K)
    w = w * np.where(rng.random(K) < 0.5, -1.0, 1.0)
    bt0 = w.astype(np.float32)
    b1, bt1 = g.wafer_rhs(p, K)
    b2, bt2 = base_pm_rhs(p, K, "wafer")
    perm, d = np.load(p + "_perm.npy"), np.load(p + "_d.npy")
    L = sp.load_npz(p + "_L.npz").tocsr()
    L.sort_indices()
    x = spla.spsolve_triangular(L, b1, lower=True)
    M = (sp.identity(K, format="csr") - A).tocsr()
    M.sort_indices()
    y = spla.spsolve_triangular(M, bt0.astype(np.float64), lower=True)
    rel = float(np.abs(x[perm] - y).max() / np.abs(y).max())
    r = dict(name=name, K=int(K), files_ok=all(fok.values()), files=fok,
             wafer_f32_sha256=sha(bt0), wafer_expected=sorted(expect.get(name, [])),
             wafer_ok=sha(bt0) in expect.get(name, set()),
             code_ok=bool(sha(bt1) == sha(bt0) == sha(bt2) and sha(b1) == sha(b2)),
             map_ok=bool(np.array_equal((b1[perm] / d).astype(np.float32), bt0)),
             rhs_f64_sha256=sha(b1), solve_rel=rel, solve_ok=rel < 1e-9)
    ok = r["files_ok"] and r["wafer_ok"] and r["code_ok"] and r["map_ok"] and r["solve_ok"]
    bad += not ok
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        np.save(os.path.join(a.out, name + "_rhs_f64.npy"), b1)
    print("MATCHED," + json.dumps(dict(r, ok=ok)), flush=True)
print(f"matched_rhs: {len(a.names) - bad} of {len(a.names)} factors pass every check")
sys.exit(1 if bad else 0)
