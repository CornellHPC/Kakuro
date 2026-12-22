#!/usr/bin/env python3
"""matched_inputs.py: the inputs every wafer / GPU / CPU PCA comparison must share, and their SHA-256 digests.

One canonical definition per input, so each side can regenerate it and check the digest instead of copying files:

  start    the Lanczos start vector: numpy.random.default_rng(SEED).standard_normal(N).astype(float32), index i =
           GRG sample (haplotype) i. Digest = SHA-256 of the N float32 values, little-endian, in sample order.
           The wafer driver uses exactly this vector with `run_pca.py --lanczos-seed SEED` (it demeans it on the
           wafer; every graph here has sample s on matrix row s and the driver's x order is rows 0..N-1) and prints
           `LANCZOS_START,...,sha256=<digest>`.
  grg      per-mutation carrier counts c (UP traversal of all-ones over the GRG, exact integers) and the standardized
           weights D_m = 1 / (2 p (1 - p)), p = c / N, D_m = 0 where p is 0 or 1 (float64, this expression in this
           order), both in GRG mutation-id order. Digests = SHA-256 of c as int64 LE and of D as float64 LE.
           The count weighting ("cnt" builds) is D_m = 1 for every mutation with a node.
           The wafer stores one weight per graph node (the sum of D_m over the node's mutations); `fsum(D)` and the
           number of variable mutations are the cross-check against its weights file (`wafer-weights`).
  check    a file's digest against an expected one.

  python3 matched_inputs.py start --n 400000 --seed 2024 [--out start.npy]
  python3 matched_inputs.py grg chr1.merged.igd.final.grg [--out-dir d]          # needs pygrgl
  python3 matched_inputs.py wafer-weights <std.npy>                               # fsum / nonzeros of a wafer file
  python3 matched_inputs.py check <file.npy> <sha256>
"""
import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np


def digest_array(a, dtype):
    """SHA-256 of `a` as a C-contiguous little-endian array of `dtype` (the canonical bytes)."""
    b = np.ascontiguousarray(np.asarray(a), dtype=np.dtype(dtype).newbyteorder("<"))
    return hashlib.sha256(b.tobytes()).hexdigest()


def digest_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def start_vector(n, seed):
    return np.random.default_rng(seed).standard_normal(n).astype(np.float32)


def std_weights(c, n):
    c = np.asarray(c, dtype=np.int64)
    p = c.astype(np.float64) / float(n)
    d = np.zeros(len(c), dtype=np.float64)
    m = (c > 0) & (c < n)
    d[m] = 1.0 / (2.0 * p[m] * (1.0 - p[m]))
    return d, m


def cmd_start(a):
    v = start_vector(a.n, a.seed)
    rec = dict(kind="start", n=a.n, seed=a.seed, generator="numpy.random.default_rng(seed).standard_normal(n)"
               ".astype(float32)", order="GRG sample id", sha256=digest_array(v, np.float32),
               first3=[float(x) for x in v[:3]], fsum=math.fsum(v.astype(np.float64)), numpy=np.__version__)
    if a.out:
        np.save(a.out, v)
        rec["file"] = a.out
    print(json.dumps(rec))


def cmd_grg(a):
    import pygrgl
    rec = dict(kind="grg", file=os.path.basename(a.grg), bytes=os.path.getsize(a.grg), file_sha256=digest_file(a.grg))
    g = pygrgl.load_immutable_grg(a.grg)
    n, m, k = int(g.num_samples), int(g.num_mutations), int(g.num_nodes)
    up = pygrgl.matmul(g, np.ones((1, n), dtype=np.float64), pygrgl.TraversalDirection.UP)
    cf = np.asarray(up, dtype=np.float64).reshape(-1)
    assert cf.shape == (m,), cf.shape
    c = np.rint(cf).astype(np.int64)
    assert np.array_equal(c.astype(np.float64), cf), "carrier counts are not integers"
    d, var = std_weights(c, n)
    rec.update(samples=n, mutations=m, nodes=k, pygrgl=getattr(pygrgl, "__version__", "?"), numpy=np.__version__,
               carriers_sum=int(c.sum()), carriers_zero=int((c == 0).sum()), carriers_all=int((c == n).sum()),
               variable_mutations=int(var.sum()), carriers_sha256=digest_array(c, np.int64),
               std_weights_sha256=digest_array(d, np.float64), std_weights_fsum=math.fsum(d),
               std_weights_max=float(d.max()))
    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
        base = os.path.join(a.out_dir, os.path.basename(a.grg).rsplit(".grg", 1)[0])
        np.save(base + "_carriers.npy", c)
        rec["carriers_file"] = base + "_carriers.npy"
    print(json.dumps(rec))


def cmd_wafer_weights(a):
    w = np.load(a.npy).astype(np.float64)
    print(json.dumps(dict(kind="wafer-weights", file=os.path.basename(a.npy), rows=int(len(w)),
                          nonzero_rows=int((w != 0).sum()), fsum=math.fsum(w), file_sha256=digest_file(a.npy))))


def cmd_check(a):
    arr = np.load(a.npy)
    got = digest_array(arr, arr.dtype)
    ok = got == a.sha256
    print(f"{'MATCH' if ok else 'MISMATCH'} {a.npy}: {got} ({arr.dtype}, {arr.shape})")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start"); s.add_argument("--n", type=int, required=True)
    s.add_argument("--seed", type=int, default=2024); s.add_argument("--out")
    g = sub.add_parser("grg"); g.add_argument("grg"); g.add_argument("--out-dir")
    w = sub.add_parser("wafer-weights"); w.add_argument("npy")
    c = sub.add_parser("check"); c.add_argument("npy"); c.add_argument("sha256")
    a = ap.parse_args()
    dict(start=cmd_start, grg=cmd_grg, **{"wafer-weights": cmd_wafer_weights}, check=cmd_check)[a.cmd](a)


if __name__ == "__main__":
    main()
