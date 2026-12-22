#!/usr/bin/env python3
"""query_inputs.py: recorded inputs and independent references for the single-product comparisons (G^T w and G v).

  python3 query_inputs.py <graph.grg> <tag> <out dir>        (needs pygrgl; the GRG file itself is the only input)

Inputs, in the GRG's own orders (sample id 0..N-1, mutation id 0..M-1), NV = 3 vectors per direction:
  UP   (haplotype -> mutation, G^T w):  w = numpy.random.default_rng(2024).integers(-1, 2, size=(3, N), dtype=int8)
  DOWN (mutation -> haplotype, G v):    v = numpy.random.default_rng(2024).integers(-1, 2, size=(3, M), dtype=int8)
Entries are -1, 0, 1, so every product is an integer below 2^24 in magnitude and FP32 arithmetic is exact: a wafer,
GPU or CPU run of the same vectors must return the reference bit for bit (tolerance 0).
References: pygrgl.matmul in float64 (its own traversal of the GRG, independent of our matrix export and solver).

Writes <tag>_up_vectors.npy (int8, 3 x N), <tag>_up_expected.npy (float64, 3 x M), <tag>_down_vectors.npy (int8,
3 x M), <tag>_down_expected.npy (float64, 3 x N), <tag>_up_ones.npy (int32, M: G^T 1 = the allele counts, used to
check a reduced graph's mutation map) and <tag>_query_inputs.json: generator, shapes and SHA-256 digests of
  the int8 bytes, the same values as float32 (what the driver's QUERY_LAYOUT line prints as vectors_sha256),
  the float64 reference bytes (QUERY_LAYOUT expected_sha256), and the GRG file.

  python3 query_inputs.py bench <dir> <tag> [record.json]    (numpy only; from the files above)

Writes <tag>_up_query.npz and <tag>_down_query.npz for experiments/io_eval/benchmark_grg_query_cpu.py
(`benchmark_grg_query_cpu.py <graph.grg> <tag>_up_query.npz`): keys `direction`, `vectors` (float32, 3 x inputs) and
`expected` (float64, 3 x outputs), the keys and dtypes of the CS-3 query archives. Before writing, every digest
(int8 and float32 vectors, float64 reference) must equal `record.json`: by default <dir>/<tag>_query_inputs.json;
pass the committed runs/<graph>_query_inputs.json to prove the files are the inputs the CS-3 ran. The benchmark's
RESULT_CPU_QUERY prints vectors_sha256 / expected_sha256: equal to the record's vectors_float32_sha256 /
expected_float64_sha256.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

NV, SEED = 3, 2024


def fsha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def asha(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def main():
    grg, tag, out = sys.argv[1:4]
    import pygrgl
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    g = pygrgl.load_immutable_grg(grg)
    N, M, K = int(g.num_samples), int(g.num_mutations), int(g.num_nodes)
    print(f"[{time.time()-t0:6.1f}s] {grg}: N={N:,} samples, M={M:,} mutations, K={K:,} nodes", flush=True)
    w = np.random.default_rng(SEED).integers(-1, 2, size=(NV, N), dtype=np.int8)
    v = np.random.default_rng(SEED).integers(-1, 2, size=(NV, M), dtype=np.int8)
    UP, DOWN = pygrgl.TraversalDirection.UP, pygrgl.TraversalDirection.DOWN
    up = np.ascontiguousarray(pygrgl.matmul(g, w.astype(np.float64), UP))
    print(f"[{time.time()-t0:6.1f}s] UP done {up.shape}", flush=True)
    dn = np.ascontiguousarray(pygrgl.matmul(g, v.astype(np.float64), DOWN))
    print(f"[{time.time()-t0:6.1f}s] DOWN done {dn.shape}", flush=True)
    ones = pygrgl.matmul(g, np.ones((1, N)), UP)[0]
    assert up.shape == (NV, M) and dn.shape == (NV, N) and up.dtype == np.float64 and dn.dtype == np.float64
    for nm, a in (("up", up), ("down", dn), ("ones", ones)):
        assert np.all(a == np.rint(a)) and np.abs(a).max() < 2 ** 24, f"{nm}: not exact in FP32"
    # adjoint identity <G v_i, w_j> = <v_i, G^T w_j>, exact in integers
    lhs = dn.astype(np.int64) @ w.astype(np.int64).T
    rhs = v.astype(np.int64) @ up.astype(np.int64).T
    assert np.array_equal(lhs, rhs), "adjoint identity fails"
    files = {}
    for nm, a in ((f"{tag}_up_vectors.npy", w), (f"{tag}_up_expected.npy", up), (f"{tag}_down_vectors.npy", v),
                  (f"{tag}_down_expected.npy", dn), (f"{tag}_up_ones.npy", ones.astype(np.int32))):
        np.save(os.path.join(out, nm), a)
        files[nm] = dict(shape=list(a.shape), dtype=str(a.dtype), bytes=os.path.getsize(os.path.join(out, nm)),
                         file_sha256=fsha(os.path.join(out, nm)))
    rec = dict(
        graph=tag, grg=os.path.basename(grg), grg_bytes=os.path.getsize(grg), grg_sha256=fsha(grg),
        samples=N, mutations=M, nodes=K, vectors_per_direction=NV, seed=SEED,
        order="sample id 0..N-1 and mutation id 0..M-1 of the GRG (pygrgl)",
        up=dict(generator=f"numpy.random.default_rng({SEED}).integers(-1, 2, size=({NV}, N), dtype=numpy.int8)",
                vectors_int8_sha256=asha(w), vectors_float32_sha256=asha(w.astype(np.float32)),
                expected_float64_sha256=asha(up), expected_max_abs=float(np.abs(up).max()),
                nonzero_inputs=[int(np.count_nonzero(r)) for r in w]),
        down=dict(generator=f"numpy.random.default_rng({SEED}).integers(-1, 2, size=({NV}, M), dtype=numpy.int8)",
                  vectors_int8_sha256=asha(v), vectors_float32_sha256=asha(v.astype(np.float32)),
                  expected_float64_sha256=asha(dn), expected_max_abs=float(np.abs(dn).max()),
                  nonzero_inputs=[int(np.count_nonzero(r)) for r in v]),
        allele_counts_int32_sha256=asha(ones.astype(np.int32)),
        reference="pygrgl.matmul, float64", checks="integer valued, |.| < 2^24, adjoint identity exact",
        files=files, software=dict(numpy=np.__version__, pygrgl=getattr(pygrgl, "__version__", "?"),
                                   python=sys.version.split()[0]),
        written=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    with open(os.path.join(out, f"{tag}_query_inputs.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(f"[{time.time()-t0:6.1f}s] wrote {out}/{tag}_*: UP max |.| {rec['up']['expected_max_abs']:.0f}, "
          f"DOWN max |.| {rec['down']['expected_max_abs']:.0f}", flush=True)


def bench(d, tag, record=None):
    """Repackage the int8 inputs and float64 references as the CPU benchmark's archives, digests checked first."""
    record = record or os.path.join(d, f"{tag}_query_inputs.json")
    with open(record) as f:
        rec = json.load(f)
    for direction in ("up", "down"):
        v = np.load(os.path.join(d, f"{tag}_{direction}_vectors.npy"), allow_pickle=False)
        e = np.load(os.path.join(d, f"{tag}_{direction}_expected.npy"), allow_pickle=False)
        v32 = v.astype(np.float32)
        got = dict(vectors_int8_sha256=asha(v), vectors_float32_sha256=asha(v32), expected_float64_sha256=asha(e))
        bad = [k for k, h in got.items() if h != rec[direction][k]]
        if v.dtype != np.int8 or e.dtype != np.float64 or v.ndim != 2 or e.shape[0] != v.shape[0] or bad:
            sys.exit(f"{direction}: the files differ from {record} ({', '.join(bad) or 'dtype / shape'}): nothing written")
        out = os.path.join(d, f"{tag}_{direction}_query.npz")
        np.savez(out, direction=np.array(direction), vectors=v32, expected=e)
        with np.load(out, allow_pickle=False) as z:     # read back as the benchmark reads it
            assert z["direction"].item() == direction and asha(z["vectors"]) == got["vectors_float32_sha256"]
            assert z["expected"].dtype == np.float64 and asha(z["expected"]) == got["expected_float64_sha256"]
        print(f"{out}: {direction}, vectors {v32.shape} float32 sha256 {got['vectors_float32_sha256']}, "
              f"expected {e.shape} float64 sha256 {got['expected_float64_sha256']}: equal to {record}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "bench":
        bench(*sys.argv[2:5])
    else:
        main()
