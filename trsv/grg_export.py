#!/usr/bin/env python3
"""
grg_export.py — the haplotype x mutation genotype matrix of a GRG, as CSR, from grg_to_adj.py output, in parallel.

Row h (haplotype = sample node) holds the mutations on h's ancestors: walk UP from the sample node with sparse
products over the reversed adjacency (one batch of haplotypes at a time, F <- F @ A^T until empty), then map the
reached mutation nodes to their mutations (one GRG node can carry several mutations). Entries are path counts; in
a GRG every sample reaches each of its mutation nodes by exactly one path, so every entry must be 1 (checked).
Rows are in sample order (haplotype 0, 1, ...; individual k = haplotypes 2k, 2k+1); columns are GRG mutation ids,
sorted inside each row — the layout of the reference matrix $DATA/chr21_200k.npz (its rows are haplotypes 0..199,999).

Output directory --out:
  indptr.npy   int64 [n + 1]
  indices.npy  int32 [nnz]          (memory-mappable; no values array: the matrix is binary)
  meta.json    shape, nnz, source, checks
  <--npz>      optional scipy.sparse.load_npz-compatible file (uncompressed zip; int32 indices, uint8 ones as data),
               spot-checked against indices.npy after writing (members memory-mapped inside the zip).
               --npz-only writes it for an existing --out (no --prefix):
                 python3 grg_export.py --out $DATA/chr1_full --npz-only --npz $DATA/chr1_full/chr1_400khap.npz
Checks (--counts, from pygrgl: up = allele count per mutation over all haplotypes, dn = mutations per haplotype,
up_first = per mutation over haplotypes 0..199,999): every row sum, every column sum, and the first-200k column sums.
--rows-ref (npz_sums.npz from the datacheck of that reference matrix): row sums of its rows vs ours.

Measured: chr21 (6.09 M nodes, 91.5 M edges, 400k haplotypes): 18 ms per haplotype on one core (Mac prototype).
  python3 grg_export.py --prefix ../chr21.merged.igd.final --out $DATA/chr21_full --procs 32 \
      --counts grg_counts.npz --npz $DATA/chr21_full/chr21_400khap.npz
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

_G = {}           # shared by the forked workers (copy-on-write)
_T0 = time.time()


def log(msg):
    print(f"[{time.time() - _T0:7.1f}s] {msg}", flush=True)


def load(prefix):
    A = sp.load_npz(prefix + "_A.npz").tocsr()                       # A[parent, child] = 1
    meta = np.load(prefix + "_meta.npz")
    samp = meta["sample_new_ids"].astype(np.int64)                  # haplotype -> node id
    mutn = meta["mut_node_new"].astype(np.int64)                    # mutation -> node id (-1: none)
    K, m = A.shape[0], len(mutn)
    Aup = A.T.tocsr().astype(np.int32)                              # Aup[child, parent]
    has = mutn >= 0
    Mmat = sp.csr_matrix((np.ones(int(has.sum()), np.int32), (mutn[has], np.flatnonzero(has))), shape=(K, m))
    return dict(Aup=Aup, Mmat=Mmat, samp=samp, K=K, m=m, edges=int(A.nnz), mut_with_node=int(has.sum()))


def work(job):
    b, h0, h1, parts = job
    Aup, Mmat, samp, K = _G["Aup"], _G["Mmat"], _G["samp"], _G["K"]
    B = h1 - h0
    F = sp.csr_matrix((np.ones(B, np.int32), (np.arange(B), samp[h0:h1])), shape=(B, K))
    V = F.copy()
    while F.nnz:
        F = F @ Aup
        V = V + F
    R = (V @ Mmat).tocsr()
    R.sort_indices()
    mx = int(R.data.max()) if R.nnz else 0
    np.save(os.path.join(parts, f"len_{b:05d}.npy"), np.diff(R.indptr).astype(np.int64))
    np.save(os.path.join(parts, f"idx_{b:05d}.npy"), R.indices.astype(np.int32))
    return b, int(R.nnz), mx


def write_npz(out, path):
    """scipy load_npz-compatible file from out/indices.npy + out/indptr.npy. Streamed: indices stay memory-mapped
    and the ones are a stride-0 view, so nothing the size of the matrix is in RAM (np.savez writes 16 MB chunks)."""
    with open(os.path.join(out, "meta.json")) as f:
        meta = json.load(f)
    n, m = meta["shape"]
    nnz = int(meta["nnz"])
    ind = np.load(os.path.join(out, "indices.npy"), mmap_mode="r")
    indptr = np.load(os.path.join(out, "indptr.npy"))
    assert ind.shape == (nnz,) and indptr.shape == (n + 1,) and int(indptr[-1]) == nnz, "arrays do not match meta.json"
    log(f"writing {path} ({5 * nnz / 1e9:.0f} GB uncompressed; scipy load_npz upcasts indices to int64 on load: "
        f"~{8 * nnz / 1e9:.0f} GB)")
    ones = np.broadcast_to(np.uint8(1), (nnz,))
    np.savez(path, indices=ind, indptr=indptr, format=np.array(b"csr"), shape=np.array([n, m]), data=ones)
    log(f"wrote npz ({os.path.getsize(path) / 1e9:.1f} GB)")


def _npz_member(path, name):
    """(shape, dtype, byte offset) of an uncompressed .npy member inside an .npz, to memory-map it in place."""
    import struct
    import zipfile
    with zipfile.ZipFile(path) as z:
        zi = z.getinfo(name)
    assert zi.compress_type == zipfile.ZIP_STORED, f"{name} is compressed"
    with open(path, "rb") as f:
        f.seek(zi.header_offset)
        h = struct.unpack("<4s2B4HL2L2H", f.read(30))                  # zip local file header
        assert h[0] == b"PK\x03\x04", f"{name}: bad local header"
        f.seek(zi.header_offset + 30 + h[10] + h[11])                  # + file name + extra field (zip64)
        ver = np.lib.format.read_magic(f)
        assert ver in ((1, 0), (2, 0)), ver
        rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = rd(f)
        assert not fortran
        return shape, dtype, f.tell()


def check_npz(out, path, samples=100_000, seed=0):
    """The npz holds what out/ holds: small members exactly; indices and data at the first and last `samples`
    positions plus `samples` random ones (memory-mapped inside the zip, never loaded whole)."""
    with open(os.path.join(out, "meta.json")) as f:
        meta = json.load(f)
    ind = np.load(os.path.join(out, "indices.npy"), mmap_mode="r")
    indptr = np.load(os.path.join(out, "indptr.npy"))
    nnz = len(ind)
    res = {}
    with np.load(path) as z:                                            # lazy: reads only the members accessed
        res["names"] = sorted(z.files) == ["data", "format", "indices", "indptr", "shape"]
        res["format_shape_indptr"] = (z["format"].item() == b"csr" and list(z["shape"]) == list(meta["shape"])
                                      and np.array_equal(z["indptr"], indptr))
    rng = np.random.default_rng(seed)
    k = min(samples, nnz)
    pos = np.unique(np.concatenate([np.arange(k), np.arange(nnz - k, nnz), rng.integers(0, nnz, k)]))
    for name in ("indices", "data"):
        shape, dtype, off = _npz_member(path, name + ".npy")
        mm = np.memmap(path, dtype=dtype, mode="r", offset=off, shape=shape)
        if name == "indices":
            res[name] = shape == ind.shape and dtype == ind.dtype and bool(np.array_equal(mm[pos], ind[pos]))
        else:
            res[name] = shape == (nnz,) and dtype == np.uint8 and bool((mm[pos] == 1).all())
        del mm
    return res


def npz_only(out, path):
    """--npz-only: write and check the npz of an existing export (meta.json checks must have passed)."""
    with open(os.path.join(out, "meta.json")) as f:
        meta = json.load(f)
    if not all(meta["checks"].values()):
        sys.exit(f"meta.json checks failed ({meta['checks']}); not writing an npz")
    write_npz(out, path)
    res = check_npz(out, path)
    log(f"npz check: {res}")
    meta["npz"] = dict(path=path, bytes=os.path.getsize(path), check=res)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    ok = all(res.values())
    log("DONE" if ok else "NPZ CHECK FAILED")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default=None, help="grg_to_adj.py prefix (_A.npz, _meta.npz)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--npz-only", action="store_true",
                    help="only write (and check) the --npz file from an existing export in --out")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1000, help="haplotypes per task")
    ap.add_argument("--counts", default=None, help="pygrgl counts npz (up, dn, up_first) for the checks")
    ap.add_argument("--rows-ref", default=None, help="npz with row_val: row sums of a reference matrix (its first rows)")
    ap.add_argument("--npz", default=None, help="also write a scipy load_npz-compatible file here")
    ap.add_argument("--keep-parts", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="testing: only the first N haplotypes (row checks only)")
    a = ap.parse_args()
    out = os.path.abspath(os.path.expanduser(a.out))
    if a.npz_only:
        if not a.npz:
            ap.error("--npz-only needs --npz")
        npz_only(out, os.path.abspath(os.path.expanduser(a.npz)))
    if not a.prefix:
        ap.error("--prefix is required (unless --npz-only)")
    parts = os.path.join(out, "parts")
    os.makedirs(parts, exist_ok=True)

    _G.update(load(a.prefix))
    n, m = len(_G["samp"]), _G["m"]
    if a.limit:
        n = min(n, a.limit)
    log(f"loaded {a.prefix}: nodes {_G['K']:,} edges {_G['edges']:,} haplotypes {n:,} mutations {m:,} "
        f"({_G['mut_with_node']:,} with a node)")
    jobs = [(b, h0, min(h0 + a.batch, n), parts) for b, h0 in enumerate(range(0, n, a.batch))]
    nb = len(jobs)
    log(f"{nb} batches of {a.batch} haplotypes on {a.procs} processes")
    nnz, done = 0, 0
    with mp.get_context("fork").Pool(a.procs) as pool:
        for b, k, mx in pool.imap_unordered(work, jobs):
            assert mx <= 1, f"batch {b}: an entry is {mx} (more than one path from a sample to a mutation node)"
            nnz += k
            done += 1
            if done % max(1, nb // 20) == 0 or done == nb:
                log(f"  {done}/{nb} batches, {nnz:,} ones so far")

    # ---- assemble in haplotype order, with checks ----
    lens = np.concatenate([np.load(os.path.join(parts, f"len_{b:05d}.npy")) for b in range(nb)])
    indptr = np.zeros(n + 1, np.int64)
    indptr[1:] = np.cumsum(lens)
    nnz = int(indptr[-1])
    log(f"assembling {nnz:,} ones -> {out}/indices.npy ({4 * nnz / 1e9:.1f} GB int32)")
    idx = np.lib.format.open_memmap(os.path.join(out, "indices.npy"), mode="w+", dtype=np.int32, shape=(nnz,))
    col = np.zeros(m, np.int64)
    col_first = np.zeros(m, np.int64)
    p = 0
    for b, h0, h1, _ in jobs:
        x = np.load(os.path.join(parts, f"idx_{b:05d}.npy"))
        idx[p:p + len(x)] = x
        p += len(x)
        c = np.bincount(x, minlength=m)
        col += c
        if h1 <= 200_000:
            col_first += c
    idx.flush()
    del idx
    np.save(os.path.join(out, "indptr.npy"), indptr)
    log("wrote indices.npy, indptr.npy")

    checks = {"entries_all_one": True}
    if a.counts:
        g = np.load(a.counts)
        checks["row_sums_eq_pygrgl"] = bool(np.array_equal(lens, g["dn"][:n].astype(np.int64)))
        if not a.limit:
            checks["col_sums_eq_pygrgl"] = bool(np.array_equal(col, g["up"].astype(np.int64)))
        if "up_first" in g.files and n >= 200_000 and not a.limit:
            checks["first200k_col_sums_eq_pygrgl"] = bool(np.array_equal(col_first, g["up_first"].astype(np.int64)))
    if a.rows_ref:
        rv = np.load(a.rows_ref)["row_val"].astype(np.int64)
        k = min(len(rv), n)
        checks[f"first{k}_row_sums_eq_ref"] = bool(np.array_equal(lens[:k], rv[:k]))
    log(f"checks: {checks}")
    meta = dict(shape=[n, m], nnz=nnz, source=os.path.abspath(a.prefix), rows="haplotypes (sample order)",
                cols="GRG mutation ids", indices_dtype="int32", indptr_dtype="int64", checks=checks,
                created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    ok = all(checks.values())

    if a.npz and ok:
        path = os.path.abspath(os.path.expanduser(a.npz))
        write_npz(out, path)
        res = check_npz(out, path)
        log(f"npz check: {res}")
        ok = all(res.values())
    if ok and not a.keep_parts:
        for b in range(nb):
            for s in ("len", "idx"):
                os.remove(os.path.join(parts, f"{s}_{b:05d}.npy"))
        os.rmdir(parts)
    log("DONE" if ok else "CHECKS FAILED (parts kept)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
