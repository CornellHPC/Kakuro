#!/usr/bin/env python3
"""stat_features.py — graph statistics of every DLD build we have, host only (no SDK, no twin).

    python3 stat_features.py [--hw $WORK/perfmodel/hw] [--out $WORK/perfmodel/stats] [name ...]

For every build dir <hw>/dld_S755_<name> (artifact_path.json + schedule.npz) it writes one JSON line to
<out>/features.jsonl (appended; a build that is already there is skipped) with

  statistics of the system the kernel solves (the reduced matrix, level-ordered CSR + cutoffs):
    K, nnz, L, rows_lvl[L], edges_lvl[L] (nonzeros in the rows of the level = in-edges), blocks (level pairs
    (k, m) with a nonzero), span_mean (levels an edge crosses, mean), indeg_max / indeg_p99, outdeg_max / outdeg_p99
  statistics of the original GRG adjacency of the same genome (<genome>.merged.igd.final_A.npz), same fields
    with the prefix o_ (what a GPU solves; cutoffs from the _cutoffs.npy or the meta file's level_sizes)
  statistics that need the schedule (class map pi, round rnd of every row; NOT "graph statistics alone"):
    NR, rows_rnd[NR], lane_max_rnd[NR] (max over classes of the rows of the class in the round = words of the
    busiest lane), lane_mean_rnd[NR], pieces_rnd[NR] (ceil(lane_max / CHUNK)), col_edges_rnd[NR] (nonzeros whose
    column is solved in the round = apply work the round releases), pe_nnz_max / p99 / mean (nonzeros on a PE),
    pe_rnd_max[NR] (max over PEs of the nonzeros a PE applies for the round's columns), lane_nnz_max (nonzeros of
    the busiest row class), model_T (the lane model's prediction stored with the schedule)
  the build: params (NR, MAX_NNZ, MAX_SLOTS, MAX_CH, CHUNK, G, PROF), classes spec, matrix path.

features.csv (rewritten from the jsonl on every run) has the scalars and the per-level / per-round lists joined by
';'. Memory: the indices of the matrix (4 B per nonzero) plus one int64 chunk; time: 1-3 min per matrix."""
import glob
import json
import os
import sys
import time
import zipfile

import numpy as np


def _opt(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


def load_csr(path):
    """indptr, indices of a scipy CSR .npz without its data array."""
    z = np.load(path, allow_pickle=True)
    fmt = z["format"].item()
    fmt = fmt.decode() if isinstance(fmt, bytes) else str(fmt)
    assert fmt == "csr", f"{path}: format {fmt}"
    return z["indptr"].astype(np.int64), z["indices"]


def graph_stats(indptr, indices, cut, pre=""):
    K = len(indptr) - 1
    L = len(cut) - 1
    assert cut[0] == 0 and cut[-1] == K, (cut[0], cut[-1], K)
    nnz = int(indptr[-1])
    rows_lvl = np.diff(cut)
    edges_lvl = indptr[cut[1:]] - indptr[cut[:-1]]
    blk = np.zeros((L, L), dtype=np.int64)
    span = 0
    outdeg = np.zeros(K, dtype=np.int64)
    CH = 1 << 26
    for l in range(L):
        a, b = int(indptr[cut[l]]), int(indptr[cut[l + 1]])
        for s in range(a, b, CH):
            c = indices[s:min(b, s + CH)]
            lv = np.searchsorted(cut, c, side="right") - 1
            h = np.bincount(lv, minlength=L)
            blk[l] += h
            span += int((h * (l - np.arange(L))).sum())
            outdeg += np.bincount(c, minlength=K)
    indeg = np.diff(indptr)
    return {
        pre + "K": int(K), pre + "nnz": nnz, pre + "L": int(L),
        pre + "rows_lvl": rows_lvl.tolist(), pre + "edges_lvl": edges_lvl.tolist(),
        pre + "blocks": int((blk > 0).sum()), pre + "span_mean": span / max(nnz, 1),
        pre + "blk_edges": blk.tolist(),
        pre + "indeg_max": int(indeg.max()), pre + "indeg_p99": float(np.percentile(indeg, 99)),
        pre + "outdeg_max": int(outdeg.max()), pre + "outdeg_p99": float(np.percentile(outdeg, 99)),
    }


def sched_stats(indptr, indices, pi, rnd, S, CHUNK):
    K = len(pi)
    NR = int(rnd.max()) + 1
    pi = pi.astype(np.int64)
    rnd = rnd.astype(np.int64)
    rows_rnd = np.bincount(rnd, minlength=NR)
    lane = np.bincount(pi * NR + rnd, minlength=S * NR).reshape(S, NR)          # rows of class p in round r
    indeg = np.diff(indptr)
    lane_nnz = np.bincount(pi, weights=indeg, minlength=S)
    pe = np.zeros(S * S * NR, dtype=np.int64)                                   # [row class, col class, col round]
    col_edges = np.zeros(NR, dtype=np.int64)
    row_of = np.repeat(np.arange(K, dtype=np.int32), indeg)
    CH = 1 << 26
    for s in range(0, len(indices), CH):
        c = indices[s:s + CH].astype(np.int64)
        r = row_of[s:s + CH]
        key = (pi[r] * S + pi[c]) * NR + rnd[c]
        pe += np.bincount(key, minlength=S * S * NR)
        col_edges += np.bincount(rnd[c], minlength=NR)
    pe = pe.reshape(S * S, NR)
    pe_tot = pe.sum(axis=1)
    return {
        "NR": NR, "rows_rnd": rows_rnd.tolist(),
        "lane_max_rnd": lane.max(axis=0).tolist(), "lane_mean_rnd": lane.mean(axis=0).tolist(),
        "lane_p99_rnd": np.percentile(lane, 99, axis=0).tolist(),
        "pieces_rnd": (-(-lane.max(axis=0) // CHUNK)).tolist(),
        "pieces_mean_rnd": (-(-lane // CHUNK)).mean(axis=0).tolist(),
        "class_rows_max": int(lane.sum(axis=1).max()), "class_rows_mean": float(lane.sum(axis=1).mean()),
        "col_edges_rnd": col_edges.tolist(),
        "pe_nnz_max": int(pe_tot.max()), "pe_nnz_p99": float(np.percentile(pe_tot, 99)), "pe_nnz_mean": float(pe_tot.mean()),
        "pe_rnd_max": pe.max(axis=0).tolist(), "pe_rnd_p99": np.percentile(pe, 99, axis=0).tolist(),
        "pe_rnd_mean": pe.mean(axis=0).tolist(),
        "lane_nnz_max": float(lane_nnz.max()), "lane_nnz_mean": float(lane_nnz.mean()),
    }


def orig_paths(genome, data):
    a = f"{data}/{genome}.merged.igd.final_A.npz"
    c = f"{data}/{genome}.merged.igd.final_cutoffs.npy"
    m = f"{data}/{genome}.merged.igd.final_meta.npz"
    return a, c, m


def orig_stats(genome, data, cache):
    if genome in cache:
        return cache[genome]
    a, c, m = orig_paths(genome, data)
    if not os.path.exists(a):
        cache[genome] = {}
        return {}
    indptr, indices = load_csr(a)
    if os.path.exists(c):
        cut = np.load(c).astype(np.int64)
    else:
        cut = np.concatenate([[0], np.cumsum(np.load(m)["level_sizes"].astype(np.int64))])
    st = graph_stats(indptr, indices, cut, "o_")
    cache[genome] = st
    return st


def main():
    hw = os.path.expanduser(_opt("--hw", os.path.join(os.environ.get("WORK", os.path.expanduser("~/kakuro/work")), "perfmodel/hw")))
    out = os.path.expanduser(_opt("--out", os.path.join(os.environ.get("WORK", os.path.expanduser("~/kakuro/work")), "perfmodel/stats")))
    data = os.path.expanduser(_opt("--data", os.environ.get("DATA", os.path.expanduser("~/kakuro/data"))))
    extra = _opt("--extra", "")                         # matrices without a build here: graph statistics only
    names = sys.argv[1:] or ([] if extra else sorted(os.path.basename(d)[len("dld_S755_"):] for d in glob.glob(f"{hw}/dld_S755_*")))
    os.makedirs(out, exist_ok=True)
    jl = f"{out}/features.jsonl"
    done = {}
    if os.path.exists(jl):
        for line in open(jl):
            r = json.loads(line)
            done[r["name"]] = r
    by_matrix = {r["matrix"]: r for r in done.values()}
    ocache = {}
    for r in done.values():
        if "o_K" in r:
            ocache[r["genome"]] = {k: v for k, v in r.items() if k.startswith("o_")}
    for n in names:
        if n in done:
            continue
        d = f"{hw}/dld_S755_{n}"
        art = json.load(open(f"{d}/artifact_path.json"))
        p = art["params"]
        mfile = os.path.realpath(art["matrix"]["file"])
        base = os.path.basename(art["matrix"]["file"])
        genome = base.split("_")[0]
        rec = {"name": n, "genome": genome, "prefix": base[:-len("_A.npz")], "matrix": mfile,
               "classes": art["plan"]["classes"], "S": p["S"], "G": p["G"], "CHUNK": p["CHUNK"], "PROF": p["PROF"],
               "MAX_NNZ": p["MAX_NNZ"], "MAX_SLOTS": p["MAX_SLOTS"], "MAX_CH": p["MAX_CH"], "MAX_LOC": p["MAX_LOC"],
               "rounds": art["rounds"]}
        t0 = time.time()
        if mfile in by_matrix:                          # the same matrix and schedule under another name
            src = by_matrix[mfile]
            for k, v in src.items():
                if k not in rec:
                    rec[k] = v
        else:
            indptr, indices = load_csr(mfile)
            cut = np.load(art["matrix"]["cutoffs"]).astype(np.int64)
            rec.update(graph_stats(indptr, indices, cut))
            z = np.load(f"{d}/schedule.npz", allow_pickle=True)
            rec.update(sched_stats(indptr, indices, z["pi"], z["rnd"], p["S"], p["CHUNK"]))
            rec["model_T"] = float(z["model_T"]) if "model_T" in z.files else None
            del indptr, indices
            rec.update(orig_stats(genome, data, ocache))
            op = art["matrix"].get("outputs")
            if op and os.path.exists(op):
                rec["outputs"] = int(np.load(op, mmap_mode="r").shape[0])
        by_matrix[mfile] = rec
        done[n] = rec
        with open(jl, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{n}: K {rec['K']:,} nnz {rec['nnz']:,} L {rec['L']} NR {rec['NR']} ({time.time() - t0:.0f} s)", flush=True)
    for pre in [x for x in extra.split(",") if x]:
        n = "x_" + pre
        if n in done:
            continue
        t0 = time.time()
        mfile = os.path.realpath(f"{data}/{pre}_A.npz")
        genome = pre.split("_")[0]
        rec = {"name": n, "genome": genome, "prefix": pre, "matrix": mfile, "S": 755, "G": 27, "CHUNK": 1024}
        indptr, indices = load_csr(mfile)
        rec.update(graph_stats(indptr, indices, np.load(f"{data}/{pre}_cutoffs.npy").astype(np.int64)))
        del indptr, indices
        rec.update(orig_stats(genome, data, ocache))
        op = f"{data}/{pre}_outputs.npy"
        if os.path.exists(op):
            rec["outputs"] = int(np.load(op, mmap_mode="r").shape[0])
        done[n] = rec
        with open(jl, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{n}: K {rec['K']:,} nnz {rec['nnz']:,} L {rec['L']} ({time.time() - t0:.0f} s)", flush=True)
    # csv
    recs = [done[k] for k in sorted(done)]
    for r in recs:                                       # out-edges per source level (the apply work a level releases)
        for pre in ("", "o_"):
            if pre + "blk_edges" in r:
                r[pre + "oute_lvl"] = np.array(r[pre + "blk_edges"], dtype=np.int64).sum(axis=0).tolist()
    keys = []
    for r in recs:
        for k in r:
            if k not in keys and not k.endswith("blk_edges"):
                keys.append(k)
    with open(f"{out}/features.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in recs:
            row = []
            for k in keys:
                v = r.get(k, "")
                if isinstance(v, list):
                    v = ";".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in v)
                row.append(str(v).replace(",", " "))
            f.write(",".join(row) + "\n")
    print(f"wrote {out}/features.csv ({len(recs)} builds)")


if __name__ == "__main__":
    main()
