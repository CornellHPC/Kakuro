#!/usr/bin/env python3
"""twin_replay.py — the main-thread half of the twin, checked and fitted on the chip's own event log.

    python3 twin_replay.py <prof_events.npz> <twin_tables.npz> [<log> <tables> ...] [--stride 8[,8]]
                           [--out costs.npz] [--costs other.npz] [--diag prev,cur] [--paths]

Several logs: the fit pools them. A log is the chip's (prof_events.npz) or the twin's (twin.py --save-log).

1. Replays the kernel's task logic (twin_logic.h) on every PE against the log: the events must match one for one.
2. Every pair of consecutive events of a PE is a segment with a known code path. The path is the tuple of the
   segment's discrete features (which term ended each condition, ...): task code is deterministic, so a path has ONE
   cost, plus a linear term in the work it did (nonzeros, slots, ...). Streams only add to it, so a path's cost is
   the low edge of its durations. cost = base[pair, path] + coef[pair] . work.
--costs: do not fit; score another log's cost model on this log (held-out check of the main-thread model).
--diag: the paths of one pair of events with their durations.
"""
import ctypes
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evlog as E                                                   # noqa: E402

EVN = E.NAMES + ["START", "FINISH"]
FEAT = ["icol1", "icol2", "icol3", "icolP", "istg1", "istg2", "istg3", "istgP", "pack1", "pack2", "pack3", "pack4",
        "packP", "ts1", "ts2", "ts3", "tsit", "fin1", "fin2", "fin3", "fin4", "fin5", "sfin", "bcpend", "nz", "hasnz",
        "y", "red", "hasred", "x", "zlen", "zero", "loc", "hasloc", "s1fin", "istgL", "xblk", "s2k", "sroot", "hasts",
        "hasy", "bz", "bzlen", "role"]
WORK = ["nz", "y", "red", "x", "zlen", "loc", "tsit", "bzlen"]     # linear terms
IMPLIED = ["icolP", "istgP", "packP", "sfin"]                       # given by the pair of events itself
WI = [FEAT.index(w) for w in WORK]
DI = [i for i in range(len(FEAT)) if i not in WI and FEAT[i] not in IMPLIED]   # the path: 2 bits each, in this order
assert 2 * len(DI) <= 64


class ReplayOut(ctypes.Structure):
    _fields_ = [("n_seg", ctypes.c_int64), ("n_seg_all", ctypes.c_int64), ("n_mismatch", ctypes.c_int64),
                ("n_unfinished", ctypes.c_int64)] + [(k, ctypes.c_int32 * 16) for k in
                                                     ("mm_pe", "mm_i", "mm_want_ev", "mm_want_pc", "mm_got_ev",
                                                      "mm_got_pc", "mm_task")]


def build(name, src, extra=()):
    so = os.path.join(HERE, f"lib{name}.so")
    srcs = [os.path.join(HERE, s) for s in src]
    if not os.path.exists(so) or any(os.path.getmtime(s) > os.path.getmtime(so) for s in srcs):
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", *extra, "-o", so, srcs[0], "-lm"], check=True)
    return ctypes.CDLL(so)


def pe_counts(tabs, S):
    """n_row, n_col of every PE: the pieces of its lane / of its column class (the diagonal applies its own)."""
    n_row = (tabs["len_row"] > 0).sum(axis=1).astype(np.int16)
    n_col = (tabs["len_col"] > 0).sum(axis=1).astype(np.int16)
    diag = np.arange(S) * S + np.arange(S)
    n_col[diag] = n_row[diag]
    return n_row, n_col


def i32(a):
    return np.ascontiguousarray(a, dtype=np.int32)


def ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def check_build(par):
    cp = par["cparams"]
    for k, v in (("COMBINE", 1), ("COLBUF", 2), ("AUTOZERO", 1), ("TRIM", 0), ("XTAB", 1), ("NB", 1)):
        assert int(cp.get(k, v)) == v, f"the twin's logic is for {k}={v}, the build has {cp.get(k)}"
    assert int(cp["MAX_TS"]) >= par["NR"]
    # twin_mir: a half of a mirror build (mir_prep.py sets mode 1 = UP, 2 = DOWN in the transposed frame)
    assert (int(par.get("mode", 0)) != 0) == (int(cp.get("MIRROR", 0)) == 1), "mode 1 / 2 is for MIRROR = 1 builds"


def tab_arrays(tabs):
    return [i32(tabs[k]) for k in ("len_row", "len_col", "need", "red_cnt", "x_cnt", "nz_cnt", "y_cnt", "loc_cnt",
                                   "q_row", "q_col")]


def replay(L, tabs, par, stride=8, phase=0):
    lib = build("twin_replay", ["twin_replay.c", "twin_logic.h"])
    assert lib.twin_nfeat() == len(FEAT)
    S, G, MC, NR = par["S"], par["G"], par["MAX_CH"], par["NR"]
    check_build(par)
    n = S * S
    n_row, n_col = pe_counts(tabs, S)
    ids = np.ascontiguousarray(L.ids.T)
    pcs = np.ascontiguousarray(L.pcs.T)
    tt = np.ascontiguousarray(L.t.T)
    PROF = ids.shape[1]
    cap = int(L.n_ev[phase::stride].sum() + 2 * n // stride + 1000)
    o_pair = np.zeros(cap, dtype=np.uint8)
    o_dur = np.zeros(cap, dtype=np.int32)
    o_flags = np.zeros(cap, dtype=np.uint8)
    o_pe = np.zeros(cap, dtype=np.int32)
    o_piece = np.zeros(cap, dtype=np.int16)
    o_t0 = np.zeros(cap, dtype=np.int32)
    o_feat = np.zeros((cap, len(FEAT)), dtype=np.uint16)
    R = ReplayOut()
    T = tab_arrays(tabs)
    skip = getattr(L, "skip", None)
    skip = None if skip is None else np.ascontiguousarray(skip.T, dtype=np.uint8)
    mm_at = np.full(n, -1, dtype=np.int32)
    lib.replay(S, G, MC, NR, int(par.get("XC", par["cparams"].get("XC", 1))), PROF, *[ptr(a) for a in T], ptr(n_row),
               ptr(n_col), int(par.get("mode", 0)), 2 * int(par["cparams"]["CHUNK"]), ptr(skip) if skip is not None else None,
               ptr(mm_at), ptr(ids), ptr(pcs), ptr(tt), ptr(i32(L.n_ev)), ptr(i32(L.end)), stride, phase, ctypes.c_int64(cap),
               ptr(o_pair), ptr(o_dur), ptr(o_flags), ptr(o_pe), ptr(o_piece), ptr(o_t0), ptr(o_feat), ctypes.byref(R))
    m = int(R.n_seg)
    # a log merged from windows (mir_prep.py): a mismatch at or after a window's first entry is the splice of two
    # launches whose tasks ran in another order, not the logic: how far after the last seam each mismatch is
    seam = None
    if skip is not None and (mm_at >= 0).any():
        bad = np.flatnonzero(mm_at >= 0)
        sk = skip[bad]                                            # [bad PE, entry]
        idx = np.arange(sk.shape[1])[None, :]
        last = np.where(sk & (idx <= mm_at[bad][:, None]), idx, -1).max(axis=1)
        dist = np.where(last >= 0, mm_at[bad] - last, 10 ** 6)
        seam = dict(at=int((dist == 0).sum()), within8=int(((dist > 0) & (dist <= 8)).sum()),
                    within40=int(((dist > 8) & (dist <= 40)).sum()), later=int(((dist > 40) & (dist < 10 ** 6)).sum()),
                    before_any=int((dist == 10 ** 6).sum()))
    info = dict(seam=seam, n_seg=m, n_seg_all=int(R.n_seg_all), n_mismatch=int(R.n_mismatch), n_unfinished=int(R.n_unfinished),
                mismatches=[dict(pe=R.mm_pe[i], i=R.mm_i[i], want=(R.mm_want_ev[i], R.mm_want_pc[i]),
                                 got=(R.mm_got_ev[i], R.mm_got_pc[i]), task=R.mm_task[i])
                            for i in range(min(16, int(R.n_mismatch)))])
    return dict(pair=o_pair[:m], dur=o_dur[:m], flags=o_flags[:m], pe=o_pe[:m], piece=o_piece[:m], t0=o_t0[:m],
                feat=o_feat[:m]), info


def path_key(feat):
    d = feat[:, DI].astype(np.uint64)
    assert d.max() <= 3, "a discrete feature above 3 does not fit the path key"
    key = np.zeros(len(feat), dtype=np.uint64)
    for j in range(len(DI)):
        key |= d[:, j] << np.uint64(2 * j)
    return key


def is_gap(pr):
    return ((pr >> 4) in (E.TASK_END, 15)) and ((pr & 15) in E.TASK_START)


# Pairs that run the same code as another pair after their first statements: the work coefficients are that pair's
# (a diagonal's apply always has its multicast running, so its own regression would take the multicast's dilation
# for work).
TIED = {(E.COL_DONE, E.APPLY_END): (E.COL_ISSUE, E.APPLY_END),
        (E.BC_ISSUE, E.ROOT_APPLY_END): (E.COL_ISSUE, E.APPLY_END),
        (E.LOC_END, E.ROOT_APPLY_END): (E.COL_ISSUE, E.APPLY_END)}
TIED = {a * 16 + b: c * 16 + d for (a, b), (c, d) in TIED.items()}
ROOT_EV = (E.LOC_END, E.BC_ISSUE, E.BC_DONE, E.ROOT_APPLY_END)
# Measured on the quiet cases of both logs (zeroing a piece's buffer, @fmovs of a constant: 401 / 259 / 187 / 135
# cycles less the pack's other terms for 1024 / 512 / 256 / 64 words): 71 cycles per 256 words. Its own regression
# cannot find it: a PE that zeroes always has streams running.
FIXED = {E.PACK_START * 16 + E.PACK_END: {"zlen": 71.0 / 256.0}}


def concat(sgs):
    return {k: np.concatenate([g[k] for g in sgs]) for k in sgs[0]} if len(sgs) > 1 else sgs[0]


def decode_key(k):
    return {FEAT[DI[j]]: int((int(k) >> (2 * j)) & 3) for j in range(len(DI)) if (int(k) >> (2 * j)) & 3}


def path_lowq(pr, k, lowq):
    """The quantile that is a path's floor. A path whose code runs with a stream of its own PE always moving (the
    diagonal under its multicast, a plain send just issued) is at its floor only rarely."""
    f = decode_key(k)
    if f.get("s2k", 0) == 1:
        return 0.5
    if (pr >> 4) in ROOT_EV or (pr & 15) in ROOT_EV or f.get("icol1") or f.get("sroot"):
        return 1.0
    return lowq


def fit_costs(sg, log=print, lowq=5.0, paths=False):
    """Returns the model: pair[], key[], base[], n[] (one row per path), coef[256, len(WORK)]."""
    pair, dur = sg["pair"], sg["dur"].astype(np.float64)
    key = path_key(sg["feat"])
    Xw_all = sg["feat"][:, WI].astype(np.float64)
    m_pair, m_key, m_base, m_n = [], [], [], []
    coef = np.zeros((256, len(WORK)))
    bases = {}
    HM = (3 << (2 * DI.index(FEAT.index("hasnz")))) | (3 << (2 * DI.index(FEAT.index("hasy"))))
    prs = [int(p) for p in np.unique(pair) if not is_gap(p)]
    for pr in [p for p in prs if p not in TIED] + [p for p in prs if p in TIED]:
        m = pair == pr
        y, Xw = dur[m], Xw_all[m]
        uk, inv, cnt = np.unique(key[m], return_inverse=True, return_counts=True)
        tied = pr in TIED
        var = (Xw.std(axis=0) > 0) & (not tied)
        cfix = coef[TIED[pr]].copy() if tied else np.zeros(len(WORK))
        for k, v in FIXED.get(pr, {}).items():
            cfix[WORK.index(k)] = v
            var[WORK.index(k)] = False
        c = cfix.copy()
        yfix = Xw @ cfix
        order = np.argsort(inv, kind="stable")
        bounds = np.r_[0, np.cumsum(cnt)]
        lq = [path_lowq(pr, k, lowq) for k in uk]

        def group_low(v):
            vs = v[order]
            return np.array([np.percentile(vs[bounds[k]:bounds[k + 1]], lq[k]) for k in range(len(uk))])

        def group_mean(v, w):
            s = np.bincount(inv, weights=v * w, minlength=len(uk))
            nn = np.bincount(inv, weights=w, minlength=len(uk))
            return s / np.maximum(nn, 1.0)

        keep = np.ones(len(y), dtype=bool)
        for it in range(14):
            if var.any():
                w = keep.astype(np.float64)
                yv = y - yfix
                yc = (yv - group_mean(yv, w)[inv])[keep]
                Xc = (Xw[:, var] - np.stack([group_mean(Xw[:, j], w) for j in np.flatnonzero(var)], axis=1)[inv])[keep]
                cc, *_r = np.linalg.lstsq(Xc, yc, rcond=None)
                c = cfix.copy()
                c[var] = cc
            r0 = y - Xw @ c
            base = group_low(r0)
            if tied:
                # The paths of a tied pair that differ only in "has nonzeros" / "has outputs" run the reference
                # pair's code for those: their bases differ by the reference pair's steps. The plain path (neither)
                # sets the family when it has the samples: it is the one that is quiet often enough.
                rb = bases[TIED[pr]]
                fam = {}
                for i, k in enumerate(uk):
                    fam.setdefault(int(k) & ~HM, []).append(i)
                for idx in fam.values():
                    if any((int(uk[i]) & HM) not in rb for i in idx):
                        continue
                    plain = [i for i in idx if (int(uk[i]) & HM) == 0 and cnt[i] >= 100]
                    an = plain[0] if plain else max(idx, key=lambda i: cnt[i])
                    b_an = base[an] - rb[int(uk[an]) & HM]
                    for i in idx:
                        base[i] = b_an + rb[int(uk[i]) & HM]
            r = r0 - base[inv]
            keep = (r <= 1.5) & (r >= -4.0)
        coef[pr] = c
        bases[pr] = {int(k): float(b_) for k, b_ in zip(uk, base)}
        m_pair += [pr] * len(uk)
        m_key += uk.tolist()
        m_base += base.tolist()
        m_n += cnt.tolist()
        q = np.percentile(r, [0.1, 1, 10, 50, 90, 99]).round(1).tolist()
        terms = "  ".join(f"{WORK[j]}={c[j]:.3f}" for j in np.flatnonzero(c)) + ("  (tied)" if tied else "")
        log(f"  {EVN[pr >> 4]:>14s} -> {EVN[pr & 15]:14s} n={int(m.sum()):9,} paths {len(uk):3d} in the band "
            f"{100 * keep.mean():5.1f} %  resid p0.1/1/10/50/90/99 = {q}  mean {r.mean():+.2f} of {y.mean():.1f}   "
            f"base {base.min():.0f}..{base.max():.0f}  {terms}")
        if paths:
            rs = r[order]
            for k in np.argsort(-cnt):
                rr = rs[bounds[k]:bounds[k + 1]]
                log(f"        n={int(cnt[k]):9,} base {base[k]:7.1f}  resid p0.1/1/5/25/50/90 = "
                    f"{np.percentile(rr, [0.1, 1, 5, 25, 50, 90]).round(1).tolist()}  {decode_key(uk[k])}")
    return dict(pair=np.array(m_pair, dtype=np.uint8), key=np.array(m_key, dtype=np.uint64),
                base=np.array(m_base), n=np.array(m_n, dtype=np.int64), coef=coef)


def predict(sg, M):
    """Model cost of every segment (nan: gap, or a path the model has not seen)."""
    pair = sg["pair"]
    key = path_key(sg["feat"])
    pred = np.full(len(pair), np.nan)
    Xw = sg["feat"][:, WI].astype(np.float64)
    for pr in np.unique(pair):
        if is_gap(pr):
            continue
        m = np.flatnonzero(pair == pr)
        mm = M["pair"] == pr
        if not mm.any():
            continue
        ks, bs = M["key"][mm], M["base"][mm]
        o = np.argsort(ks)
        ks, bs = ks[o], bs[o]
        pos = np.clip(np.searchsorted(ks, key[m]), 0, len(ks) - 1)
        ok = ks[pos] == key[m]
        p = bs[pos] + Xw[m] @ M["coef"][pr]
        p[~ok] = np.nan
        pred[m] = p
    return pred


def score(sg, M, log=print, per_pair=True):
    pair, dur = sg["pair"], sg["dur"].astype(np.float64)
    pred = predict(sg, M)
    gap = np.array([is_gap(p) for p in range(256)])[pair]
    known = np.isfinite(pred)
    if per_pair:
        for pr in np.unique(pair[~gap]):
            m = pair == pr
            k = m & known
            if not k.any():
                log(f"  {EVN[pr >> 4]:>14s} -> {EVN[pr & 15]:14s} n={int(m.sum()):9,}  NOT IN THE MODEL")
                continue
            r = dur[k] - pred[k]
            log(f"  {EVN[pr >> 4]:>14s} -> {EVN[pr & 15]:14s} n={int(m.sum()):9,} unseen paths {int((m & ~known).sum()):7,}  "
                f"resid p0.1/1/10/50/90/99 = {np.percentile(r, [0.1, 1, 10, 50, 90, 99]).round(1).tolist()}  "
                f"mean {r.mean():+.2f} of {dur[k].mean():.1f}")
    k = known & ~gap
    q = k & (sg["flags"] == 0)
    log(f"  task code: {int((~gap).sum()):,} segments, {int((~gap & ~known).sum()):,} on paths the model has not seen "
        f"({100 * dur[~gap & ~known].sum() / dur[~gap].sum():.3f} % of the cycles). Measured {dur[k].sum():,.0f}, model "
        f"{pred[k].sum():,.0f}: the streams add {100 * (dur[k].sum() / pred[k].sum() - 1):+.3f} %. With no op in flight: "
        f"measured {dur[q].sum():,.0f} model {pred[q].sum():,.0f} ({100 * (pred[q].sum() / max(1.0, dur[q].sum()) - 1):+.4f} %)")
    return pred


def save_model(path, M):
    np.savez(path, feat=np.array(FEAT), work=np.array(WORK), ev=np.array(EVN), **M)


def load_model(path):
    z = np.load(path)
    assert list(z["feat"]) == FEAT and list(z["work"]) == WORK, "a cost model of another feature set"
    return {k: z[k] for k in ("pair", "key", "base", "n", "coef")}


def main():
    def arg(name, default=None, cast=str):
        if name in sys.argv:
            i = sys.argv.index(name)
            v = cast(sys.argv[i + 1])
            del sys.argv[i:i + 2]
            return v
        return default
    strides = [int(x) for x in arg("--stride", "8").split(",")]
    out = arg("--out")
    costs = arg("--costs")
    diag = arg("--diag")
    paths = "--paths" in sys.argv
    if paths:
        sys.argv.remove("--paths")
    t0 = time.perf_counter()
    files = sys.argv[1:]
    assert files and len(files) % 2 == 0, "usage: twin_replay.py <log> <tables> [<log> <tables> ...]"
    sgs, Ls = [], []
    for i in range(0, len(files), 2):
        L = E.load(files[i])
        tabs, par = E.load_tables(files[i + 1])
        stride = strides[min(i // 2, len(strides) - 1)]
        sg, info = replay(L, tabs, par, stride=stride)
        print(f"[{time.perf_counter() - t0:.1f}s] {files[i]}: {info['n_seg_all']:,} segments on all PEs, "
              f"{info['n_seg']:,} kept (1 PE in {stride}); PEs whose log does not match the logic: "
              f"{info['n_mismatch']:,}; not finished: {info['n_unfinished']:,}")
        if info["seam"]:
            print(f"   mismatches by entries after the last window seam before them: {info['seam']} (before_any: "
                  f"in the first window = the logic's)")
        for mm in info["mismatches"][:8]:
            w, g = mm["want"], mm["got"]
            print(f"   mismatch PE {mm['pe']} ({mm['pe'] // L.S},{mm['pe'] % L.S}) entry {mm['i']} task {mm['task']}: "
                  f"logic {EVN[w[0]] if w[0] >= 0 else 'a task start'}({w[1]}), log "
                  f"{EVN[g[0]] if g[0] >= 0 else 'end'}({g[1]})")
        sgs.append(sg)
        Ls.append(L)
    sg, L = sgs[0], Ls[0]
    if diag:
        a, b = (EVN.index(v) for v in diag.split(","))
        m = sg["pair"] == a * 16 + b
        R = E.roles(L.S, L.G)
        pe = sg["pe"][m]
        role = np.where(R["root"][pe], 0, np.where(R["has_s1"][pe], 1, np.where(R["leader"][pe], 2, 3)))
        X = np.c_[role, sg["flags"][m], sg["feat"][m][:, DI], sg["feat"][m][:, WI] > 0]
        d = sg["dur"][m]
        u, inv, cnt = np.unique(X, axis=0, return_inverse=True, return_counts=True)
        print(f"{diag}: {int(m.sum()):,} segments, {len(u)} combinations (role 0 root, 1 two-op leader, 2 other leader, "
              f"3 member; flags; path; work terms as present / absent)")
        names = ["role", "flags"] + [FEAT[i] for i in DI] + WORK
        for k in np.argsort(-cnt)[:40]:
            dd = d[inv == k]
            on = "  ".join(f"{names[j]}={int(u[k, j])}" for j in range(len(names)) if u[k, j])
            print(f"   n={int(cnt[k]):9,}  dur p1/10/50/90 = {np.percentile(dd, [1, 10, 50, 90]).round(0).tolist()}   {on}")
        return
    if costs:
        for f, g in zip(files[0::2], sgs):
            print(f"scoring {costs} on {f}:")
            score(g, load_model(costs))
        return
    M = fit_costs(concat(sgs), paths=paths)
    for f, g in zip(files[0::2], sgs):
        print(f"the fitted model ({len(M['key'])} paths) on {f}:")
        score(g, M, per_pair=len(sgs) > 1)
    if out:
        save_model(out, M)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
