#!/usr/bin/env python3
"""mir_pca.py — PCA / Lanczos launch totals of the aligned mirror builds from the twin's T_op, through the
per-launch decomposition of trsv/dld/twin/pca/pca_model.py (imported, not copied; nothing is written there).

    python3 mir_pca.py --t-op chr21=95700,chr1=277000 [--t-op-log chr21=..,chr1=..] [--t-op-held kgp1=..]

For each genome's build without the event log (and with it, if --t-op-log): every measured launch of
pca_meas.csv (dld_pca(1, 30); dld_lanczos(1, 8 / 64 / 120); the 96-step Lanczos run in 3 launches of 32) from
    T[dld_pca(m, nf)]     = m (T_op + a + b nf)
    T[dld_lanczos(m, j0)] = sum_k (T_op + 2 a + b (j + min(j, 2)))        (d = 0)
with (a, b) fitted on the OTHER genome's single-step launches (pca_model.fit_all: nothing of the predicted build
enters but T_op), once with the chip's measured T_op (the decomposition's own error) and once with the twin's.
--t-op-held: builds without the aligned start and without a measured operator launch (kgp1: ALIGN = 0, PROF = 0):
their Lanczos runs (blocking launches of 32 steps: + F_u per launch, pca_model.py table 5a) and queued dld_pca(m, 30)
launches from the twin's T_op alone, (a, b) from the two aligned builds. Nothing of these builds is in a fit.
"""
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "twin", "pca"))
import pca_model as PM                                              # noqa: E402


def arg(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


def kv(s):
    return {k: float(v) for k, v in (x.split("=") for x in s.split(","))} if s else {}


def table(grp, tw, name):
    out = []
    for g in ("chr21", "chr1"):
        if g not in tw or g not in grp:
            continue
        other = "chr1" if g == "chr21" else "chr21"
        a, b, rms = PM.fit_all([grp[other]])
        sha = grp[g]
        t_chip = PM.cyc(sha, "op1").mean()
        print(f" {name} {g}: T_op chip {t_chip:,.0f} (mean of {len(PM.cyc(sha, 'op1'))} launches, median "
              f"{np.median(PM.cyc(sha, 'op1')):,.0f}, max-min {PM.spread(PM.cyc(sha, 'op1')):.2f} %), twin "
              f"{tw[g]:,.0f} ({PM.pct(tw[g], t_chip):+.2f} %); a {a:.0f}, b {b:.1f} from {other}")
        print(f"   {'launch':28s} {'n':>2s} {'measured':>12s} {'rep %':>6s} | {'chip T_op':>12s} {'err %':>7s} | "
              f"{'twin T_op':>12s} {'err %':>7s} {'worst':>7s}")
        rows = [("dld_solve", PM.cyc(sha, "op1"), lambda t: t),
                ("dld_pca(1, 30)", PM.cyc(sha, "pca1", nf=30), lambda t: PM.t_pca(1, 30, t, a, b))]
        for nf in (8, 64, 120):
            rows.append((f"dld_lanczos(1, {nf})", PM.cyc(sha, "lz1", nf=nf), lambda t, nf=nf: PM.t_lz(1, nf, t, a, b)))
        for r in PM.sel(sha, "lzrun"):
            rows.append((f"Lanczos {r['steps']} steps, {r['launches']} x {r['m']}", np.array([r["cycles"]], dtype=float),
                         lambda t, r=r: PM.t_lz_run(r["steps"], r["m"], t, a, b)))
        for nm, v, f in rows:
            if not len(v):
                continue
            pc_, pt = f(t_chip), f(tw[g])
            w = max(PM.pct(pt, v.min()), PM.pct(pt, v.max()), key=abs)
            print(f"   {nm:28s} {len(v):2d} {v.mean():12,.0f} {PM.spread(v):6.2f} | {pc_:12,.0f} {PM.pct(pc_, v.mean()):+7.2f} | "
                  f"{pt:12,.0f} {PM.pct(pt, v.mean()):+7.2f} {w:+7.2f}")
            if nm != "dld_solve":
                out.append(PM.pct(pt, v.mean()))
    return out


def held(tw):
    out = []
    a0, b0, rms = PM.fit_all(list(PM.MIRT.values()))
    others = [s for s in PM.BUILDS if PM.bi(s, "MIRROR") and not PM.bi(s, "ALIGN") and PM.bi(s, "MAX_X") == 1
              and PM.sel(s, "lzrun")]
    ref = [s for s in others if PM.BUILDS[s]["first_log"].startswith("pca_dld_S755_c21_mir_std_20261129")][0]
    s32, s16 = PM.cyc(ref, "lzrun", m=32), PM.cyc(ref, "lzrun", m=16)
    f_u = (s16.mean() - s32.mean()) / (PM.sel(ref, "lzrun", m=16)[0]["launches"] - PM.sel(ref, "lzrun", m=32)[0]["launches"])
    print(f" held out (ALIGN = 0, no operator launch measured): a {a0:.0f}, b {b0:.1f} from the two aligned builds, F_u {f_u:.0f} "
          f"per blocking launch (pca_model.py 5a)")
    print(f"   {'launch':44s} {'n':>2s} {'measured':>12s} {'rep %':>6s} | {'twin T_op':>12s} {'err %':>7s}   implied T_op")
    for g, t in tw.items():
        for sha in others:
            if PM.BUILDS[sha]["genome"] != g:
                continue
            for n, nl, mm in sorted({(r["steps"], r["launches"], r["m"]) for r in PM.sel(sha, "lzrun")}):
                v = PM.cyc(sha, "lzrun", steps=n, launches=nl)
                p = PM.t_lz_run(n, mm, t, a0, b0, 0.0, f_u)
                imp = t + (v.mean() - p) / n
                print(f"   {PM.label(sha) + f' Lanczos {n} steps, {nl} x {mm}':44s} {len(v):2d} {v.mean():12,.0f} {PM.spread(v):6.2f} | "
                      f"{p:12,.0f} {PM.pct(p, v.mean()):+7.2f}   {imp:,.0f}")
                out.append(PM.pct(p, v.mean()))
            for m in (8, 1):
                v = PM.cyc(sha, "pcaq", m=m)
                if len(v):
                    p = m * (t + a0 + 30 * b0)
                    print(f"   {PM.label(sha) + f' dld_pca({m}, 30) queued':44s} {len(v):2d} {v.mean():12,.0f} {PM.spread(v):6.2f} | "
                          f"{p:12,.0f} {PM.pct(p, v.mean()):+7.2f}   {t + (v.mean() - p) / m:,.0f}")
                    out.append(PM.pct(p, v.mean()))
    return out


def main():
    tw, twl, twh = kv(arg("--t-op")), kv(arg("--t-op-log")), kv(arg("--t-op-held"))
    e = table(PM.MIRT, tw, "no log")
    if twl:
        e += table(PM.MIRP, twl, "with the log")
    if twh:
        eh = np.array(held(twh))
        print(f" held-out builds with the twin's T_op: {len(eh)} runs / launches, |err| mean {np.abs(eh).mean():.2f} %, max "
              f"{np.abs(eh).max():.2f} %")
    if e:
        e = np.array(e)
        print(f" PCA / Lanczos launch totals with the twin's T_op: {len(e)} launches / runs, |err| mean {np.abs(e).mean():.2f} %, "
              f"max {np.abs(e).max():.2f} %")


if __name__ == "__main__":
    main()
