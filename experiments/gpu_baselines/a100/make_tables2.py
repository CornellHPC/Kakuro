#!/usr/bin/env python3
"""make_tables2.py -- markdown tables for the follow-ups from the records in raw/:
  power   raw/power/power_<graph>_<dtype>_cu132.json   (gpu_power.py)
  multi   raw/multi/multi_<set>.json                    (gpu_multi.py orch)
  mpca    raw/mpca/mpca_<graph>_check.json + raw/mpca/records/mpca_<graph>_<label>.jsonl
Wafer figures are constants from the CS-3 runs (not measured here)."""
import glob
import json
import os
import sys

import numpy as np

RATED_W = 27000.0
GRAPHS = ("chr21", "chr1", "chr1_1M")
NAME = {"chr21": "chr21 400k", "chr1": "chr1 400k", "chr1_1M": "chr1 1M"}
# wafer power iteration, standardized, graph stored once, 30 PCs, tol 1e-6, cap 3000, m = 8 (CS-3 runs)
# (pfs_*_std: seed-2024 starts, the first 10 runs of each job, means; steps and lam = range / max over the 10 runs)
WAFER_POWER = {"chr21": dict(steps="3,480–5,392", s=(0.88944, 0.88944), ms=0.20501, resid=1.19e-3, lam=5.28e-3, cos="n/a"),
               "chr1": dict(steps="3,520–5,632", s=(1.99487, 1.99487), ms=0.45029, resid=1.13e-3, lam=4.78e-3, cos="n/a"),
               "chr1_1M": dict(steps="3,216–3,872", s=(2.33376, 2.33376), ms=0.67317, resid=1.22e-3, lam=1.88e-4, cos="n/a")}
WAFER_LZ = {"chr21": (0.036724, 0.036724), "chr1": (0.059657, 0.059657), "chr1_1M": (0.095166, 0.095166)}   # Lanczos, seed-2024 start, mean of the first 10 runs


def rng(lo, hi, fmt="{:.2f}"):
    return fmt.format(lo) if abs(hi - lo) < 1e-12 else (fmt + "–" + fmt).format(lo, hi)


def power():
    print("| graph | prec. | steps GPU (wafer) | GPU s (wafer s) | GPU ms/step (wafer) | GPU ÷ wafer | converged |"
          " max resid GPU (wafer) | max λ err GPU (wafer) | cos > 0.999 GPU (wafer) | node kJ GPU (wafer at 27 kW) |"
          " GPU board kJ |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for g in GRAPHS:
        w = WAFER_POWER[g]
        for dt in ("float64", "float32"):
            f = f"raw/power/power_{g}_{dt}_cu132.json"
            if not os.path.exists(f):
                continue
            d = json.load(open(f))
            r = d["runs"][-1]
            c = r["check"]
            e = r.get("energy", {})
            wl, wh = w["s"]
            print(f"| {NAME[g]} | {'FP64' if dt == 'float64' else 'FP32'} | {r['steps']:,} ({w['steps']}) | "
                  f"{r['pca_s']:.2f} ({rng(wl, wh, '{:.3f}')}) | {r['ms_per_step']:.2f} "
                  f"({w['ms']:.3f}) | "
                  f"{rng(r['pca_s'] / wh, r['pca_s'] / wl, '{:.1f}')}× | "
                  f"{sum(r['comp_converged'])}/30 | {c['max_resid']:.2e} ({w['resid']:.2e}) | "
                  f"{c['max_lam_rel']:.1e} ({w['lam']:.1e}) | {c['n_cos_0999']}/30, min {c['min_cos']:.3f} ({w['cos']}) | "
                  f"{e.get('pm_energy_J', float('nan')) / 1e3:.1f} ({rng(RATED_W * wl / 1e3, RATED_W * wh / 1e3, '{:.1f}')}) | "
                  f"{e.get('pm_accel0_energy_J', float('nan')) / 1e3:.1f} |")


def multi():
    sets = {os.path.basename(f)[6:-5]: json.load(open(f)) for f in sorted(glob.glob("raw/multi/multi_*.json"))}
    print("Per job: solo (that GPU alone, the others loaded and idle) against all four at once; mean s per 30-PC PCA.\n")
    print("| set | rank: graph | FP64 solo | FP64 4 at once | slowdown | FP32 solo | FP32 4 at once | slowdown |"
          " check con64 / con32 (≤ 1e-6) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, d in sets.items():
        win = {(w["phase"], tuple(w["ranks"])): w for w in d["windows"]}
        for r, g in enumerate(d["graphs"]):
            gname = g.split("/data/")[-1].replace(".grg_spmv", "").replace("1M/chr1", "chr1 1M")
            cells = []
            for p in ("64", "32"):
                s = win.get((f"solo{p}", (r,)))
                c = win.get((f"con{p}", tuple(range(len(d["graphs"])))))
                so = s["per_rank_mean_s"][str(r)] if s else None
                co = c["per_rank_mean_s"][str(r)] if c else None
                cells += [f"{so:.3f}" if so else "—", f"{co:.3f}" if co else "—",
                          f"{(co / so - 1) * 100:+.1f} %" if so and co else "—"]
            wk = (d.get("workers") or [None] * 4)[r] or {}
            ch = [wk.get("phases", {}).get(p, {}).get("check", {}) for p in ("con64", "con32")]
            chs = " / ".join(f"{x.get('n_pass_1e6', '?')}/30" for x in ch)
            print(f"| {name} | {r}: {gname} | " + " | ".join(cells) + f" | {chs} |")
    print("\nNode energy per phase (pm_counters, one window per phase):\n")
    print("| set | phase | window s | makespan s | PCAs | node kJ | node J / PCA | GPU boards J / PCA | CPU J / PCA |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, d in sets.items():
        for w in d["windows"]:
            if w["phase"] == "idle_loaded":
                print(f"| {name} | idle, loaded | {w['seconds']:.2f} | | | {w.get('pm_energy_J', 0) / 1e3:.2f} "
                      f"({w.get('pm_energy_J', 0) / w['seconds']:.0f} W) | | | |")
                continue
            n = w["units"]
            acc = sum(w.get(f"pm_accel{i}_energy_J", 0) for i in range(4))
            print(f"| {name} | {w['phase']} {w['ranks']} | {w['seconds']:.2f} | {w['makespan_s']:.2f} | {n} | "
                  f"{w['pm_energy_J'] / 1e3:.2f} | {w['pm_energy_J'] / n:.0f} | {acc / n:.0f} | "
                  f"{w.get('pm_cpu_energy_J', 0) / n:.0f} |")
    print("\nThroughput energy per 30-PC PCA, four of the same graph at once (node energy of the con window / PCAs),"
          " against the wafer at its maximum rated 27 kW × its Lanczos PCA time (fixed start, mean of 10):\n")
    print("| graph | node J / PCA FP64 (solo) | node J / PCA FP32 (solo) | wafer J (27 kW) | wafer ÷ GPU node FP64 |"
          " PCAs / s, node FP64 |")
    print("|---|---:|---:|---:|---:|---:|")
    for g in GRAPHS:
        d = sets.get(f"h_{g}")
        if not d:
            continue
        win = {(w["phase"], tuple(w["ranks"])): w for w in d["windows"]}
        c64, c32 = win[("con64", (0, 1, 2, 3))], win[("con32", (0, 1, 2, 3))]
        s64, s32 = win.get(("solo64", (0,))), win.get(("solo32", (0,)))
        j64, j32 = c64["pm_energy_J"] / c64["units"], c32["pm_energy_J"] / c32["units"]
        wl, wh = WAFER_LZ[g]
        print(f"| {NAME[g]} | {j64:.0f} ({s64['pm_energy_J'] / s64['units']:.0f}) | "
              f"{j32:.0f} ({s32['pm_energy_J'] / s32['units']:.0f}) | {rng(RATED_W * wl, RATED_W * wh, '{:.0f}')} | "
              f"{rng(RATED_W * wl / j64, RATED_W * wh / j64, '{:.2f}')} | {c64['units'] / c64['makespan_s']:.2f} |")


def mpca():
    print("| graph | run | compute s (each timed run) | load s | e2e s | effective tol | max resid | ≤ 1e-6 |"
          " max λ err | cos > 0.999 |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for g in GRAPHS:
        f = f"raw/mpca/mpca_{g}_check.json"
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        for label, r in d.get("runs", {}).items():
            rj = f"raw/mpca/records/mpca_{g}_{label}.jsonl"
            recs = [json.loads(x) for x in open(rj) if x.strip()] if os.path.exists(rj) else []
            comp = ", ".join(f"{x['metrics']['compute']:.2f}" for x in recs)
            load = np.mean([x["metrics"]["load"] for x in recs]) if recs else float("nan")
            e2e = np.mean([x["metrics"]["e2e"] for x in recs]) if recs else float("nan")
            print(f"| {NAME[g]} | {label} | {comp} | {load:.2f} | {e2e:.2f} | {float(r['effective_tol']):.2e} | "
                  f"{r['max_resid']:.1e} | {r['n_resid_1e6']}/30 | {r['max_lam_rel']:.1e} | {r['n_cos_0999']}/30 |")
        oc = d.get("operator_check", {})
        print(f"| {NAME[g]} | operator check | Mikado X X^T vs A (P K P) A^T: rel. diff {oc.get('rel_diff', float('nan')):.1e}"
              f" | | | | | | | |")


if __name__ == "__main__":
    {"power": power, "multi": multi, "mpca": mpca}[sys.argv[1]]()
