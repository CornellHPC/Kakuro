#!/usr/bin/env python3
"""Markdown tables for RESULTS.md (`lanczos`: PCA times, `energy`: energy) straight from raw/lanczos/*_{cu132,whl1298}.json.
Wafer figures are constants from the CS-3 runs (labeled there), energy = 27 kW maximum rated system power x time."""
import json, os, sys
import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw", "lanczos")
LIBS = [("cu132", "13.2 (12.7.10.1)"), ("whl1298", "wheel 12.9.8.2")]
GRAPHS = ["chr21", "chr1", "chr1_1M"]
NAME = {"chr21": "chr21 400k", "chr1": "chr1 400k", "chr1_1M": "chr1 1M"}
# wafer 30-PC Lanczos, 96 steps, start -> readout: the CS-3 runs with the GPU runs' seed-2024 start (pfs_c21_std,
# pfs_c1_std: top-level RESULTS.md section 4; pfs_1m1_std: trsv/dld/studies/pca_alloc/c1_1m_stats.tsv), mean of the first 10 runs
WAFER_PCA = {"chr21": (0.036724, 0.036724), "chr1": (0.059657, 0.059657), "chr1_1M": (0.095166, 0.095166)}
RATED_W = 27_000.0


def rng(lo, hi, fmt):
    return fmt.format(lo) if abs(hi - lo) < 1e-12 else (fmt + "–" + fmt).format(lo, hi)


def fj(x):
    return f"{x:,.0f}" if x >= 100 else f"{x:.3g}"


def load(g, dt, lib):
    p = os.path.join(D, f"{g}_{dt}_{lib}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def lanczos():
    print("| graph | cuSPARSE | dtype | steps | total s (3 timed runs) | mean s | first run in process (s, untimed) | ms/step | Ritz + readout s | max resid. (last run) | ≤ 1e-6 | max λ rel. vs FP64 ref. | wafer 96 steps (s) | GPU / wafer | job |")
    print("|---|---|---|---:|---|---:|---:|---|---|---:|---:|---:|---|---|---|")
    for g in GRAPHS:
        for lib, lname in LIBS:
            for dt in ("float64", "float32"):
                r = load(g, dt, lib)
                if r is None:
                    continue
                runs = [x for x in r["runs"] if x.get("timed")]
                tot = [x["total_s"] for x in runs]
                mps = [x["ms_per_step"] for x in runs]
                rr = [x["ritz_readout_s"] for x in runs]
                last = runs[-1]
                lo, hi = WAFER_PCA[g]
                m = float(np.mean(tot))
                print(f"| {NAME[g]} | {lname} | {'FP64' if dt == 'float64' else 'FP32'} | {sorted(set(x['steps'] for x in runs))[0]} | "
                      f"{' / '.join(f'{t:.4f}' for t in tot)} | **{m:.3f}** | {[x for x in r['runs'] if not x.get('timed')][0]['total_s']:.4f} | {min(mps):.2f}–{max(mps):.2f} | {min(rr):.3f}–{max(rr):.3f} | "
                      f"{last['max_resid']:.2e} | {last['n_pass_1e6']}/30 | {last['max_lam_rel_vs_ref']:.1e} | {rng(lo, hi, '{:.4f}')} | "
                      f"{rng(m / hi, m / lo, '{:.1f}')}× | {r['job']} |")


def energy():
    print("| graph | cuSPARSE | dtype | unit | units | s | per unit | node J / unit (W) | GPU 0 J / unit, pm_counters (W) | GPU 0 J / unit, NVML | idle node / GPU 0 W | wafer at 27 kW rated, J / unit (not measured) | job |")
    print("|---|---|---|---|---:|---:|---|---|---|---|---|---|---|")
    for g in GRAPHS:
        for lib, lname in LIBS:
            for dt in ("float64", "float32"):
                r = load(g, dt, lib)
                if r is None or "energy_up_solves" not in r:
                    continue
                i = r["energy_idle_3s"]
                idle = f"{i['pm_energy_J'] / i['seconds']:.0f} / {i['pm_accel0_energy_J'] / i['seconds']:.0f}"
                for key, unit in (("energy_up_solves", "UP product"), ("energy_pca_runs", "30-PC PCA")):
                    e = r[key]
                    u, s = e["units"], e["seconds"]
                    per = f"{s / u * 1e3:.3f} ms" if unit == "UP product" else f"{s / u:.3f} s"
                    if unit == "30-PC PCA":
                        lo, hi = WAFER_PCA[g]
                        waf = rng(RATED_W * lo, RATED_W * hi, "{:,.0f}")
                    else:
                        waf = "see text"
                    print(f"| {NAME[g]} | {lname} | {'FP64' if dt == 'float64' else 'FP32'} | {unit} | {u} | {s:.3f} | {per} | "
                          f"{fj(e['pm_energy_J'] / u)} ({e['pm_energy_J'] / s:.0f}) | {fj(e['pm_accel0_energy_J'] / u)} ({e['pm_accel0_energy_J'] / s:.0f}) | "
                          f"{fj(e['nvml_J'][0] / u)} | {idle} | {waf} | {r['job']} |")


if __name__ == "__main__":
    {"lanczos": lanczos, "energy": energy}[sys.argv[1]]()
