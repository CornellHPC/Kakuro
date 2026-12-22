#!/usr/bin/env python3
"""base_table.py <base_pm.py output> [sealed_gen file]: the baselines of the general factors as a markdown table
(times in ms, medians; best level = the fastest of the level-scheduled thread counts, with its thread count), and,
with the sealed prediction file, the wafer's predicted kernel time (lane model cycles / 750 MHz; a prediction, not a
measurement) next to the factor each wafer case solves."""
import json
import sys

rows = [json.loads(ln[5:]) for ln in open(sys.argv[1]) if ln.startswith("BASE,")]
pred = {}
if len(sys.argv) > 2:
    for ln in open(sys.argv[2]):
        if ln.startswith("PRED_GEN,"):
            f = ln.strip().split(",")
            kv = dict(x.split("=", 1) for x in f[2:] if "=" in x)
            pred.setdefault(kv["matrix"], []).append((f[1], kv["sched"], float(kv["lane"])))
r0 = rows[0]
print(f"CPU {r0['cpu']}, GPU {r0['gpu']}, {r0['reps']} solves per number, scipy {r0['scipy']}\n")
print("| factor | rows | nnz | levels | cuSPARSE solve f64 / f32 | cuSPARSE analysis f64 | one call f64 | serial C f64 / f32 "
      "| best level-scheduled f64 (threads) | scipy f64 | wafer, lane model (case: ms) |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    lv = {int(k.split("_")[1][5:]): v for k, v in r.items() if k.startswith("c_level") and k.endswith("_f64_ms")}
    bt = min(lv, key=lv.get)
    errs = [v for k, v in r.items() if k.endswith("_err")]
    assert max(errs) < 1e-4, (r["name"], max(errs))
    w = "; ".join(f"{n} ({s}): {c / 750e3:.3f}" for n, s, c in pred.get(r["name"], [])) or "-"
    print(f"| {r['name']} | {r['rows']:,} | {r['nnz']:,} | {r['levels']:,} | {r['gpu_solve_f64_ms']:.3f} / "
          f"{r['gpu_solve_f32_ms']:.3f} | {r['gpu_analysis_f64_ms']:.1f} | {r['gpu_oneshot_f64_ms']:.2f} | "
          f"{r['c_serial_f64_ms']:.3f} / {r['c_serial_f32_ms']:.3f} | {lv[bt]:.3f} ({bt}) | {r['scipy_f64_ms']:.2f} | {w} |")
print(f"\nlargest error against the serial float64 solve: f64 results "
      f"{max(v for r in rows for k, v in r.items() if k.endswith('_err') and 'f32' not in k):.1e}, "
      f"f32 results {max(v for r in rows for k, v in r.items() if k.endswith('_err') and 'f32' in k):.1e}")
