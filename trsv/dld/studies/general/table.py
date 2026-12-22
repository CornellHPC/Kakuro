#!/usr/bin/env python3
"""table.py [name ...] — the study's numbers from the json files of prep.py / gate.py / lane_pred.py / cpu.py."""
import glob
import json
import os
import sys

import gen_lib as g

NAMES = sys.argv[1:] or list(g.SS_NAMES) + ["lap2d:300", "lap2d:1000", "lap2d:1500"] + [
    n + "+mc" for n in ("ecology2", "apache2", "thermal2", "G3_circuit")]


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


print("MATRIX  name | rows | nnz(L) | levels | rows/level max / mean | in-degree max | factor")
for n in NAMES:
    s = load(g.prefix(n) + "_stats.json")
    if not s:
        continue
    print(f"MATRIX  {n} | {s['rows']:,} | {s['nnz_L']:,} | {s['levels']:,} | {s['rows_per_level_max']:,} / "
          f"{s['rows_per_level_mean']:,.0f} | {s['in_degree_max']:,} | {s['kind']}"
          + (f" (pattern residual {s['pattern_residual']:.1e}, nnz(L) = nnz(tril A) = {s.get('ic0_nnz_tril_A', s.get('nnz_tril_A')):,})"
             if "pattern_residual" in s else ""))
print()
print("PLAN  name | classes | rounds | CHUNK | bytes/PE | MAX_CH | MAX_NNZ | MAX_SLOTS | MAX_LOC | accepts | fails | "
      "full plan | lane T (cycles) | ms @750MHz | P (cs3) | P1 path")
for n in NAMES:
    for gf in sorted(glob.glob(g.prefix(n) + "_S755_*_gate.json")):
        G = load(gf)
        tag = os.path.basename(gf)[len(os.path.basename(g.prefix(n))) + len("_S755_"):-len("_gate.json")]
        z = G["sizes"]
        M = load(f"{g.prefix(n)}_S755_{tag}_model.json") or {}
        f = G["full"]
        full = (("= gate" if f.get("gate_equals_plan") else "DIFFERS") if f.get("ok") else f.get("error", "error")) \
            if f.get("ran") else "not run (host RAM)"
        b = M.get("bound")
        P = f"{b['cs3:a=15:p=6']['P']:,.0f}" if isinstance(b, dict) else "n/a"
        T = M.get("lane_T")
        print(f"PLAN  {n} | {tag} | {z['NR']:,} | {z['CHUNK']} | {z['bytes']:,} | {z['MAX_CH']:,} | {z['MAX_NNZ']:,} | "
              f"{z['MAX_SLOTS']:,} | {z['MAX_LOC']:,} | {'yes' if G['accepts'] else 'NO'} | "
              f"{'; '.join(G['failing']) or '-'} | {full} | " + (f"{T:,.0f} | {T / 750e3:.3f}" if T else "n/a | n/a")
              + f" | {P} | " + (f"{M['P1_path']:,.0f}" if "P1_path" in M else "n/a"))
print()
print("CPU  name | scipy f64 ms | scipy f32 ms | serial C f64 / f32 ms | level numpy f64 / f32 ms | machine")
for n in NAMES:
    c = load(g.prefix(n) + "_cpu.json")
    if not c:
        continue
    print(f"CPU  {n} | {c['scipy_f64_ms']:.2f} | {c['scipy_f32_ms']:.2f} ({c['scipy_f32_result_dtype']}) | "
          f"{c.get('c_f64_ms', float('nan')):.2f} / {c.get('c_f32_ms', float('nan')):.2f} | "
          f"{c['level_f64_ms']:.2f} / {c['level_f32_ms']:.2f} | {c.get('cpu', c['machine'])}")
