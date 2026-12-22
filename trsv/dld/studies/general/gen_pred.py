#!/usr/bin/env python3
"""gen_pred.py <gen work dir> <out.txt>: the sealed lines of the nine general-factor wafer cases (REPRODUCE.md §7).

One line per case from the host study's json files (gate.py: plan sizes; lane_pred.py: lane model with the sdk210bo
set, bound P at cs3:a=15:p=6 where it was computed). The lane set is fitted on binary kernels; these factors are
valued (VALUED = 1): the prediction is an extrapolation and is scored as one (the r2 kernel's valued solves ran
0.2-1.7 % above its binary ones on the CS-3). Committed before any of these builds is launched.
The lane total is the one for the builds' start: the wafer cases are built with --go-start / --align (an aligned start),
so the model runs with --stagger 0,0 (lane_pred.py --stagger 0,0 --tag _<sched>_al -> <matrix>_S755_<sched>_al_model.json),
as the sealed 1M and 1000 Genomes chains do. The first file (sealed_gen_eb31605.txt) took the host launch's stagger
(2.55, 2.15 cycles per PE), which these builds do not have; its lines stay in the record as lane_hostlaunch."""
import json
import os
import sys

CASES = [("gn_pf_tail", "parabolic_fem", "tail"), ("gn_pf_place", "parabolic_fem", "place"),
         ("gn_eco_mc", "ecology2+mc", "tail"), ("gn_apa_mc", "apache2+mc", "tail"), ("gn_thm_mc", "thermal2+mc", "tail"),
         ("gn_g3_mc", "G3_circuit+mc", "tail"), ("gn_thm_tail", "thermal2", "tail"), ("gn_apa_place", "apache2", "place"),
         ("gn_lap300", "lap2d_300", "cyclic")]
W, out = sys.argv[1], sys.argv[2]
with open(out, "w") as f:
    for name, p, t in CASES:
        g = json.load(open(os.path.join(W, f"{p}_S755_{t}_gate.json")))
        m = json.load(open(os.path.join(W, f"{p}_S755_{t}_model.json")))
        ma = json.load(open(os.path.join(W, f"{p}_S755_{t}_al_model.json")))
        assert ma["stagger"] == [0.0, 0.0] and ma["chunk"] == g["sizes"]["CHUNK"] and ma["build"] == m["build"]
        st = json.load(open(os.path.join(W, f"{p}_stats.json")))
        z = g["sizes"]
        bd = m.get("bound")
        b = (bd.get("cs3:a=15:p=6") or {}) if isinstance(bd, dict) else {}      # deep factors: the bound was not run
        line = (f"PRED_GEN,{name},matrix={p},sched={t},rows={st.get('rows')},nnz={st.get('nnz_L')},"
                f"levels={st.get('levels')},rounds={z['NR']},chunk={z['CHUNK']},bytes_pe={z.get('bytes')},"
                f"lane={ma['lane_T']:.0f},start=aligned,lane_hostlaunch={m['lane_T']:.0f},lane_set={m['build']},P={b.get('P', 'not_run')},P1_path={m.get('P1_path')},"
                f"valued={int(bool(g.get('valued')))}")
        f.write(line + "\n")
        print(line)
