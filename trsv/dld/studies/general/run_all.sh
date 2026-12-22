#!/bin/bash
# run_all.sh [step ...] — the "beyond GRGs" host feasibility study, end to end (Mac, no SDK; every step is host only).
#   fetch   SuiteSparse matrices -> $GEN_SS (fetch_ss.sh; public collection, parsed under python3 -I)
#   prep    factors (IC(0) by pattern / lap2d SuperLU) -> level-ordered N, cutoffs, d, perm, stats   (prep.py)
#   small   small instances + the host emulator at S = 8 / 16                                        (emu.py)
#   gate    class map, rounds, plan sizes, limits at S = 755, cyclic and tail                        (gate.py)
#   model   lane model (sdk210bo) + latency bounds on the gate's schedules                           (lane_pred.py)
#   mc      EXTRA: IC(0) of the multicolor-reordered matrix (another preconditioner; levels = colors): prep, gate, model
#   place   the pipeline's placer (dld_place.py, unchanged) on the factors, then gate + model on its schedule
#   aligned (not in the default list) the nine wafer cases (REPRODUCE.md §7) for the builds' aligned start (--go-start /
#           --align: lane_pred.py --stagger 0,0 -> <matrix>_S755_<sched>_al_model.json), then gen_pred.py -> the
#           sealed lines ($GEN_WORK/sealed_gen_al.txt; committed as twin/pred/sealed_gen_eb31605_b.txt)
#   native  lap2d:300 through compile_dld's own --general path (factor order, no file)
#   po      the UNCHANGED compile_dld.py --params-only (its own checks and messages) where the plan fits this host
#   cpu     CPU baseline (scipy f64 / f32, serial C, level-scheduled numpy); run it on a quiet machine (cpu.py)
#   table   one line per matrix and class map from the json files                                    (table.py)
# Data and logs go to $GEN_WORK (default $WORK/gen), nothing into the repo.
set -u -o pipefail
HERE=$(cd "$(dirname "$0")" && pwd); cd "$HERE"
export GEN_WORK=${GEN_WORK:-${WORK:-$HOME/kakuro/work}/gen} GEN_SS=${GEN_SS:-${DATA:-$HOME/kakuro/data}/ss}
W=$GEN_WORK; mkdir -p "$W"
SSN="parabolic_fem apache2 ecology2 thermal2 G3_circuit"
ALL="$SSN lap2d:300 lap2d:1000 lap2d:1500"
MC="ecology2+mc apache2+mc thermal2+mc G3_circuit+mc"
STEPS=("$@"); [ ${#STEPS[@]} -gt 0 ] || STEPS=(fetch prep small gate model mc place native po cpu table)
chunk_of() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['sizes']['CHUNK'])" "$1"; }
gate_model() {   # name, gate tag, gate.py arguments ...: the gate, then the lane model + bounds on its schedule
  local n=$1 t=$2; shift 2
  python3 gate.py "$n" "$@" || return
  python3 lane_pred.py "$n" --sched "$(pfx "$n")_S755_${t}_sched.npz" --chunk "$(chunk_of "$(pfx "$n")_S755_${t}_gate.json")" \
    --check --bound --tag "_$t"
}
pfx() { echo "$W/${1//:/_}"; }
for step in "${STEPS[@]}"; do case $step in
fetch) bash fetch_ss.sh "$GEN_SS" $SSN 2>&1 | tee "$W/ss_fetch.log" ;;
prep)  for n in $ALL; do echo "== $n"; python3 prep.py "$n"; done 2>&1 | tee "$W/prep.log" ;;
small) { python3 prep.py lap2d:60; python3 prep.py lap2d:100
         for n in apache2 ecology2 thermal2 G3_circuit; do python3 prep.py $n --head 100000; done
         python3 prep.py parabolic_fem --head 300000
         python3 emu.py lap2d:60 --S 8 --classes tail; python3 emu.py lap2d:100 --S 16 --classes cyclic
         for n in parabolic_fem@300000 apache2@100000 ecology2@100000 thermal2@100000 G3_circuit@100000; do
           for c in cyclic tail; do echo "== $n $c"; python3 emu.py $n --S 16 --classes $c; done; done
       } 2>&1 | tee "$W/emu.log" ;;
gate)  for n in $ALL; do for c in cyclic tail; do echo "== $n $c"; python3 gate.py "$n" --classes $c; done; done 2>&1 | tee "$W/gate.log" ;;
model) for n in $ALL; do for c in cyclic tail; do
         G="$(pfx "$n")_S755_${c}_gate.json"; [ -f "$G" ] || continue
         CH=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['sizes']['CHUNK'])" "$G")
         echo "== $n $c chunk $CH"
         python3 lane_pred.py "$n" --sched "$(pfx "$n")_S755_${c}_sched.npz" --chunk "$CH" --check --bound --tag "_$c" --mem-gb 6
       done; done 2>&1 | tee "$W/model.log" ;;
mc)    for n in $MC; do echo "== $n"; python3 prep.py "$n" && gate_model "$n" tail --classes tail; done 2>&1 | tee "$W/mc.log" ;;
place) { for n in parabolic_fem apache2; do echo "== $n"; python3 place.py $n && gate_model $n place --schedule "$(pfx $n)_S755_place_sched.npz" --tag place; done
         # the placer's own memory model (no PT16) rejects every lambda at its default budget: raise it, the gate decides
         echo "== thermal2"; python3 place.py thermal2 --budget 70000 && gate_model thermal2 place --schedule "$(pfx thermal2)_S755_place_sched.npz" --tag place
         echo "== ecology2"; python3 place.py ecology2 --budget 100000 --lam 8.0 && gate_model ecology2 place --schedule "$(pfx ecology2)_S755_place_sched.npz" --tag place
         for n in G3_circuit lap2d:300; do echo "== $n (no placement fits)"; python3 place.py $n; done
       } 2>&1 | tee "$W/place.log" ;;
aligned) while IFS='|' read -r n t; do
         CH=$(chunk_of "$(pfx "$n")_S755_${t}_gate.json"); echo "== $n $t chunk $CH"
         python3 lane_pred.py "$n" --sched "$(pfx "$n")_S755_${t}_sched.npz" --chunk "$CH" --stagger 0,0 --tag "_${t}_al" --mem-gb 14
       done <<'CASES' 2>&1 | tee "$W/aligned.log"
parabolic_fem|tail
parabolic_fem|place
ecology2+mc|tail
apache2+mc|tail
thermal2+mc|tail
G3_circuit+mc|tail
thermal2|tail
apache2|place
lap2d:300|cyclic
CASES
       python3 gen_pred.py "$W" "$W/sealed_gen_al.txt" ;;
native) for c in cyclic tail; do python3 gate.py lap2d:300 --native --classes $c; done 2>&1 | tee "$W/native.log" ;;
po)    { for n in parabolic_fem $MC apache2 G3_circuit; do
           bash params_only.sh "${n}_tail" --file "$(pfx "$n")_A.npz" --cutoffs "$(pfx "$n")_cutoffs.npy" --classes tail; done
         bash params_only.sh lap300_tail --general lap2d:300 --classes tail
         bash params_only.sh pf_place --file "$(pfx parabolic_fem)_A.npz" --cutoffs "$(pfx parabolic_fem)_cutoffs.npy" \
           --schedule "$(pfx parabolic_fem)_S755_place_sched.npz" --chunk 1024
       } 2>&1 | tee "$W/po.log" ;;
cpu)   for n in $ALL $MC; do python3 cpu.py "$n" --mem-gb 8; done 2>&1 | tee "$W/cpu.log" ;;
table) python3 table.py ;;
*) echo "unknown step $step"; exit 1 ;;
esac; done
