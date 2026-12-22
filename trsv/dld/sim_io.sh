#!/usr/bin/env bash
# sim_io.sh [filter] — simulator checks of the per-solve I/O paths, local SDK container:
#   export CSLC=<cslc wrapper> CS_PYTHON=<python wrapper>      (SDK 2.10 container on the usernode, or Perlmutter 1.4.0)
#   bash sim_io.sh            # all cases        bash sim_io.sh 'sq_|aux'   # the cases whose tag matches
# Every case runs the first solve against the host emulator bit for bit (DLD_EMULATE), then the per-solve sequences
# of its second column (run_dld_test.py --modes; interleaved) with scaled right-hand sides (x1, x2, x0, x0.5, x4):
# each result must equal the first one times the factor, bit for bit (half-precision outputs: its float16 rounding);
# the zero vector shows anything a solve leaves behind.
# sq_valp / sq_iter may stop the SDK 2.10.1 simulator (the queued-solve stop of sim_queue_repro.sh); they
# pass on the CS-3. SIM_CARGS: extra compile_dld.py flags for every case (e.g. "--pt16 1"). SIM_JOBS cases run at a time (default 4). One line per case in $OUT/summary.txt: tag, exit code, RESULT status,
# the RESULT_SOLVE checks, emulator differences.
set -u -o pipefail
SD=$(cd "$(dirname "$0")" && pwd)
OUT=${SIM_OUT:-${WORK:-$HOME/kakuro/work}/sim/io}; mkdir -p "$OUT"
FILTER=${1:-.}
JOBS=${SIM_JOBS:-4}
: > "$OUT/summary.txt"
run() {   # tag S modes flags...
  local tag=$1 S=$2 modes=$3; shift 3
  [[ $tag =~ $FILTER ]] || return 0
  while (( $(jobs -rp | wc -l) >= JOBS )); do sleep 2; done
  (
    W=$OUT/$tag; rm -rf "$W"; mkdir -p "$W"
    DLD_WORK=$W DLD_TAG=io_$tag DLD_SOLVES=${SIM_SOLVES:-2} DLD_EMULATE=1 DLD_MODES=$modes \
      bash "$SD/run_dld.sh" "$S" "$@" ${SIM_CARGS:-} --local > "$W/run.log" 2>&1
    rc=$?
    st=$(grep -h "^RESULT,solver" "$W/run.log" | sed -E 's/.*status=([A-Z]+).*/\1/' | tail -1)
    ck=$(grep -h "^RESULT_SOLVE," "$W/run.log" | sed -E 's/.*seq=([a-z0-9]+),.*checked=([A-Z]+).*/\1:\2/' | tr '\n' ' ')
    em=$(grep -h "device vs host emulator" "$W/run.log" | sed -E 's/.*emulator: ([0-9]+) of.*/\1/' | tail -1)
    echo "$tag exit=$rc status=${st:-none} solves=[${ck:-none}] emulator_diff=${em:-none}" >> "$OUT/summary.txt"
  ) &
}
# a 40 % output list for the tiny preset (the GRG runs read only the mutation rows back)
python3 "$SD/sim_io_outputs.py" "$OUT/tiny_outputs.npy"
O="--outputs $OUT/tiny_outputs.npy"
B="--b-sources --x-homes balanced --y-homes balanced"
BD="--x-homes balanced --y-homes balanced"
K="--combine 1 --autozero 1 --colbuf 2"
ALLM="nb:1,nb:3,block,bar,legacy"
run sq_legacy   8  legacy,nb:2     --preset tiny $K --b-sources --x-homes legacy --y-homes legacy   # (balanced = the default)
run sq_all      8  $ALLM           --preset tiny $K $B
run sq_xc2      8  nb:3,bar        --preset tiny $K $B --x-cols 2
run sq_out      8  nb:3,legacy     --preset tiny $K $B $O
run sq_bio      8  nb:3,bar        --preset tiny $K $B $O --x-cols 2 --balance-io
run sq_trim     8  nb:3,bar        --preset tiny $K $B --x-cols 2 --trim 1 --align 2.5,2.1
run sq_val      12 nb:3,block      --preset tiny $K $B --val-seed 1
run sq_down     8  nb:3,block      --preset tiny $K $BD $O --x-cols 2 --down
run sq_downbio  8  nb:3            --preset tiny $K $BD $O --x-cols 2 --down --balance-io
run sq_pack     8  nb:3            --preset tiny $K $B --packnz 1
run sq_y16      8  nb:3,block,legacy --preset tiny $K $B $O --io16 y
run sq_xy16     8  nb:3,bar        --preset tiny $K $B $O --x-cols 2 --io16 xy --balance-io
run sq_val16    12 nb:3            --preset tiny $K $B --val-seed 1 --io16 y
run sq_dn16     8  nb:3            --preset tiny $K $BD $O --x-cols 2 --down --io16 xy
# fused UP -> scale -> DOWN: one system of 2K rows (b on UP's samples, outputs on DOWN's samples), D = 1 and random D
run sq_fused    16 nb:1,nb:2,pl:2  --preset tiny $K $BD $O --x-cols 2 --fused --classes tail --chunk 64
run sq_fusedD   16 nb:1,nb:2       --preset tiny $K $BD $O --x-cols 2 --fused --fused-scale 3 --classes tail --chunk 64
run sq_fusedbio 16 nb:2,block      --preset tiny $K $BD $O --x-cols 2 --fused --classes tail --chunk 64 --balance-io --io16 y
# batched launch (--batch NB, kernel dld_batch): NB right-hand sides per H2D / launch / D2H; single solves still work
run sq_batch    8  nb:1,bt:1,btr:2,nb:2 --preset tiny $K $B $O --x-cols 2 --batch 3
run sq_batchv   12 bt:2,nbr:1          --preset tiny $K $B --val-seed 1 --batch 2
run sq_fusedb   16 nbr:1,btr:1,btr:2   --K 3000 --leaves 150 --levels 10 $K $BD --x-cols 2 --fused --classes tail --chunk 64 --y-range --batch 4
# values only on the non-unit nonzeros (--valp 1, kernel VALUED = 2): the fused operator with weights that are
# mostly 1 (--fused-scale counts:3), and a system where no value is 1
run sq_fusedw   16 nbr:1,btr:2,nb:2  --K 3000 --leaves 150 --levels 10 $K $BD --x-cols 2 --fused --fused-scale counts:3 --classes tail --chunk 64 --y-range --batch 2 --valp 1 --packnz 1
run sq_valp     12 nb:3,block        --preset tiny $K $B --val-seed 1 --valp 1 --packnz 1
# ... with few outputs (150 on 256 PEs): the y read covers only the PE columns of a class range (--y-range)
run sq_fusedr   16 nb:1,nb:2,pl:2  --K 3000 --leaves 150 --levels 10 $K $BD --x-cols 2 --fused --classes tail --chunk 64 --y-range
# a sample's input and output on one PE (--same-homes): the schedule comes from fused_gate.py --same-homes; the
# caller's sequence opr (the y array is the next x array), singles, and the rounds UP then DOWN the gate writes
if [[ sq_same =~ $FILTER || sq_seq =~ $FILTER || sq_iter =~ $FILTER || sq_same2 =~ $FILTER || sq_iter2 =~ $FILTER || sq_same2p =~ $FILTER || sq_iterp =~ $FILTER ]]; then
  SW=$OUT/sq_same_sched; rm -rf "$SW"; mkdir -p "$SW/same" "$SW/seq" "$SW/same2"
  python3 "$SD/fused_gate.py" --K 3000 --leaves 150 --levels 10 --S 16 --classes tail $BD --same-homes \
    --same-lanes 8 --same-words 2 --chunks 64 --fused-chunks 64 --work "$SW/same2" > "$SW/same2/gate.log" 2>&1
  python3 "$SD/fused_gate.py" --K 3000 --leaves 150 --levels 10 --S 16 --classes tail $BD --same-homes \
    --chunks 64 --fused-chunks 64 --work "$SW/same" > "$SW/same/gate.log" 2>&1
  python3 "$SD/fused_gate.py" --K 3000 --leaves 150 --levels 10 --S 16 --classes tail $BD \
    --chunks 64 --fused-chunks 64 --work "$SW/seq" > "$SW/seq/gate.log" 2>&1
fi
run sq_same     16 nbr:1,opr:1,nbr:2 --K 3000 --leaves 150 --levels 10 $K $BD --fused --fused-scale counts:3 --valp 1 --packnz 1 --schedule "$OUT/sq_same_sched/same/fused_schedule.npz" --same-homes --chunk 64
# m applications in one launch, each on the result of the one before (kernel dld_iter; same homes, --batch 4):
# the last result alone (it) and all of them (ita), each against the same applications one launch at a time
run sq_iter     16 nbr:1,itr:2,itar:3,itr:4 --K 3000 --leaves 150 --levels 10 $K $BD --fused --fused-scale counts:3 --valp 1 --packnz 1 --schedule "$OUT/sq_same_sched/same/fused_schedule.npz" --same-homes --batch 4 --chunk 64
# ... with the samples' inputs in 8 of the 16 lanes, 2 words per PE (--same-lanes 8 --same-words 2, kernel YDST):
# both regions cover half the PE rows
run sq_same2    16 nbr:1,opr:1,nbr:2 --K 3000 --leaves 150 --levels 10 $K $BD --fused --fused-scale counts:3 --valp 1 --packnz 1 --schedule "$OUT/sq_same_sched/same2/fused_schedule.npz" --same-homes --same-words 2 --chunk 64
# ... the same with the 16-bit index tables (--pt16 1: y_dst is a u16 table too), and dld_iter with them
run sq_same2p   16 nbr:1,opr:1,nbr:2 --K 3000 --leaves 150 --levels 10 $K $BD --fused --fused-scale counts:3 --valp 1 --packnz 1 --schedule "$OUT/sq_same_sched/same2/fused_schedule.npz" --same-homes --same-words 2 --chunk 64 --pt16 1
run sq_iterp    16 nbr:1,itr:2,itar:3   --K 3000 --leaves 150 --levels 10 $K $BD --fused --fused-scale counts:3 --valp 1 --packnz 1 --schedule "$OUT/sq_same_sched/same/fused_schedule.npz" --same-homes --batch 4 --chunk 64 --pt16 1
# sq_iter2 cannot finish on either simulator: 2-word builds stop both after ~10 launches (cause not located)
# and the sigma power iteration alone passes that; the CS-3 checks it (itr:8, itar:4: 10 of 10 bit for bit)
[[ ${SIM_HALFROW_ITER:-0} == 1 ]] && \
run sq_iter2    16 nbr:1,itr:2,itar:3,itr:4 --K 3000 --leaves 150 --levels 10 $K $BD --fused --fused-scale counts:3 --valp 1 --packnz 1 --schedule "$OUT/sq_same_sched/same2/fused_schedule.npz" --same-homes --same-words 2 --batch 4 --chunk 64
run sq_seq      16 nbr:1,opr:1,nbr:2 --K 3000 --leaves 150 --levels 10 $K $BD --x-cols 2 --fused --schedule "$OUT/sq_same_sched/seq/fused_schedule.npz" --y-range --y-slack 1 --y-order xhome --chunk 64
run sq_rp16     12 nb:3,block      --preset tiny $K $B --rp16 1 --x-homes legacy
run aux_nb3     16 nb:3,block      --preset tiny --aux 4 --colbuf 2 $B
run aux_xc      16 nb:3            --preset tiny --aux 4 --colbuf 2 $B --x-cols 3
run aux_16      16 nb:3            --preset tiny --aux 4 --colbuf 2 $B --io16 xy
run auxr_nb3    16 nb:3,block      --preset tiny --aux 4 --aux-rows 1 --colbuf 2 $B
run auxr_al     16 nb:3            --preset tiny --aux 4 --aux-rows 1 --colbuf 2 $B --align 2.5,2.1
run auxr_16     16 nb:3            --preset tiny --aux 4 --aux-rows 1 --colbuf 2 $B --io16 xy
wait
echo "---"; sort "$OUT/summary.txt"
