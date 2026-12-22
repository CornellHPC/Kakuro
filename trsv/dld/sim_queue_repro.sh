#!/bin/bash
# With the smaller kernel (noinline cold paths) the sim_io.sh cases sq_valp and sq_iter stop this
#   simulator the same way, intermittently (with noinline: sq_valp 3 of 4 runs, sq_iter 3 of 4); without noinline both pass. The same
#   builds pass on the CS-3 (PT16 0 and 1: 32 and 80 solves each). Do not bisect them again.
# sim_queue_repro.sh — the one small case where back-to-back solves end in a simulator failure (SDK
# 2.10.1 container on the usernode; cause NOT found). S = 12, preset tiny, --chunk 64 --packnz 1 --classes tail, both
# home tables balanced, b on all rows (85 words per PE in and out).
#   nb:1 x12, block x12 (12 and 4 channels): always PASS.
#   nb:2 x6, nb:3 x4, pl:2, pl:3 (also with one solve on the wafer at a time, DLD_PL_SERIAL=1): about half of the
#   runs end with sim.log "Stopping due to fatal error" or "Caught signal 11" (no message) and the host's
#   "received length (0 bytes) is not expected ..., could be a kernel stall". Independent runs fail at the same
#   simulated cycle (4 channels, nb:2: 621,246 / 621,394 and 878,152 / 878,218): an event in the simulated
#   fabric, not host load. With --b-sources (few PEs take an H2D) this case did not fail in 6 runs, but one S = 8
#   run with --b-sources did (--io16 y --y-tail, second repetition of a mixed sequence set, in nbr:2;
#   the same signal 11 at cycle 2,033,076; nbr:2 x8 and nb:2 x8 of that build then passed): b on all rows is not
#   needed. A run with the simulator's trace wrote 6 GB before its first solve and was stopped.
#   streambench with the same queued sizes and its do-nothing kernel: about 360 queued transfers PASS.
#   On the CS-3: about 1,800 queued solves (nb:4, nb:8, pl:4) on chr21 and chr1 builds, all correct.
# SIMQ_CASE=s8: a second case, and this one fails in EVERY run (12 of 12), at simulated cycle
#   2,032,957-2,033,076: S = 8, --b-sources --x-cols 2 --balance-io --io16 y --y-tail, 70 % of the rows are outputs
#   (y: 66 words from every PE + 1 word from PE columns 4-7), sequences nb:1,nb:1,nb:1,nb:2,nb:2,nb:2,nb:1, twice:
#   the third two-solve sequence of the second repetition ends the simulator (after 17 solves). The same with
#   numpy instead of io_native.so (DLD_NO_NATIVE=1), without thread switches, COL_MAJOR only, nb only. It needs
#   two solves queued and a long enough run: nb:2 x 14 fails at cycle 2,291,057, nb:1 x 24 runs to 2,610,985 and
#   passes (two-solve runs of 16-18 solves end before the failing cycles: they say nothing). Runs past cycle
#   2.033 M and PASS: one y region (f16 or f32), a two-region read of f32 outputs, --x-cols 8. streambench `tailq`
#   (the same transfers, sizes and sequence counts without the solver) passes. The first case (S = 12) passed 6 of
#   6 in one session. On the CS-3 the same combination (chr1, --io16 y --y-tail, nb:4 / pl:4) ran 96 queued solves, all
#   correct ("(I/O, 6)"). TRIGGER FOUND: the exported yh_tail pointer into the last word of y_half. Since commit
#   b6d810f the kernel copies that word into its own array (yh_last) and this case PASSES (20 solves; nb:2 x 14:
#   28 solves). To see the fault again: git checkout 6e17769 -- trsv/dld/pe_program.csl.
# BOTH CASES ARE FAULTS OF THE SDK 2.10.1 SIMULATOR: on the SDK 1.4.0 simulator (Perlmutter) the
#   kernel of 6e17769 passes the s8 case 6 of 6, and the S = 12 case passes 24 of 24, where 2.10.1 on the usernode
#   failed it 7 times in 27 (also with one simulator thread). The wafer was correct throughout.
# usage: CSLC=... CS_PYTHON=... bash sim_queue_repro.sh [modes] [reps] [extra compile flags...]
#        SIMQ_CASE=s8 CSLC=... CS_PYTHON=... bash sim_queue_repro.sh
#   DLD_STALL_DUMP=45 prints the kernel's counters of unfinished PEs if a transfer does not finish (run_dld_test.py)
set -u
SD=$(cd "$(dirname "$0")" && pwd)
W=${SIMQ_WORK:-${WORK:-$HOME/kakuro/work}/sim/queue_repro}; rm -rf "$W"; mkdir -p "$W"
if [ "${SIMQ_CASE:-s12}" = "s8" ]; then
  MODES=${1:-nb:1,nb:1,nb:1,nb:2,nb:2,nb:2,nb:1}; REPS=${2:-2}
  python3 "$SD/sim_io_outputs.py" "$W/outputs.npy" tiny 0.7 4 > /dev/null
  DLD_WORK=$W DLD_TAG=repro8 DLD_SOLVES=$REPS DLD_EMULATE=1 DLD_MODES=$MODES PYTHONUNBUFFERED=1 \
    bash "$SD/run_dld.sh" 8 --preset tiny --chunk 64 --b-sources --outputs "$W/outputs.npy" --classes tail \
    --x-homes balanced --y-homes balanced --x-cols 2 --balance-io --io16 y --y-tail --local > "$W/run.log" 2>&1
  echo "exit=$? modes=$MODES x$REPS solves done: $(grep -c ' solve [0-9]*\.[0-9]*: ' "$W/run.log") sim: $(grep -h 'fatal\|signal' "$W/sim.log" | tr '\n' ' ' | cut -c1-80)"
  exit 0
fi
MODES=${1:-nb:2}; REPS=${2:-6}; shift 2 2>/dev/null || true
DLD_WORK=$W DLD_TAG=repro DLD_SOLVES=$REPS DLD_EMULATE=1 DLD_MODES=$MODES PYTHONUNBUFFERED=1 \
  bash "$SD/run_dld.sh" 12 --preset tiny --chunk 64 --combine 1 --autozero 1 --colbuf 2 --packnz 1 --classes tail \
  --x-homes balanced --y-homes balanced --rp16 0 "$@" --local > "$W/run.log" 2>&1
echo "exit=$? modes=$MODES x$REPS $(grep -h 'RESULT_SOLVE' "$W/run.log" | sed -E 's/.*seq=([a-z0-9]+),.*checked=([A-Z]+).*/\1:\2/' | tr '\n' ' ') sim: $(tail -1 "$W/sim.log" | cut -c1-70)"
