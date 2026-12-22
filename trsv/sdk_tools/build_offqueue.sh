#!/usr/bin/env bash
# build_offqueue.sh <work_dir> <kernel> [compile args...]
#   Off-queue hardware build: compile with the local SDK container cslc for the full wafer
#   (--local-hw) in <work_dir>, then package <work_dir>/cs_<sha>.tar.gz + artifact_path.json
#   (sim=false) for launching on Neocortex (copy both to a usernode dir, run launch_*.py there).
#   kernel: trsv | dld (trsv/dld, the DLD solver) | abbench | iobench | hopbench | opbench | spmv (ours, cerebras/) | spmv-stream (ours, spmv_stream/) |
#           hypersparse (Cerebras', WSE-3 port)
#   e.g. build_offqueue.sh $SCRATCH/offq/io_755x755_ch1 iobench --W 755 --H 755 --N 2048 --channels 1
# Needs `source trsv/sdk_tools/env.sh` and the SDK image loaded (sim_batch.sh does both).
set -e -o pipefail
WORK=$1; K=$2; shift 2
REPO=$(cd "$(dirname "$0")/../.." && pwd)
NR=""
case $K in
  trsv)     C=$REPO/trsv/compile_trsv.py;          SRC=$REPO/trsv; NR=--no-recurse ;;
  dld)      C=$REPO/trsv/dld/compile_dld.py;       SRC=$REPO/trsv/dld; NR=--no-recurse ;;
  abbench)  C=$REPO/trsv/abbench/compile_ab.py;    SRC=$REPO/trsv/abbench ;;
  iobench)  C=$REPO/trsv/iobench/compile_io.py;    SRC=$REPO/trsv/iobench ;;
  hopbench) C=$REPO/trsv/hopbench/compile_hop.py;  SRC=$REPO/trsv/hopbench ;;
  opbench)  C=$REPO/trsv/opbench/compile_op.py;    SRC=$REPO/trsv/opbench ;;
  spmv)     C=$REPO/testing/compile.py;            SRC=$REPO/cerebras ;;
  spmv-stream) C=$REPO/testing/compile.py;         SRC=$REPO/spmv_stream; set -- --stream "$@" ;;
  spmv-stream2) C=$REPO/testing/compile.py;        SRC=$REPO/spmv_stream2; set -- --packed "$@" ;;
  hypersparse) C=$REPO/experiments/spmv_compare/run_hypersparse.py; SRC=$REPO/experiments/spmv_compare/hypersparse_wse3/src ;;
  *) echo "unknown kernel $K" >&2; exit 2 ;;
esac
mkdir -p "$WORK" && cd "$WORK"
echo "== build_offqueue $K in $WORK: $*  ($(date -u +%FT%TZ))"
t=$(date +%s)
python3 "$C" --local-hw "$@"
python3 "$REPO/trsv/sdk_tools/package_artifact.py" --work . --src "$SRC" $NR
rm -rf out out_hs cs_*/     # the tarball holds the compiled output
echo "== done $K in $(( $(date +%s) - t ))s: $(ls cs_*.tar.gz)"
