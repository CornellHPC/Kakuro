#!/usr/bin/env bash
# run_sdkdiff.sh <work dir> <tag> : build the SpMV kernel (repo HEAD cerebras/) for a 2x2 tight-box simulator
# with $CSLC, run it with $CS_PYTHON (inst_trace on), keep logs. Needs CSLC, CS_PYTHON, $WORK/tree.tar.
# RCB=0 (default): the element-index tables of the README; RCB=1: the byte-offset form.
set -u -o pipefail
WORK=$1; TAG=$2
mkdir -p "$WORK/$TAG"; cd "$WORK/$TAG"
rm -rf tree; mkdir tree
tar xf "$WORK/tree.tar" -C tree
echo "src: git archive of the checkout (tree.tar)" > src.txt
cp "$WORK/mat_16x512.npz" tree/testing/
cd tree/testing
[[ -n "${USE_TREE_WRAPPERS:-}" ]] && export CSLC=$(realpath ../trsv/sdk_tools/cslc) CS_PYTHON=$(realpath ../trsv/sdk_tools/cs_python) CS_MOUNT=$(realpath ..)
echo "== compile $(date -u +%FT%TZ) CSLC=$CSLC" | tee ../../compile.log
"${PY:-python3}" compile.py --local --W 2 --H 2 --file mat_16x512.npz --rcb "${RCB:-0}" 2>&1 | tee -a ../../compile.log
echo "== run $(date -u +%FT%TZ) CS_PYTHON=$CS_PYTHON" | tee ../../run.log
SIMFABRIC_DEBUG=inst_trace APPTAINERENV_SIMFABRIC_DEBUG=inst_trace "$CS_PYTHON" run_test.py --name out --file mat_16x512.npz --barrier 2>&1 | tee -a ../../run.log
ls -la
