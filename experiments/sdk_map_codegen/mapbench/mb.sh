#!/usr/bin/env bash
# mb.sh [run_mb.py args...]: build mapbench with the SDK 2.10.1 container cslc (CSLC) and run it on the simulator
# (CS_PYTHON). Prints the RESULT_MB lines. Run from this directory.
set -eu -o pipefail
: "${CSLC:?set CSLC}" "${CS_PYTHON:?set CS_PYTHON}"
rm -rf out
"$CSLC" layout.csl --arch=wse3 --fabric-dims=8,3 --fabric-offsets=4,1 --params=N:512,NA:1024,NB:1024 \
  --memcpy --channels 1 -o out > compile.log 2>&1 || { tail -30 compile.log; exit 1; }
"$CS_PYTHON" run_mb.py --name out "$@" 2>&1 | tee run.log | grep -E "RESULT_MB|diffs|Error|rror:"
