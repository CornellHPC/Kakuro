#!/usr/bin/env bash
# run_ours.sh — our SpMV kernel (cerebras/) on a given CSR .npz, same grid.
# Usage: ./run_ours.sh W H matrix.npz [--sim|--local] [--channels N]   (REPS: launch.py --reps)
set -e
W=$1; H=$2; M=$(realpath "$3"); shift 3
cd "$(dirname "$0")/../../testing"
python3 compile.py --W "$W" --H "$H" --file "$M" "$@"
python3 launch.py --file "$M" --reps "${REPS:-0}"
