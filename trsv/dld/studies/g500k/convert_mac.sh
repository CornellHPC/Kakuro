#!/bin/bash
# convert_mac.sh <grg dir> <out dir> <chr...>: Mac (pygrgl) side of the 500k-GRG campaign.
# For each chromosome N: <grg dir>/chrN.merged.igd.final*.grg (first match; chr1's file is ..._500k.grg)
#   -> <out dir>/chrN_500k_{A.npz,cutoffs.npy,meta.npz} (grg_to_adj.py) and _rhs.npz (grg_rhs.py --check: our A's
#      float64 solve against pygrgl's own UP traversal at every node).
# Logs <out dir>/logs/chrN.log; a chromosome with a DONE marker is skipped. The marker needs both scripts to exit 0.
set -u -o pipefail
G=$1; O=$2; shift 2
T=$(cd "$(dirname "$0")/../../.." && pwd)        # trsv/
mkdir -p "$O/logs"
for c in "$@"; do
  p=$O/chr${c}_500k; L=$O/logs/chr${c}.log
  [[ -f $p.DONE ]] && { echo "chr$c: done already"; continue; }
  f=$(ls "$G"/chr${c}.merged.igd.final*.grg 2>/dev/null | head -1)
  [[ -n $f ]] || { echo "chr$c: no grg in $G"; continue; }
  t0=$(date +%s)
  { echo "chr$c $(date -u +%FT%TZ) $f"; ls -la "$f"
    /usr/bin/time -l python3 -u "$T/grg_to_adj.py" "$f" --out "$p" &&
    /usr/bin/time -l python3 -u "$T/grg_rhs.py" "$f" --prefix "$p" --check; } > "$L" 2>&1
  rc=$?
  [[ $rc == 0 ]] && touch "$p.DONE"
  echo "chr$c exit $rc in $(( $(date +%s) - t0 )) s"
done
