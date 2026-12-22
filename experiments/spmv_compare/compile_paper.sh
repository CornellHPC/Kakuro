#!/usr/bin/env bash
# compile_paper.sh — Perlmutter (compute node, SDK image loaded, trsv/sdk_tools/env.sh sourced):
# compile and package every params-only build dir written by paper_prep.sh on the usernode and
# copied here (default $REPO/trsv/offq/paper/{spmv,hs}_*). Skips dirs that already hold a package.
# Then copy the dirs back to the usernode and launch with trsv/launch_offqueue.sh.
set -u -o pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
OUT=${OUT:-$REPO/trsv/offq/paper}
CJ=$REPO/trsv/sdk_tools/compile_from_json.py
echo "compile_paper: $OUT  $(date -u +%FT%TZ)  $(hostname)"
for d in "$OUT"/spmv_* "$OUT"/hs_*; do
  [[ -d $d && -f $d/artifact_path.json ]] || continue
  tag=$(basename "$d")
  if ls "$d"/cs_*.tar.gz > /dev/null 2>&1; then echo "SKIP $tag (packaged)"; continue; fi
  case $tag in
    spmv_*) src=$REPO/cerebras ;;
    hs_*)   src=$HERE/hypersparse_wse3/src ;;
  esac
  t=$(date +%s)
  if python3 "$CJ" --work "$d" --src "$src" > "$d.compile.log" 2>&1 < /dev/null; then
    rm -rf "$d"/out "$d"/out_hs
    echo "OK   $tag  $(( $(date +%s) - t ))s  $(ls "$d"/cs_*.tar.gz | xargs -n1 basename | cut -c1-20)"
  else
    echo "FAIL $tag (see $d.compile.log)"; grep -m3 -E "error|ran out" "$d.compile.log" | sed 's/^/     /'
  fi
done
echo "compile_paper done $(date -u +%FT%TZ)"
