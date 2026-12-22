#!/usr/bin/env bash
# offqueue_compare.sh — off-queue hardware builds of both SpMV kernels on the same matrices:
# ours (cerebras/, build kind "spmv") and Cerebras' spmv-hypersparse WSE-3 port (hypersparse_wse3/,
# kind "hypersparse"). One work dir per kernel and config under $OQ (default trsv/offq):
#   spmv_<W>x<H>_ch<C>/  hs_<W>x<H>_ch<C>/   each = cs_<sha>.tar.gz + artifact_path.json + matrix.npz
# Run on a Perlmutter compute node from anywhere (SDK image loaded, trsv/sdk_tools/env.sh sourced);
# then copy the dirs to the usernode and run trsv/launch_offqueue.sh on them (spmv_* / hs_* kinds).
#
# Configs "W H rows cols channels": weak scaling at the density the 8x8 simulator check passed with
# (block 375 rows x 3000 cols per PE, GRG-like, sparsity 0.9995, balanced), 1 and 16 channels
# (8 on the 8x8 grid). Override with CONFIGS="W H R C CH;...".
set -u -o pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
OQ=${OQ:-$REPO/trsv/offq}
B=$REPO/trsv/sdk_tools/build_offqueue.sh
MAT=$OQ/matrices
SPARSITY=${SPARSITY:-0.9995}
CONFIGS=${CONFIGS:-"8 8 3000 24000 1;8 8 3000 24000 8;16 16 6000 48000 1;16 16 6000 48000 16;\
32 32 12000 96000 1;32 32 12000 96000 16;64 64 24000 192000 1;64 64 24000 192000 16"}
mkdir -p "$MAT"
echo "offqueue_compare: OQ=$OQ  sparsity=$SPARSITY  $(date -u +%FT%TZ)  node $(hostname)"
echo "configs: $CONFIGS"

build() {   # build <work_dir> <kind> <matrix> [compile args]; skips dirs that already hold a packaged build
  local w=$1 k=$2 m=$3; shift 3
  if ls "$w"/cs_*.tar.gz > /dev/null 2>&1 && grep -q '"offqueue": true' "$w/artifact_path.json" 2>/dev/null; then
    echo "SKIP $(basename "$w") (already built)"; return
  fi
  if "$B" "$w" "$k" "$@" > "$w.log" 2>&1 < /dev/null && cp "$m" "$w/matrix.npz"; then
    echo "OK   $(basename "$w")  $(grep -o 'done [a-z]* in [0-9]*s' "$w.log" | tail -1)"
  else
    echo "FAIL $(basename "$w") (see $w.log)"; tail -5 "$w.log" | sed 's/^/     /'
  fi
}

# configs are read on fd 3: the SDK container (podman -i) would otherwise swallow stdin
while read -r W H R C CH <&3; do
  M=$MAT/mat_${R}x${C}_grg_${W}x${H}.npz
  if [[ ! -f $M ]]; then
    (cd "$HERE" && python3 gen_matrix.py --rows "$R" --cols "$C" --sparsity "$SPARSITY" --dist grg \
        --W "$W" --H "$H" --balance --out "$M") > "$M.log" 2>&1 < /dev/null || { echo "FAIL generating $M"; continue; }
    grep -E "nnz=|max nnz/PE|memory/PE" "$M.log" | sed 's/^/  /'
  fi
  tag=${W}x${H}_ch${CH}
  build "$OQ/spmv_$tag" spmv "$M" --W "$W" --H "$H" --file "$M" --channels "$CH"
  build "$OQ/hs_$tag" hypersparse "$M" --matrix "$M" --W "$W" --H "$H" --channels "$CH" --weight-one
done 3< <(tr ';' '\n' <<< "$CONFIGS" | sed '/^ *$/d')
echo "offqueue_compare done $(date -u +%FT%TZ)"
ls -la "$OQ"/{spmv,hs}_*/cs_*.tar.gz 2>/dev/null | awk '{print $5, $NF}'
