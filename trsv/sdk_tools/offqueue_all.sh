#!/usr/bin/env bash
# offqueue_all.sh — off-queue hardware builds, one work dir each under $OQ.
# Run on a compute node from the repo root:
#   sbatch -c 32 --mem=200G -t 06:00:00 trsv/sdk_tools/sim_batch.sh . trsv/sdk_tools/offqueue_all.sh
# Then copy $OQ to the machine that launches (rebase_paths.py) and run launch_*.py in each dir.
# Synthetic matrices are generated once as files (seed 0) and compiled with --file, so the
# Neocortex worker loads the identical matrix instead of regenerating it with its own numpy.
set -u -o pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
OQ=${OQ:-$REPO/trsv/offq}
B=$REPO/trsv/sdk_tools/build_offqueue.sh
MAT=$OQ/matrices
CHR1=${CHR1:-$REPO/chr1.merged.igd.final}
mkdir -p "$MAT"
echo "offqueue_all: OQ=$OQ  $(date -u +%FT%TZ)  node $(hostname)"

run() {   # run <work_dir> <kernel> [compile args]; skips dirs that already hold a packaged build
  if ls "$1"/cs_*.tar.gz > /dev/null 2>&1 && grep -q '"offqueue": true' "$1/artifact_path.json" 2>/dev/null; then
    echo "SKIP $(basename "$1") (already built)"; return
  fi
  if "$B" "$@" > "$1.log" 2>&1; then echo "OK   $(basename "$1")  $(grep -o '[0-9]*s:' "$1.log" | tail -1)"
  else echo "FAIL $(basename "$1") (see $1.log)"; fi
}

# 1. iobench config already measured with an SDK 2.10 cluster build (compiler-version cross-check)
run "$OQ/io_755x755_ch1" iobench --W 755 --H 755 --N 2048 --channels 1

# 2. synthetic matrices as files
for p in small medium chr21; do
  [[ -f $MAT/${p}_A.npz ]] || (cd "$REPO/trsv" && python3 trsv_gen.py --preset "$p" --seed 0 --save "$MAT/$p" > "$MAT/$p.log" 2>&1) \
    || echo "FAIL generating $p"
done

# 3. the solve: the plan's size series
run "$OQ/trsv_S32_small"   trsv --S 32  --file "$MAT/small_A.npz"  --cutoffs "$MAT/small_cutoffs.npy"
run "$OQ/trsv_S128_medium" trsv --S 128 --file "$MAT/medium_A.npz" --cutoffs "$MAT/medium_cutoffs.npy"
run "$OQ/trsv_S320_chr21"  trsv --S 320 --chunk 2048 --file "$MAT/chr21_A.npz" --cutoffs "$MAT/chr21_cutoffs.npy"
run "$OQ/trsv_S755_chr21"  trsv --S 755 --chunk 1024 --file "$MAT/chr21_A.npz" --cutoffs "$MAT/chr21_cutoffs.npy"
run "$OQ/trsv_S755_chr1"   trsv --S 755 --chunk 2048 --file "${CHR1}_A.npz" --cutoffs "${CHR1}_cutoffs.npy"

# 4. abbench at the solve's real size (real chr1)
for ch in 8 16; do
  run "$OQ/ab_S755_chr1_ch$ch" abbench --S 755 --channels "$ch" --chunk 2048 \
      --file "${CHR1}_A.npz" --cutoffs "${CHR1}_cutoffs.npy"
done

# 5. the rest of the iobench sweep
for cfg in "755 1170 16" "755 755 16" "755 1170 1" "755 1170 8" "755 755 8" "755 1170 4" "755 755 4" \
           "512 512 16" "320 320 16" "128 128 16" "512 512 1" "320 320 1" "128 128 1"; do
  read -r W H C <<< "$cfg"
  run "$OQ/io_${W}x${H}_ch$C" iobench --W "$W" --H "$H" --N 2048 --channels "$C"
done
echo "offqueue_all done $(date -u +%FT%TZ)"
ls -la "$OQ"/*/cs_*.tar.gz 2>/dev/null | awk '{print $5, $NF}'
