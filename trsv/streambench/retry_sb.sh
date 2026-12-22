#!/usr/bin/env bash
# retry_sb.sh — rerun run_sb.sh while the cluster refuses jobs at init (the rel-3.3 upgrade left the
# cluster with no cbcore image, "SDK compile init failed: Cbcore image is not set"). Any other outcome ends the loop.
# Env: SB_TRIES (24), SB_WAIT (1800 s).
set -u -o pipefail
SD=$(cd "$(dirname "$0")" && pwd)
for i in $(seq 1 "${SB_TRIES:-24}"); do
  echo "=== try $i $(date -u +%FT%TZ)"
  out=$(bash "$SD/run_sb.sh" 2>&1); echo "$out"
  log=$(ls -t "${LOGS:-$HOME/kakuro/logs}"/streambench_*.log | head -1)
  if grep -q -E "Cbcore image is not set|Could not find coordinator" "$log"; then
    echo "cluster not ready (see $log); waiting ${SB_WAIT:-1800} s"; sleep "${SB_WAIT:-1800}"; continue
  fi
  break
done
echo "=== retry loop done $(date -u +%FT%TZ)"
