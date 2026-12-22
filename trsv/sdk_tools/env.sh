# source trsv/sdk_tools/env.sh   — local SDK 1.4.0 container flow on Perlmutter (podman-hpc, no appliance jobs).
# Every result except the spmv-hypersparse comparison is SDK 2.10; this env exists for that comparison: ALLOW_SDK14=1.
if [ "${ALLOW_SDK14:-0}" != "1" ]; then
  echo "sdk_tools/env.sh: SDK 1.4.0 is only for the spmv-hypersparse comparison; every other build is SDK 2.10" \
       "(point CSLC / CS_PYTHON at the 2.10 container's wrappers). ALLOW_SDK14=1 to use 1.4.0." >&2
  return 1 2>/dev/null || exit 1
fi
if [ -z "${CS_IMAGE_TAR:-}" ]; then
  echo "sdk_tools/env.sh: set CS_IMAGE_TAR to the SDK 1.4.0 image tarball (cbcore-9382352f0d)" >&2
  return 1 2>/dev/null || exit 1
fi
#   1. once per terminal: podman-hpc load -i $CS_IMAGE_TAR
#   2. cd trsv && ./run_trsv.sh 8 --preset tiny --local
#   3. cd hopbench && ./run_hop.sh --local --W 32 --nmax 256 -- --ns 1 --reps 1
export CS_IMAGE_TAR
export CS_IMAGE=${CS_IMAGE:-sha256:7e2e262d51698bd0601bf23943e58a3352dbc38165bb3d5c24b57ccf930c75ea}
_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# repo root this env.sh belongs to: what the cs_python / cslc wrappers mount into the container
export CS_MOUNT=${CS_MOUNT:-$(cd "$_here/../.." && pwd)}
export PATH="$_here:$PATH"
export CS_PYTHON="$_here/cs_python"
export CSLC="$_here/cslc"
# Cerebras spmv-hypersparse for experiments/spmv_compare: the SDK 1.4.0 version of the
# kernel (same params/symbols, 1.x `comptime_struct` syntax); fetch with
#   experiments/spmv_compare/fetch_sdk_examples.sh   (reads HS_REF)
export HS_REF=${HS_REF:-v1.4.0}
# host python with numpy + scipy for the planner (compile side runs on the host)
command -v module >/dev/null 2>&1 && module load python 2>/dev/null
podman-hpc images 2>/dev/null | grep -q "${CS_IMAGE#sha256:}" || \
  echo "NOTE: image not loaded in this terminal: podman-hpc load -i $CS_IMAGE_TAR"
echo "sdk_tools env: cslc=$CSLC cs_python=$CS_PYTHON mount=$CS_MOUNT HS_REF=$HS_REF"
