#!/bin/bash -l
#SBATCH -C cpu
#SBATCH -q shared
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH -J cs-sim
#SBATCH -o cs-sim-%j.out
#
# sim_batch.sh — run a simulator job (local cslc + cs_python) on a Perlmutter compute node.
# The simfabric is single-threaded and slow for S >= 32 grids, which is too heavy for a login node.
# Submit from the repo root; the first argument is the directory to run in, the rest is the command:
#
#   sbatch trsv/sdk_tools/sim_batch.sh trsv ./run_trsv.sh 32 --preset small --local
#   sbatch -t 01:00:00 trsv/sdk_tools/sim_batch.sh trsv/hopbench ./run_hop.sh --local --W 32 --nmax 256
#
# Loads the SDK image on the node (podman-hpc images are per node/session), sources env.sh,
# then runs the command; its own logs go to $LOGS as usual.
set -e -o pipefail
cd "$SLURM_SUBMIT_DIR"
source trsv/sdk_tools/env.sh
echo "node $(hostname)  job $SLURM_JOB_ID  start $(date -u +%FT%TZ)"
podman-hpc images | grep -q "${CS_IMAGE#sha256:}" || podman-hpc load -i "$CS_IMAGE_TAR" > /dev/null
cd "$1"; shift
echo "cwd $(pwd)  command: $*"
"$@"
echo "end $(date -u +%FT%TZ)"
