#!/bin/bash -l
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 02:00:00
#SBATCH -J pt-conv
#SBATCH -o place-time-%j.out
#
# time_convert.sh <name> <grg> <reference prefix> [<name> <grg> <reference prefix> ...]
# Wall time of the first stage for a new GRG: grg_to_adj.py (level-ordered adjacency: heights, order, CSR) and
# grg_rhs.py (pygrgl's own per-node answer for two right-hand sides: the verification reference; grg_reduce.py
# carries it along if present, the placement does not need it). pygrgl 2.12 (PyPI) in $R/venv_grg.
# cmp_conv.py then checks the output arrays equal the inputs time_place.sh used.
set -e -o pipefail
R=${PT_ROOT:?set PT_ROOT: the work dir with tree/, in/ (and venv_grg/ for time_convert.sh)}
T=$R/tree/trsv
module load python
PY=$R/venv_grg/bin/python
W0=$R/runs/conv_${SLURM_JOB_ID}
mkdir -p "$W0"
{
  echo "job $SLURM_JOB_ID  node $(hostname)  start $(date -u +%FT%TZ)  commit $(cat $R/COMMIT)"
  echo "python $PY $($PY -c 'import sys,numpy,scipy,pygrgl;print(sys.version.split()[0],"numpy",numpy.__version__,"scipy",scipy.__version__,"pygrgl",pygrgl.__file__)')"
  echo "nproc $(nproc)  OMP_NUM_THREADS=${OMP_NUM_THREADS:-unset}"
  lscpu | grep -E "^Model name|^Socket|^Core|^Thread"
  free -g | head -2
} | tee "$W0/env.txt"

stage() {  # stage <dir> <tag> <cmd...>: wall seconds + peak RSS
  local W=$1 tag=$2; shift 2
  local t0=$(date +%s.%N)
  /usr/bin/time -v -o "$W/$tag.time" "$@" > "$W/$tag.log" 2>&1
  local t1=$(date +%s.%N)
  local rss=$(grep -E "Maximum resident" "$W/$tag.time" 2>/dev/null | awk '{printf "%.1f", $NF/1e6}')
  echo "STAGE $(basename $W) $tag $(awk "BEGIN{printf \"%.1f\", $t1 - $t0}") s  peak_rss_GB ${rss:-na}" | tee -a "$W0/stages.txt"
}

while [ $# -ge 3 ]; do
  name=$1; grg=$2; ref=$3; shift 3
  W=$W0/$name
  mkdir -p "$W"
  ls -la "$grg" | tee -a "$W0/env.txt"
  stage "$W" to_adj $PY -u $T/grg_to_adj.py "$grg" --out "$W/$name"
  stage "$W" rhs $PY -u $T/grg_rhs.py "$grg" --prefix "$W/$name"
  $PY -u $T/dld/studies/place_timing/cmp_conv.py "$W/$name" "$ref" | tee "$W/cmp.txt"
done
echo "end $(date -u +%FT%TZ)" | tee -a "$W0/env.txt"
cat "$W0/stages.txt"
