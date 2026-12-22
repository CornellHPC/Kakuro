#!/bin/bash -l
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 04:00:00
#SBATCH -J place-time
#SBATCH -o place-time-%j.out
#
# time_place.sh <name> <input prefix>
# Wall time of the host preprocessing a new GRG needs before its first build, from the level-ordered adjacency
# (grg_to_adj.py output: <prefix>_A.npz, _meta.npz; _rhs.npz optional) to the schedule the tool picks:
#   1. grg_reduce.py --fill 8,16,32,64,128   (exact reduction ladder: fewer rows and levels)
#   2. dld_autofill.py, default command      (placer on every rung, lane model picks the window and the rung,
#                                             dld_collapse.py top-level collapse tried on the tied rungs)
# Exclusive Perlmutter CPU node; tool code = git archive of the commit in $R/COMMIT, unchanged; step 2 runs through
# timed_autofill.py (times every child step, no change to the tool).
set -e -o pipefail
name=$1; prefix=$2
R=${PT_ROOT:?set PT_ROOT: the work dir with tree/, in/ (and venv_grg/ for time_convert.sh)}
T=$R/tree/trsv
W=$R/runs/${name}_${SLURM_JOB_ID}
mkdir -p "$W"
module load python
PY=$(command -v python)
{
  echo "name $name  prefix $prefix  job $SLURM_JOB_ID  node $(hostname)  start $(date -u +%FT%TZ)"
  echo "commit $(cat $R/COMMIT)"
  echo "python $PY $($PY -c 'import sys,numpy,scipy;print(sys.version.split()[0],"numpy",numpy.__version__,"scipy",scipy.__version__)')"
  echo "nproc $(nproc)  OMP_NUM_THREADS=${OMP_NUM_THREADS:-unset}"
  lscpu | grep -E "^Model name|^Socket|^Core|^Thread"
  free -g | head -2
  ls -la "${prefix}"_*
} | tee "$W/env.txt"
( while true; do echo "$(date -u +%T) $(cut -d' ' -f1-3 /proc/loadavg) used_GB $(free -g | awk '/Mem:/{print $3}')"; sleep 30; done ) > "$W/load.txt" &
MON=$!
trap 'kill $MON 2>/dev/null' EXIT

stage() {  # stage <tag> <cmd...>: wall seconds + peak RSS of the whole stage
  local tag=$1; shift
  local t0=$(date +%s.%N)
  if [ -x /usr/bin/time ]; then
    /usr/bin/time -v -o "$W/$tag.time" "$@" > "$W/$tag.log" 2>&1
  else
    "$@" > "$W/$tag.log" 2>&1
  fi
  local t1=$(date +%s.%N)
  local rss=$(grep -E "Maximum resident" "$W/$tag.time" 2>/dev/null | awk '{printf "%.1f", $NF/1e6}')
  echo "STAGE $tag $(awk "BEGIN{printf \"%.1f\", $t1 - $t0}") s  peak_rss_GB ${rss:-na}" | tee -a "$W/stages.txt"
}

stage reduce $PY -u $T/grg_reduce.py --prefix "$prefix" --fill 8,16,32,64,128 --out "$W/${name}_red"
cd $T/dld
stage autofill $PY -u $T/dld/studies/place_timing/timed_autofill.py --base "$W/${name}_red" --out "$W/${name}_auto.npz"
grep -E "^STEP|^fill|^CHOICE|^collapse|^rungs|choosing" "$W/autofill.log" > "$W/steps.txt" || true
echo "end $(date -u +%FT%TZ)" | tee -a "$W/env.txt"
cat "$W/stages.txt"
