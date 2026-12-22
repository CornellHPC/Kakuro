#!/bin/bash -l
#SBATCH --job-name=gh200
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --gpus=1
#SBATCH --mem=80G
#SBATCH --time=00:30:00
# Submit from the repository root. Slurm copies this script to a spool directory,
# so use SLURM_SUBMIT_DIR to find the Python files. See REPRODUCE.md section 10.
set -eo pipefail
umask 077
if (( $# < 3 )); then
    echo "Usage: deltaai.sh GRAPH INPUT OUTPUT_ROOT [MODE ...]" >&2
    exit 2
fi
graph=$1 input=$2 root=$3
shift 3
case "$graph" in
    chr1_400k|chr21_400k) defaults=(converge fixed queries resident) ;;
    chr1_1M) defaults=(converge fixed) ;;
    kgp_chr1) defaults=(converge) ;;
    kgp_chr21) defaults=(queries resident) ;;
    *) echo "Unknown graph: $graph" >&2; exit 2 ;;
esac
if (( $# == 0 )); then set -- "${defaults[@]}"; fi
# Reject unsupported combinations before creating output or allocating buffers.
for mode in "$@"; do
    case "$graph/$mode" in
        kgp_chr1/precision|kgp_chr1/converge|kgp_chr1/setup) ;;
        kgp_chr21/queries|kgp_chr21/resident) ;;
        chr*/converge|chr*/fixed|chr*/setup|*_400k/queries|*_400k/resident) ;;
        *) echo "Unsupported $graph mode: $mode" >&2; exit 2 ;;
    esac
done

: "${SLURM_JOB_ID:?Run under Slurm}" "${PANEL_VENV:?Set the DeltaAI virtual environment}"
src="${SLURM_SUBMIT_DIR:?}/experiments/gpu_baselines/gh200"
test -f "$src/benchmark.py"
module load python/3.11.9 cuda/13.1.1
source "$PANEL_VENV/bin/activate"
export LD_PRELOAD="$(g++-14 -print-file-name=libstdc++.so.6)${LD_PRELOAD:+:$LD_PRELOAD}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUPY_TF32=0 NVIDIA_TF32_OVERRIDE=0 CUPY_ENABLE_UMP=0 MIKADO_SANITY=1
export PYTHONDONTWRITEBYTECODE=1
set -uC
out="$root/$graph-$SLURM_JOB_ID"
mkdir -p "$root"
mkdir "$out"
export CUPY_CACHE_DIR="$root/cupy-cache" TRITON_CACHE_DIR="$root/triton-cache"
python -Bu "$src/benchmark.py" "$graph" preflight
python -Bu "$src/prepare.py" "$graph" "$input" "$out"
read -r hash artifact < "$out/artifact.sha256"
echo "Graph $graph, result directory $out"
nvidia-smi --query-gpu=name,driver_version --format=csv

# Each setup sample starts a new process. Verify PCA deliveries after timing
# in a separate CPU-only process, so CUDA is never initialized before fork.
run_mode() {
    python -Bu "$src/benchmark.py" "$graph" "$1" --artifact "$artifact" \
        --sha256 "$hash" --output "$out/$2" > "$out/$2.jsonl"
}
deliveries=()
for mode in "$@"; do
    echo "Starting $mode"
    case "$mode" in
        converge|fixed)
            run_mode "$mode" "$mode"
            deliveries+=("$out/$mode") ;;
        queries) run_mode queries queries ;;
        resident) python -Bu "$src/resident.py" "$graph" "$artifact" "$hash" > "$out/resident.jsonl" ;;
        setup) for i in {1..10}; do run_mode setup "setup-$i"; done ;;
        precision)
            ref=${PCA_REFERENCE:-"$input/ref_std.npz"}
            mkdir "$out/precision"
            for phase in fp32 fp64 verify; do
                python -Bu "$src/precision.py" "$phase" "$artifact" "$hash" "$ref" "$out/precision"
            done ;;
    esac
done
if (( ${#deliveries[@]} )); then
    python -Bu "$src/verify.py" "$graph" "$artifact" "$hash" "${deliveries[@]}"
    for dir in "${deliveries[@]}"; do
        python -B "$src/report.py" "$dir.jsonl" "$dir.verify.$SLURM_JOB_ID.jsonl" \
            > "$dir.summary.json"
    done
fi
