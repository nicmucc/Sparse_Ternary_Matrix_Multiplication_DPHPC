#!/bin/bash
#SBATCH --job-name=spr-2gpu
#SBATCH --account=dphpc_4gpu
#SBATCH --partition=jobs
#SBATCH --nodes=1
#SBATCH --gpus=1080ti:2
#SBATCH --time=00:30:00
#SBATCH --output=results/two-gpu-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
out="results/gpu_2gpu/$SLURM_JOB_ID"
build="build/two_gpu/$SLURM_JOB_ID"
mkdir -p "$out"
{
    hostname
    echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
    nvidia-smi topo -m
    nvcc --version
} > "$out/hardware.txt"
make build-two-gpu BUILD_DIR="$build" CUDA_ARCH="${CUDA_ARCH:-sm_61}"
bin="$build/gpu/bench_two_gpu"
header='M,K,N,s,kernel,devices,k,round,ms,verified_rows,max_abs_error'
echo "$header" > "$out/check.csv"
# Full output checks across an odd split, ragged tiles, opposite patterns,
# empty slots (all-zero W), and the wide-mask specializations.
"$bin" 259 67 101 0.5 5 6 1 >> "$out/check.csv"
"$bin" 3 19 67 0 48 64 1 >> "$out/check.csv"
"$bin" 2 17 5 1 4 4 1 >> "$out/check.csv"
echo "$header" > "$out/samples.csv"
for dims in '128 4096 4096' '512 4096 14336' '4096 4096 14336'; do
    read -r m k n <<< "$dims"
    for s in 0.50 0.90 0.99; do
        case "$s" in
            0.50) k8=5; k9=6 ;;
            0.90) k8=6; k9=6 ;;
            0.99) k8=4; k9=4 ;;
        esac
        echo "Measuring M=$m K=$k N=$n s=$s"
        "$bin" "$m" "$k" "$n" "$s" "$k8" "$k9" 9 >> "$out/samples.csv"
    done
done
python3 bench/two_gpu/summarize.py "$out/samples.csv" > "$out/summary.csv"
