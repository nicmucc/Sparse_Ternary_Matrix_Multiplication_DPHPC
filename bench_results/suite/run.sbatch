#!/bin/bash
#SBATCH --job-name=spr-baselines
#SBATCH --account=dphpc
#SBATCH --partition=jobs
#SBATCH --gpus=5060ti:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=bench_results/runs/slurm-%j.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
suite=bench_results/suite
out="$2"
revision="$3"
arch=sm_120
build="$PWD/build/synthetic-dispatch-$revision"
source /etc/profile.d/modules.sh
module load cuda/12.9
cuda_root=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
export LD_LIBRARY_PATH="$cuda_root/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$out/metadata" "$build"
if [[ ! -e "$build/source/Makefile" ]]; then
    tmp=$(mktemp -d "$build/source.XXXXXX")
    git archive "$revision" | tar -x -C "$tmp"
    mv "$tmp" "$build/source"
fi
{
    echo "job=$SLURM_JOB_ID mode=$1 revision=$revision"
    date -Is
    hostname
    nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,compute_cap --format=csv
    nvcc --version
    g++ --version
    lscpu
} > "$out/metadata/hardware-$SLURM_JOB_ID.txt"
make -C "$build/source" BUILD_DIR="$build/bin" CUDA_ARCH="$arch" \
    GPU_KERNEL_SRCS="gpu/spr/spr_v9.cu gpu/spr/spr_v11.cu gpu/spr/spr_v12.cu" \
    "$build/bin/gpu/bench_gpu"
bin="$build/bin/gpu/bench_gpu"
sha256sum "$bin" > "$out/metadata/binary-$SLURM_JOB_ID.sha256"
"$bin" --list > "$out/metadata/registered-$SLURM_JOB_ID.txt"
if [[ "$1" == smoke ]]; then
    for spec in '1 2560 640 0.5' '16 1024 1024 0.8' '128 1024 1024 0.9' '4096 4096 14336 0.5'; do
        read -r m k n s <<< "$spec"
        for kernels in auto '=rsrcore.ternary_v2_0.cuda@2,=tcsc.merged.cuda,=lib.cublas.cuda,=lib.cusparse.cuda'; do
            "$bin" --M "$m" --K "$k" --N "$n" --s "$s" --kernels "$kernels" --seed 2401 --warmup 1 --rounds 1 --ref-rows 2 --out "$out/smoke.csv"
        done
    done
    python3 - "$out/smoke.csv" <<'PY'
import csv,sys
rows=list(csv.DictReader(open(sys.argv[1])))
assert len(rows)==20 and all(r['ok']=='1' and float(r['max_err'])>=0 and float(r['median_ms'])>0 for r in rows), rows
print("All 20 smoke measurements passed.")
PY
else
    g++ -std=c++17 -O3 -I"$build/source/include" "$suite/choices.cpp" -o "$build/bin/gpu/choices"
    cp "$suite"/{choices.cpp,sweep.py,run.sbatch} "$out/metadata/"
    python3 -u "$out/metadata/sweep.py" "$bin" "$out"
fi
