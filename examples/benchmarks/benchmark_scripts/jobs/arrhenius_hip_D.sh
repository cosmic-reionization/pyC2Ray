#!/bin/bash
#SBATCH -J bench-hip-D
#SBATCH -A naiss2026-4-1146-gpu
#SBATCH -p gpu
#SBATCH -N 1 --exclusive --mem=0
#SBATCH -t 01:30:00
#SBATCH -o logs/%x-%j.out
#SBATCH --gpus-per-node=4

# HIP build on NVIDIA (envs/arrhenius_hip.sh), otherwise the same as arrhenius_D.sh:
# D: end-to-end evolve3D timestep (GPU raytracing + CPU chemistry) on one GH200 GPU and its
# Grace CPU (the Fortran chemistry is not threaded). Arrhenius bills whole GPU nodes, so three
# independent sets run at once, one per GPU with its own 72 cores (one results file each):
#  GPU0  default cases (N_mesh = 100, 256; R:sources 15:100, 15:1e4, 30:1e4, 15:1e5), batch 8
#  GPU1  N_mesh = 256, same cases, batch 64 (B4: 5x the batch-8 raytracing throughput)
#  GPU2  N_mesh = 512, 15:100 and 15:1e4, batch 64 (largest batch that fits at 512, B4)
source envs/arrhenius_hip.sh || { echo "submit from examples/benchmarks"; exit 1; }
F='allocated\|Deallocating\|selected ID\|GPU Device'
run() { local g=$1; shift
  CUDA_VISIBLE_DEVICES=$g taskset -c $((g * 72))-$((g * 72 + 71)) python benchmark_scripts/D_timestep.py "$@" 2>&1 \
    | grep -v "$F" | sed "s/^/[gpu$g] /"; }
run 0 &
run 1 --mesh-sizes 256 --batch-sizes 64 &
run 2 --mesh-sizes 512 --cases 15:100 15:10000 --batch-sizes 64 &
wait
