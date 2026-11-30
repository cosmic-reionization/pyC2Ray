#!/bin/bash
#SBATCH -J pkd-B2
#SBATCH -A naiss2026-4-1146-gpu
#SBATCH -p gpu
#SBATCH -N 1 --exclusive --mem=0
#SBATCH --gpus-per-node=4
#SBATCH -t 00:50:00
#SBATCH -o logs/%x-%j.out

# B2: rank/thread layout on one GH200 node (4 GPUs, 4 x 72 Grace cores), N = 1024^3,
# the first 12 steps of the z = 150 -> 5, 100-step schedule (B1: the cost per step is
# nearly flat in z). In B1 the 72 cores were saturated and the GPU ~36 % busy, with all GPU
# work funneled through each rank's MPI thread, so more ranks per GPU may help.
#   r1x287    : 1 rank, all cores, all 4 GPUs (run directly)
#   r4x72_g1  : 4 ranks x 72 cores, --gpus-per-task=1
#   r4x72     : 4 ranks x 72 cores, every rank sees all 4 GPUs
#   r8x36     : 8 ranks x 36 cores (2 per Grace CPU), all GPUs visible
#   r16x18    : 16 ranks x 18 cores, all GPUs visible
# First: does --gpus-per-task confine a rank to one GPU on Arrhenius? (smoke job: one
# srun rank with --gpus-per-task=1 still kept all 4 GPUs busy)
source envs/arrhenius_gh200.sh || { echo "submit from examples/benchmarks/nbody/pkdgrav3"; exit 1; }
echo "=== srun -n 1 --gpus-per-task=1 nvidia-smi -L";  srun -n 1 -c 72 --gpus-per-task=1 nvidia-smi -L
echo "=== srun -n 4 --gpus-per-task=1";  srun -n 4 -c 72 --gpus-per-task=1 --cpu-bind=cores bash -c \
  'echo "rank $SLURM_PROCID CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES: $(nvidia-smi -L | tr "\n" " ")"'
SET="nGrid=1024 nSteps=12 dRedTo=22.7751"
run() { python benchmark_scripts/pkdbench.py --test B2 --timeout 900 --set $SET --label "$@"; }
run r1x287
run r4x72_g1 --launcher "srun -n 4 -c 72 --gpus-per-task=1 --cpu-bind=cores"
run r4x72    --launcher "srun -n 4 -c 72 --cpu-bind=cores"
run r8x36    --launcher "srun -n 8 -c 36 --cpu-bind=cores"
run r16x18   --launcher "srun -n 16 -c 18 --cpu-bind=cores"
