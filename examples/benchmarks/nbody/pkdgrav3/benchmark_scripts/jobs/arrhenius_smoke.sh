#!/bin/bash
#SBATCH -J pkd-smoke
#SBATCH -A naiss2026-4-1146-gpu
#SBATCH -p gpu
#SBATCH -N 1 --exclusive --mem=0
#SBATCH --gpus-per-node=4
#SBATCH -t 00:20:00
#SBATCH -o logs/%x-%j.out

# Launch check on one GH200 node before the real tests: 256^3, L = 100 Mpc/h, 10 steps to z = 20.
#  direct : the binary run directly (singleton MPI), all 288 cores, sees all 4 GPUs
#  srun1  : srun, 1 rank, 72 cores, 1 GPU (the B1 layout)
#  srun4  : srun, 4 ranks x 72 cores, 1 GPU each (the multi-rank layout for B2/C)
# Each rank must report 71 worker threads, its own GPU and 100 % of tiles on the GPU.
source envs/arrhenius_gh200.sh || { echo "submit from examples/benchmarks/nbody/pkdgrav3"; exit 1; }
nvidia-smi -L
echo "=== rank binding (srun -n 4 -c 72 --gpus-per-task=1)"
srun -n 4 -c 72 --gpus-per-task=1 --cpu-bind=cores bash -c \
  'echo "rank $SLURM_PROCID/$SLURM_NTASKS gpu=$CUDA_VISIBLE_DEVICES cpus=$(taskset -cp $$ | cut -d: -f2)"'
SET="nGrid=256 nSteps=10 dRedTo=20"
python benchmark_scripts/pkdbench.py --test smoke --label direct --timeout 400 --set $SET
python benchmark_scripts/pkdbench.py --test smoke --label srun1 --timeout 300 --set $SET \
  --launcher "srun -n 1 -c 72 --gpus-per-task=1 --cpu-bind=cores"
python benchmark_scripts/pkdbench.py --test smoke --label srun4 --timeout 300 --set $SET \
  --launcher "srun -n 4 -c 72 --gpus-per-task=1 --cpu-bind=cores"
grep -h "MPI Ranks" -A3 $PKD_RUN_ROOT/smoke/$SLURM_JOB_ID/srun4/run.log | head -8
