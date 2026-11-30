#!/bin/bash
#SBATCH -J pkd-C-mpienv
#SBATCH -A naiss2026-4-1146-gpu
#SBATCH -p gpu
#SBATCH -N 2 --exclusive --mem=0
#SBATCH --gpus-per-node=4
#SBATCH -t 00:40:00
#SBATCH -o logs/%x-%j.out

# C prerequisite: pkdgrav3 with the system MPICH on 2 nodes failed in the first large
# receive ("cxil_map: write error", OFI trecv: Invalid argument), while a plain ping-pong
# runs at 23 GB/s. Likely cause: pkdgrav3's CUDA-pinned host buffers taken for GPU memory
# by the CUDA-aware MPICH/libfabric. Try environment settings on 1024^3, 2 steps, 8 ranks.
source envs/arrhenius_gh200.sh || { echo "submit from examples/benchmarks/nbody/pkdgrav3"; exit 1; }
L="srun -N 2 -n 8 --ntasks-per-node=4 -c 72 --gpus-per-task=1 --cpu-bind=cores"
srun -N 2 -n 2 --ntasks-per-node=1 bash -c 'echo "$(hostname) memlock: $(ulimit -l)"'
try() {
    label=$1; envs=$2
    echo "=== $label: $envs"
    python benchmark_scripts/pkdbench.py --test C_mpienv --label $label --timeout 420 \
      --set nGrid=1024 nSteps=2 dRedTo=60 --launcher "$L --export=ALL,$envs $PWD/benchmark_scripts/sysmpi.sh"
    grep -a -m3 -E "cxil_map|Fatal error|OFI call" $PKD_RUN_ROOT/C_mpienv/$SLURM_JOB_ID/$label/run.log
}
try nogpu        "MPIR_CVAR_ENABLE_GPU=0"
try nogpu_nomrc  "MPIR_CVAR_ENABLE_GPU=0,FI_MR_CACHE_MONITOR=disabled"
try nohmem       "MPIR_CVAR_ENABLE_GPU=0,FI_HMEM_DISABLE_P2P=1,FI_CXI_DISABLE_HMEM_DEV_REGISTER=1,FI_MR_CACHE_MONITOR=disabled"
try rxsoft       "MPIR_CVAR_ENABLE_GPU=0,FI_MR_CACHE_MONITOR=disabled,FI_CXI_RX_MATCH_MODE=software"
