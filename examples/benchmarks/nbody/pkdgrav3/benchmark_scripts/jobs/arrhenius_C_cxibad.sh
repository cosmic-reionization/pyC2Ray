#!/bin/bash
#SBATCH -J pkd-C-cxibad
#SBATCH -A naiss2026-4-1146-gpu
#SBATCH -p gpu
#SBATCH -N 2 --exclusive --mem=0 --nodelist=n145,n443
#SBATCH --gpus-per-node=4
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out

# C prerequisite: with the system MPICH, pkdgrav3 multi-node runs fail at random in the
# first large receive ("cxil_map: write error": the Slingshot driver could not pin the
# receive buffer). 1 of 1 runs failed on 2 nodes (n[28-29]), 2 of 2 on 8 nodes, 0 of 1 on 4
# nodes, 0 of 4 on 2 nodes (n[207-208]); on 4 other nodes 15 of 15 runs passed with any
# setting. The failures follow nodes: local rank 0 on n145 and n443 failed 5 times in a row.
# Each candidate fix 3 times on those two nodes: 1024^3, IC + 1 step, 8 ranks.
source envs/arrhenius_gh200.sh || { echo "submit from examples/benchmarks/nbody/pkdgrav3"; exit 1; }
srun -N 2 -n 2 --ntasks-per-node=1 bash -c 'echo "$(hostname) $(numactl -H | grep -E "^node [0-9]+ size" | tr "\n" " ")"' | sort | head -4
L="srun -N 2 -n 8 --ntasks-per-node=4 -c 72 --gpus-per-task=1 --cpu-bind=cores"
try() {
    label=$1; opts=$2
    for i in 1 2 3; do
        python benchmark_scripts/pkdbench.py --test C_cxibad --label ${label}_$i --timeout 300 \
          --set nGrid=1024 nSteps=1 dRedTo=86.9284 --launcher "$L $opts $PWD/benchmark_scripts/sysmpi.sh" \
          | grep -E "\] (OK|FAILED|TIMEOUT)" | cut -c1-90
    done
}
try base      ""
try membind   "--mem-bind=local"
try odp       "--export=ALL,FI_CXI_ODP=1"
try nocudaapi "--export=ALL,FI_CUDA_API_PERMITTED=0"
try nomrcache "--export=ALL,FI_MR_CACHE_MONITOR=disabled"
