#!/bin/bash
#SBATCH -J pkd-C-net
#SBATCH -A naiss2026-4-1146-gpu
#SBATCH -p gpu
#SBATCH -N 2 --exclusive --mem=0
#SBATCH --gpus-per-node=4
#SBATCH -t 00:45:00
#SBATCH -o logs/%x-%j.out

# C prerequisite: the network between nodes. The conda MPICH (5.0.2) uses the UCX netmod,
# which has no Slingshot support; the system MPICH (4.3.2, ch4:ofi + HPE libfabric/cxi) is
# swapped in at run time with benchmark_scripts/sysmpi.sh (same libmpi.so.12 ABI).
# 1. ping-pong between the two nodes with each MPI (Slingshot-11: ~20 GB/s, a few us)
# 2. pkdgrav3 1024^3, first 12 steps, 8 ranks (one per GH200) with each MPI; compare with
#    one node in B2 (r4x72_g1: 19.9 s per step)
source envs/arrhenius_gh200.sh || { echo "submit from examples/benchmarks/nbody/pkdgrav3"; exit 1; }
PP="srun -N 2 -n 2 --ntasks-per-node=1 -c 72"
echo "=== ping-pong, conda MPICH (UCX)"
timeout 240 $PP python benchmark_scripts/pingpong.py conda_ucx 2>&1 | grep -E "^conda_ucx|PINGPONG|rror" || echo "conda_ucx ping-pong FAILED or timed out"
echo "=== ping-pong, system MPICH (ofi/cxi)"
timeout 240 $PP benchmark_scripts/sysmpi.sh python benchmark_scripts/pingpong.py sys_cxi 2>&1 | grep -E "^sys_cxi|PINGPONG|rror" || echo "sys_cxi ping-pong FAILED or timed out"
echo "=== pkdgrav3 1024^3 on 2 nodes, 8 ranks"
L="srun -N 2 -n 8 --ntasks-per-node=4 -c 72 --gpus-per-task=1 --cpu-bind=cores"
SET="nGrid=1024 nSteps=12 dRedTo=22.7751"
python benchmark_scripts/pkdbench.py --test C --label N1024_n2_sysmpi --timeout 900 --set $SET \
  --launcher "$L $PWD/benchmark_scripts/sysmpi.sh"
python benchmark_scripts/pkdbench.py --test C --label N1024_n2_condampi --timeout 900 --set $SET --launcher "$L"
