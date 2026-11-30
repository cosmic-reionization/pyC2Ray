#!/bin/bash
#SBATCH -J pkd-B3-x86
#SBATCH -A naiss2025-3-69-cpu
#SBATCH -p cpu
#SBATCH -N 1 --exclusive --mem=0
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out

# B3 on an x86 `cpu` node (2x AMD EPYC, 256 cores), CPU-only build, CPU allocation:
# 256^3, z = 150 -> 5, theta switch, P(k) and FoF at z = 5 (same as B4 N256_switch on the
# GPU and B3 N256_switch_grace), with 2 ranks x 128 cores (one per socket).
source envs/arrhenius_gh200.sh || { echo "submit from examples/benchmarks/nbody/pkdgrav3"; exit 1; }
SLURM_CPUS_PER_TASK=64 source benchmark_scripts/build_cpu.sh || exit 1
PKDGRAV3_EXE=$PKDGRAV3_CPU_EXE BENCH_BUILD=cpu-x86 python benchmark_scripts/pkdbench.py --test B3 \
  --label N256_switch_x86 --timeout 9000 --launcher "srun -n 2 -c 128 --cpu-bind=cores" \
  --set nGrid=256 nGridPk=256 iPkInterval=100 bFindGroups=True dTau=0.2/256 nMinMembers=20 iOutInterval=100 \
  "dTheta=classic_theta_switch()" "nReplicas=classic_replicas_switch()"
