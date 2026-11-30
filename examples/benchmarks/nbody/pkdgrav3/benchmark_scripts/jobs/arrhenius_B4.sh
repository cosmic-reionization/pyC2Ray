#!/bin/bash
#SBATCH -J pkd-B4
#SBATCH -A naiss2026-4-1146-gpu
#SBATCH -p gpu
#SBATCH -N 1 -n 1 -c 72
#SBATCH --gpus-per-node=1
#SBATCH -t 02:30:00
#SBATCH -o logs/%x-%j.out

# B4: accuracy vs. cost on one GH200 (1 GPU + 72 cores), full z = 150 -> 5 runs.
# B1/B2 used a constant dTheta = 0.7; pkdgrav3's own cosmology example uses
# classic_theta_switch() (0.40 above z = 20, 0.55 for 20 > z > 2, 0.70 below) with
# classic_replicas_switch() (2 replicas while theta < 0.52). Part 1, 256^3 with P(k)
# (256^3 grid) and FoF (20+ particles) at z = 5, compared with the theta = 0.4 reference:
#   theta07, theta055, theta04 (reference, 2 replicas), switch, switch + nGroup 256,
#   switch + nBucket 32
# Part 2: the switch at 512^3 (cost at a size that loads the GPU as in B1).
source envs/arrhenius_gh200.sh || { echo "submit from examples/benchmarks/nbody/pkdgrav3"; exit 1; }
OUT="nGridPk=256 iPkInterval=100 bFindGroups=True dTau=0.2/256 nMinMembers=20 iOutInterval=100"
SW="dTheta=classic_theta_switch() nReplicas=classic_replicas_switch()"
run() { label=$1; shift; python benchmark_scripts/pkdbench.py --test B4 --label $label --timeout 1800 --set nGrid=256 $OUT "$@"; }
run N256_theta04   dTheta=0.4 nReplicas=2
run N256_theta07   dTheta=0.7
run N256_theta055  dTheta=0.55
run N256_switch    $SW
run N256_switch_g256 $SW nGroup=256
run N256_switch_b32  $SW nBucket=32
python benchmark_scripts/pkdbench.py --test B4 --label N512_switch --timeout 4200 --set nGrid=512 $SW
