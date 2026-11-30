#!/bin/bash
#SBATCH -J pkd-B4acc
#SBATCH -A naiss2026-4-1146-gpu
#SBATCH -p gpu
#SBATCH -N 1 -n 1 -c 72
#SBATCH --gpus-per-node=1
#SBATCH -t 00:50:00
#SBATCH -o logs/%x-%j.out

# B4 accuracy: the 256^3 settings of arrhenius_B4.sh again, with P(k) (256^3, PCS,
# interlaced) and FoF (0.2 of the mean spacing, 20+ particles) at z = 5 written by the
# in-situ hook (pkdgrav3's own P(k) output skips the last step). Reference: theta = 0.4.
source envs/arrhenius_gh200.sh || { echo "submit from examples/benchmarks/nbody/pkdgrav3"; exit 1; }
export PKD_INSITU_FROM_STEP=100 PKD_PK_GRID=256 PKD_PK_STEPS=100 PKD_GRID_SIZES="" PKD_FOF_MIN=20
export PKD_FOF_TAU=$(python -c "print(0.2/256)")
SW="dTheta=classic_theta_switch() nReplicas=classic_replicas_switch()"
run() { label=$1; shift; python benchmark_scripts/pkdbench.py --test B4acc --label $label --timeout 1200 \
  --append benchmark_scripts/insitu.py --set nGrid=256 bFindGroups=True dTau=0.2/256 nMinMembers=20 "$@"; }
run N256_theta04   dTheta=0.4 nReplicas=2
run N256_theta07   dTheta=0.7
run N256_theta055  dTheta=0.55
run N256_switch    $SW
run N256_switch_g256 $SW nGroup=256
run N256_switch_b32  $SW nBucket=32
