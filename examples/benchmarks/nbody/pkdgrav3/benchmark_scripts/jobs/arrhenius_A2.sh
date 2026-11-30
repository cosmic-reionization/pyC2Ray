#!/bin/bash
#SBATCH -J pkd-A2
#SBATCH -A naiss2026-4-1146-gpu
#SBATCH -p gpu
#SBATCH -N 1 -n 1 -c 72
#SBATCH --gpus-per-node=1
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out

# A2: GPU build vs. CPU-only build from identical ICs, on one GH200 superchip (the CPU-only
# build on its 72 Grace cores). 256^3, theta switch (production setting, B4), z = 150 -> 5 with
# step boundaries at z = 10, 8, 6, 5 (steps 40, 60, 85, 100; one extra step to z = 4.95 so that
# pkdgrav3 also writes P(k) at step 100, which it skips at the last step). FoF statistics
# (0.2 of the mean spacing, 20+ particles) every 5 steps; the notebook compares P(k) and the
# halo mass function at z = 10, 8, 6, 5. pkdgrav3's own P(k) is only measured at step 0 with the
# default (classic) integrator (iPkInterval acts only with bNewKDK), so
# "sbatch arrhenius_A2.sh pk" reruns both builds without FoF and measures P(k) at steps 40, 60,
# 85, 100 with the analysis hook (benchmark_scripts/insitu.py; 256^3, PCS, interlaced). FoF is
# off there because the hook reuses the ephemeral memory that holds the group table (see D).
source envs/arrhenius_gh200.sh || { echo "submit from examples/benchmarks/nbody/pkdgrav3"; exit 1; }
source benchmark_scripts/build_cpu.sh || exit 1
SET=(nGrid=256 "nSteps=[40,20,25,15,1]" "dRedTo=[10,8,6,5,4.95]" iOutInterval=5
     bFindGroups=True dTau=0.2/256 nMinMembers=20 nGridPk=256 iPkInterval=5
     "dTheta=classic_theta_switch()" "nReplicas=classic_replicas_switch()")
L="srun -n 1 -c 72 --cpu-bind=cores"
APPEND=()
if [ "$1" = pk ]; then
    SET=(nGrid=256 "nSteps=[40,20,25,15,1]" "dRedTo=[10,8,6,5,4.95]"
         "dTheta=classic_theta_switch()" "nReplicas=classic_replicas_switch()")
    export PKD_INSITU_FROM_STEP=40 PKD_PK_GRID=256 PKD_PK_STEPS="40 60 85 100" PKD_GRID_SIZES="" PKD_FOF_TAU=0
    APPEND=(--append benchmark_scripts/insitu.py)
fi
SFX=${1:+_$1}

echo "=== A2 GPU build"
python benchmark_scripts/pkdbench.py --test A2 --label N256_gpu$SFX --timeout 1800 --launcher "$L" "${APPEND[@]}" --set "${SET[@]}"
echo "=== A2 CPU-only build (Grace)"
PKDGRAV3_EXE=$PKDGRAV3_CPU_EXE BENCH_BUILD=cpu-grace python benchmark_scripts/pkdbench.py --test A2 \
  --label N256_grace$SFX --timeout 2700 --launcher "$L" "${APPEND[@]}" --set "${SET[@]}"
ls $PKD_RUN_ROOT/A2/$SLURM_JOB_ID/*/ | grep -cE "pk|fofstats"; ls $PKD_RUN_ROOT/A2/$SLURM_JOB_ID/*/pk 2>/dev/null
