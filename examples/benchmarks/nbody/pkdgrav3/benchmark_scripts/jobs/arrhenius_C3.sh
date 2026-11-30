#!/bin/bash
#SBATCH -J pkd-C3
#SBATCH -A naiss2026-4-1146-gpu
#SBATCH -p gpu
#SBATCH --exclusive --mem=0
#SBATCH --gpus-per-node=4
#SBATCH -t 00:40:00
#SBATCH -o logs/%x-%j.out

# C3: the FFT/grid parts across node counts. Same run as C (1024^3, 12 high-z steps of the
# 100-step schedule, theta 0.7, 4 ranks per node, system MPICH), with the analysis hook
# (benchmark_scripts/insitu.py) at steps 10, 11, 12: P(k) on a 512^3 grid (PCS, interlaced,
# one forward FFT per grid) and PCS density grids at 256^3 and 512^3 (assignment + write), each
# timed in insitu_timing.txt. IC generation (2LPT, FFTs) is step 0 of the bench timing.
# Node count from sbatch -N:  sbatch -N 4 benchmark_scripts/jobs/arrhenius_C3.sh
source envs/arrhenius_gh200.sh || { echo "submit from examples/benchmarks/nbody/pkdgrav3"; exit 1; }
nn=$SLURM_JOB_NUM_NODES; np=$((4 * nn)); n=${1:-1024}
export PKD_INSITU_FROM_STEP=10 PKD_FOF_TAU=0 PKD_GRID_SIZES="256 512" PKD_PK_GRID=512
L="srun -N $nn -n $np --ntasks-per-node=4 -c 72 --gpus-per-task=1 --cpu-bind=cores $PWD/benchmark_scripts/sysmpi.sh"
R=$PKD_RUN_ROOT/C3/$SLURM_JOB_ID/N${n}_n${nn}
for attempt in 1 2 3; do
    echo "=== ${n}^3 on $nn nodes ($np ranks), attempt $attempt"
    python benchmark_scripts/pkdbench.py --test C3 --label N${n}_n${nn} --timeout 1800 \
      --append benchmark_scripts/insitu.py --set nGrid=$n nSteps=12 dRedTo=22.7751 --launcher "$L" && break
    grep -aq "cxil_map" $R/run.log || break
    mv $R $R.cxifail$attempt
done
cat $R/insitu_timing.txt
