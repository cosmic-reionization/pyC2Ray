#!/bin/bash
#SBATCH -J pkd-C
#SBATCH -A naiss2026-4-1146-gpu
#SBATCH -p gpu
#SBATCH --exclusive --mem=0
#SBATCH --gpus-per-node=4
#SBATCH -o logs/%x-%j.out

# C: strong and weak scaling over nodes, one rank per GH200 (4 per node, 72 cores, own GPU),
# system MPICH over Slingshot (benchmark_scripts/sysmpi.sh; the conda MPICH crashes across
# nodes). Same 12 high-z steps as B2 (z = 150 -> 22.8 of the 100-step schedule, theta 0.7).
# Node count from sbatch -N, sizes as arguments, e.g.
#   sbatch -N 4 -t 01:00:00 benchmark_scripts/jobs/arrhenius_C.sh 1024 2048
source envs/arrhenius_gh200.sh || { echo "submit from examples/benchmarks/nbody/pkdgrav3"; exit 1; }
nn=$SLURM_JOB_NUM_NODES; np=$((4 * nn))
# per-node check: on n[28-29] every run failed in the first large receive ("cxil_map: write
# error") while other nodes ran the same case; log what differs
srun -N $nn -n $nn --ntasks-per-node=1 bash -c 'echo "$(hostname) memlock=$(ulimit -l) cxi=$(ls /sys/class/cxi 2>/dev/null | tr "\n" " ")kernel=$(uname -r)"' | sort
L="srun -N $nn -n $np --ntasks-per-node=4 -c 72 --gpus-per-task=1 --cpu-bind=cores $PWD/benchmark_scripts/sysmpi.sh"
# The system MPICH occasionally fails to register a receive buffer with the Slingshot NIC
# ("cxil_map: write error") within the first ~20 s; the same case on the same nodes then
# runs. Retry such a failure up to twice (the result file keeps the last attempt).
for n in "${@:-1024}"; do
    for attempt in 1 2 3; do
        echo "=== ${n}^3 on $nn nodes ($np ranks), attempt $attempt"
        python benchmark_scripts/pkdbench.py --test C --label N${n}_n${nn} --timeout 3300 \
          --set nGrid=$n nSteps=12 dRedTo=22.7751 --launcher "$L" && break
        grep -aq "cxil_map" $PKD_RUN_ROOT/C/$SLURM_JOB_ID/N${n}_n${nn}/run.log || break
        mv $PKD_RUN_ROOT/C/$SLURM_JOB_ID/N${n}_n${nn} $PKD_RUN_ROOT/C/$SLURM_JOB_ID/N${n}_n${nn}.cxifail$attempt
    done
done
