#!/bin/bash
#SBATCH -J pkd-B1
#SBATCH -A naiss2026-4-1146-gpu
#SBATCH -p gpu
#SBATCH -N 1 -n 1 -c 72
#SBATCH --gpus-per-node=1
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out

# B1 + B5 scouting on one GH200 superchip (1 GPU + 72 Grace cores), one rank run directly:
# full z = 150 -> 5 runs (100 steps, L = 100 Mpc/h) at N = 128^3, 256^3, 512^3. Gives time
# per step vs. z and vs. N, bytes per particle and peak GPU memory. A run that hits its
# timeout still records the steps it finished. Other sizes: pass them as arguments, e.g.
#   sbatch benchmark_scripts/jobs/arrhenius_B1.sh 384
# (the timeout is scaled from 512^3 = 961 s, with a 3x margin and at least 600 s)
source envs/arrhenius_gh200.sh || { echo "submit from examples/benchmarks/nbody/pkdgrav3"; exit 1; }
nvidia-smi -L
sizes=${*:-128 256 512}
for n in $sizes; do
    t=$(( 3 * 961 * n * n * n / (512 * 512 * 512) )); [ $t -lt 600 ] && t=600
    python benchmark_scripts/pkdbench.py --test B1 --label N$n --timeout $t --set nGrid=$n
done
