#!/bin/bash
#SBATCH -J pkd-D
#SBATCH -A naiss2026-4-1146-gpu
#SBATCH -p gpu
#SBATCH -N 1 --exclusive --mem=0
#SBATCH --gpus-per-node=4
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out

# D: production-style run on one node (4 GH200, one rank each), L = 100 Mpc/h, z = 150 -> 5:
# 10 steps to z = 30, then 99 equal steps to z = 5 (~10.8 Myr, the output cadence), theta 0.7
# (B4: P(k) at z = 5 within 0.5 % of theta 0.4 for k < 4 h/Mpc), and at every step:
#  - FoF by pkdgrav3 itself (bFindGroups; 0.2 of the mean spacing, 10+ particles). It writes
#    the .fofstats only at output steps (here 50 and 100), so the FoF cost is its timer and
#    the write cost the "Written statistics" lines. Running FoF again from the analysis hook
#    crashed pkdgrav3's own FoF after 9 steps on 4 ranks: writing statistics every step
#    needs a small change in pkdgrav3 (GroupStats + WriteGroupStats after its NewFof).
#  - PCS density grids at 256^3 and 512^3 from z = 30 on (benchmark_scripts/insitu.py, grids/).
# One
# checkpoint (step 100) and two particle snapshots (steps 50, 100) to time the I/O; deleted
# afterwards, grids and FoF statistics are kept. A 128^3 dry run of the same setup goes first.
# Usage: sbatch arrhenius_D.sh [N]   (default 1024)
source envs/arrhenius_gh200.sh || { echo "submit from examples/benchmarks/nbody/pkdgrav3"; exit 1; }
N=${1:-1024}
prod() { n=$1; shift; echo "nGrid=$n nSteps=[10,99] dRedTo=[30,5] bFindGroups=True dTau=0.2/$n nMinMembers=10 $*"; }
export PKD_INSITU_FROM_STEP=10 PKD_FOF_TAU=0

echo "=== dry run 128^3 (grids 64, 128)"
PKD_GRID_SIZES="64 128" python benchmark_scripts/pkdbench.py --test D --label N128_dry --timeout 900 \
  --append benchmark_scripts/insitu.py --set $(prod 128 iCheckInterval=100 iOutInterval=50) \
  --launcher "srun -n 1 -c 72 --gpus-per-task=1 --cpu-bind=cores"
R=$PKD_RUN_ROOT/D/$SLURM_JOB_ID/N128_dry
ng=$(ls $R/grids/*.grid 2>/dev/null | wc -l); nf=$(ls $R/*.fofstats* 2>/dev/null | wc -l)
echo "dry run: $ng grid files (expect 200), $nf FoF files (expect >= 2); timing:"; tail -2 $R/insitu_timing.txt
[ "$ng" -ge 190 ] && [ "$nf" -ge 2 ] || { echo "=== dry run FAILED, stopping"; exit 1; }

echo "=== node-local disk"; df -h /tmp ${TMPDIR:-} /scratch/local 2>/dev/null
echo "=== production-style ${N}^3, 4 ranks"
PKD_GRID_SIZES="256 512" python benchmark_scripts/pkdbench.py --test D --label N${N}_prod --timeout 13500 \
  --append benchmark_scripts/insitu.py --set $(prod $N iCheckInterval=100 iOutInterval=50) \
  --launcher "srun -n 4 -c 72 --gpus-per-task=1 --cpu-bind=cores"
R=$PKD_RUN_ROOT/D/$SLURM_JOB_ID/N${N}_prod
echo "grids: $(ls $R/grids/*.grid | wc -l) files, $(du -sh $R/grids | cut -f1); FoF: $(ls $R/*.fofstats* | wc -l) files, $(du -ch $R/*.fofstats* | tail -1 | cut -f1)"
grep -a -E "Writing output|heckpoint.*Wallclock|Written statistics|Writing checkpoint" $R/run.log | tail -6
