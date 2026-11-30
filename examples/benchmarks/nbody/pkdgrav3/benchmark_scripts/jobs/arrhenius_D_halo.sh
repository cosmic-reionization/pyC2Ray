#!/bin/bash
#SBATCH -J pkd-D-halo
#SBATCH -A naiss2026-4-1146-gpu
#SBATCH -p gpu
#SBATCH -N 1 --exclusive --mem=0
#SBATCH --gpus-per-node=4
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out

# D rerun with valid halo catalogues at every step. Needs pkdgrav3 with iFofInterval
# (branch sgiri-fofstats, benchmark_scripts/pkdgrav3_iFofInterval.patch): the group statistics
# are written straight after each step, before the in-situ grid hook reuses the ephemeral
# memory that holds the group table (in the first D run the hook corrupted the .fofstats).
# Same schedule as D (10 steps to z = 30, then 99 equal steps to z = 5, one node, 4 ranks) with
# the production settings found since: theta switch (B4), FoF (0.2 of the mean spacing, 10+
# particles) and .fofstats at every step, PCS density grid 256^3 from z = 30 on. No snapshots
# or checkpoints (D3 measured those) and no 512^3 grids: the project's disk quota.
# Usage: sbatch arrhenius_D_halo.sh [N]   (default 1024)
P=/nobackup/proj/disk/cosmic_reion_2026/personal/sgiri/projects/matched_ic_nbody
export PKDGRAV3_SRC=$P/pkdgrav3-fofstats PKDGRAV3_EXE=$P/pkdgrav3-fofstats/build-gh200/pkdgrav3
source envs/arrhenius_gh200.sh || { echo "submit from examples/benchmarks/nbody/pkdgrav3"; exit 1; }
N=${1:-1024}
prod() { n=$1; echo "nGrid=$n nSteps=[10,99] dRedTo=[30,5] bFindGroups=True dTau=0.2/$n nMinMembers=10 iFofInterval=1"; }
SW=("dTheta=classic_theta_switch()" "nReplicas=classic_replicas_switch()")
export PKD_INSITU_FROM_STEP=10 PKD_FOF_TAU=0 PKD_GRID_SIZES=256

echo "=== dry run 128^3"
python benchmark_scripts/pkdbench.py --test D --label N128_halo_dry --timeout 900 \
  --append benchmark_scripts/insitu.py --set $(prod 128) "${SW[@]}" \
  --launcher "srun -n 4 -c 72 --gpus-per-task=1 --cpu-bind=cores"
R=$PKD_RUN_ROOT/D/$SLURM_JOB_ID/N128_halo_dry
nf=$(ls $R/*.fofstats* 2>/dev/null | wc -l); echo "dry run: $nf FoF files (expect 109)"
[ "$nf" -ge 100 ] || { echo "=== dry run FAILED, stopping"; exit 1; }

echo "=== ${N}^3, 4 ranks"
python benchmark_scripts/pkdbench.py --test D --label N${N}_halo --timeout 9900 \
  --append benchmark_scripts/insitu.py --set $(prod $N) "${SW[@]}" \
  --launcher "srun -n 4 -c 72 --gpus-per-task=1 --cpu-bind=cores"
R=$PKD_RUN_ROOT/D/$SLURM_JOB_ID/N${N}_halo
echo "grids: $(ls $R/grids/*.grid | wc -l) files, $(du -sh $R/grids | cut -f1); FoF: $(ls $R/*.fofstats* | wc -l) files, $(du -ch $R/*.fofstats* | tail -1 | cut -f1)"
python - $R <<'PY'
import sys, numpy as np
sys.path.insert(0, "benchmark_scripts")
from read_fofstats import read_fofstats
R = sys.argv[1]
for s in (20, 50, 80, 109):
    g = read_fofstats(f"{R}/bench.{s:05d}")
    ok = len(g) and np.all(g["nDM"] >= 10) and np.allclose(g["fMass"] / g["nDM"], g["fMass"][0] / g["nDM"][0])
    print(f"step {s}: {len(g)} groups, largest {g['nDM'].max() if len(g) else 0} particles, {'valid' if ok else 'INVALID'}")
PY
