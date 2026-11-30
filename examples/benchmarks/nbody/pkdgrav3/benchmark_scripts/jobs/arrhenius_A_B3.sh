#!/bin/bash
#SBATCH -J pkd-A-B3
#SBATCH -A naiss2026-4-1146-gpu
#SBATCH -p gpu
#SBATCH -N 1 -n 1 -c 72
#SBATCH --gpus-per-node=1
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out

# A (correctness) and B3 (GPU vs. Grace CPU) on one GH200 superchip.
#  A1  pkdgrav3's ctest suite on the GPU build
#  A3  ICs do not depend on the rank count: 256^3 ICs (bWriteIC) from 1, 2 and 4 ranks
#  B3  the CPU-only build on the 72 Grace cores: 256^3, z = 150 -> 5, theta switch, with
#      P(k) and FoF at z = 5. The GPU twin is B4 N256_switch (same parameters), so this is
#      also A2: GPU vs. CPU P(k) and halo mass function.
source envs/arrhenius_gh200.sh || { echo "submit from examples/benchmarks/nbody/pkdgrav3"; exit 1; }
source benchmark_scripts/build_cpu.sh || exit 1

echo "=== A1 ctest (GPU build)"
( cd $(dirname $PKDGRAV3_EXE) && timeout 1800 ctest --output-on-failure -j 8 2>&1 | tail -25 )

echo "=== A3 ICs vs. rank count"
for np in 1 2 4; do
  python benchmark_scripts/pkdbench.py --test A --label ic_np$np --keep-outputs --timeout 600 \
    --set nGrid=256 nSteps=0 bWriteIC=True --launcher "srun -n $np -c $((72/np)) --cpu-bind=cores"
done
python - <<'PY'
import os, sys, numpy as np
sys.path.insert(0, "benchmark_scripts")
from tipsy_io import read_tipsy_dark
root = f"{os.environ['PKD_RUN_ROOT']}/A/{os.environ['SLURM_JOB_ID']}"
ref = read_tipsy_dark(f"{root}/ic_np1/bench.00000")[1]
for np_ in (2, 4):
    d = read_tipsy_dark(f"{root}/ic_np{np_}/bench.00000")[1]
    dx = d["pos"].astype(float) - ref["pos"]; dx -= np.round(dx)
    print(f"A3 ICs {np_} ranks vs 1 rank: max|dpos| = {np.abs(dx).max():.3e} box, "
          f"max|dvel|/rms = {np.abs(d['vel'].astype(float) - ref['vel']).max() / ref['vel'].std():.3e}, "
          f"bitwise identical: {np.array_equal(d['pos'], ref['pos']) and np.array_equal(d['vel'], ref['vel'])}")
PY

echo "=== B3 CPU-only on Grace (72 cores)"
PKDGRAV3_EXE=$PKDGRAV3_CPU_EXE BENCH_BUILD=cpu-grace python benchmark_scripts/pkdbench.py --test B3 \
  --label N256_switch_grace --timeout 7200 --set nGrid=256 nGridPk=256 iPkInterval=100 bFindGroups=True \
  dTau=0.2/256 nMinMembers=20 iOutInterval=100 "dTheta=classic_theta_switch()" "nReplicas=classic_replicas_switch()"
