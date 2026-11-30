#!/bin/bash
#SBATCH -J pkd-D-io
#SBATCH -A naiss2026-4-1146-gpu
#SBATCH -p gpu
#SBATCH -N 1 --exclusive --mem=0
#SBATCH --gpus-per-node=4
#SBATCH -t 00:50:00
#SBATCH -o logs/%x-%j.out

# D, I/O: in the 1024^3 production-style run (D) each step with a snapshot or checkpoint
# took 220-265 s for ~34 GB (~150 MB/s), a quarter of the run. pkdgrav3 writes serially by
# default (bParaWrite = False). One step of 1024^3 on 4 ranks, then a snapshot and a
# checkpoint at step 1, written
#   serial_nobackup : serially to /nobackup (as in D)
#   para_nobackup   : in parallel (one file per writer, {i}) to /nobackup
#   para_local      : in parallel to the node-local NVMe (/scratch/local, 1.7 TB)
# The IO timer of step 1 is the write time. All outputs are deleted afterwards.
source envs/arrhenius_gh200.sh || { echo "submit from examples/benchmarks/nbody/pkdgrav3"; exit 1; }
L="srun -n 4 -c 72 --gpus-per-task=1 --cpu-bind=cores"
SET="nGrid=1024 nSteps=1 dRedTo=86.9284 iOutInterval=1 iCheckInterval=1"
LOC=/scratch/local/pkdio_$SLURM_JOB_ID; mkdir -p $LOC
run() { label=$1; shift; python benchmark_scripts/pkdbench.py --test D_io --label $label --timeout 1200 --launcher "$L" --set $SET "$@"; }
run serial_nobackup
run para_nobackup bParaWrite=True 'achIoPath="{name}.{step:05d}{type}.{i}"'
run para_local    bParaWrite=True "achIoPath=\"$LOC/{name}.{step:05d}{type}.{i}\"" "achCheckpointPath=\"$LOC/{name}.{step:05d}{type}\""
du -sh $LOC; rm -rf "$LOC"
for l in serial_nobackup para_nobackup para_local; do
    awk -v l=$l '!/^#/ && $1==1 {printf "%-16s IO timer at step 1: %.1f s\n", l, $3}' $PKD_RUN_ROOT/D_io/$SLURM_JOB_ID/$l/bench.timing
done
