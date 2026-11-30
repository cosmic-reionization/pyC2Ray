#!/bin/bash
#SBATCH -J pkd-E3
#SBATCH -A naiss2026-4-1146-gpu
#SBATCH -p gpu
#SBATCH -N 1 -n 1 -c 72
#SBATCH --gpus-per-node=1
#SBATCH -t 01:30:00
#SBATCH -o logs/%x-%j.out

# E3: pyC2Ray (C2Ray_fstar, as in arrhenius_E.sh) on the output of the D rerun (D1b, job 5836347):
# its 256^3 PCS density grids and its own FoF haloes (valid at every step with iFofInterval),
# converted by to_pyc2ray.py. Steps 20 -> 27 (z = 18.0 -> 14.45; 182 -> 6555 haloes), 7 slices of
# 2 pyC2Ray steps. A full run to z = 5 (up to 1.9 million sources per slice) is a pyC2Ray
# production run (#45), not part of this N-body benchmark.
# Paths are in benchmark_scripts/pyc2ray_d_halo.yml. Optional arguments FIRST LAST (pkdgrav3 steps,
# default 20 27) choose the slices; results go to E/d_halo (default) or E/d_halo_FIRST_LAST.
: "${PYC2RAY_VENV:=/nobackup/proj/disk/cosmic_reion_2026/personal/sgiri/projects/pyc2ray_benchmarking/venv_arrhenius}"
export PYC2RAY_VENV
HERE=$PWD
source ../../envs/arrhenius_cuda.sh || { echo "submit from examples/benchmarks/nbody/pkdgrav3"; exit 1; }
FIRST=${1:-20}; LAST=${2:-27}
B=/nobackup/proj/disk/cosmic_reion_2026/personal/sgiri/projects/matched_ic_nbody/bench_runs
E=$B/E/d_halo; [ "$FIRST $LAST" = "20 27" ] || E=${E}_${FIRST}_${LAST}
SRC=$B/D/5836347/N1024_halo/pyc2ray_input/sources
mkdir -p $E/input $E/results
awk -v a=$FIRST -v b=$LAST 'NR>=a && NR<=b {printf "%d %s\n", NR, $1}' $SRC/redshift_sources.txt > $E/input/redshift_checkpoints.txt
Z0=$(awk 'NR==1{print $2}' $E/input/redshift_checkpoints.txt)
# a longer range writes ~0.26 GB of ionization grids per pyC2Ray step: keep them on node-local disk
RES=$E/results/; [ "$FIRST $LAST" = "20 27" ] || { RES=/scratch/local/e3_$SLURM_JOB_ID/; mkdir -p $RES; }
sed -e "s#^\(\s*zred_0:\).*#\1 $Z0#" -e "s#/E/d_halo/#/${E#$B/}/#g" -e "s#\(results_basename:\).*#\1 $RES#" \
    $HERE/benchmark_scripts/pyc2ray_d_halo.yml > $E/parameters.yml
grep -E "zred_0|results_basename|inputs_basename" $E/parameters.yml
cd $E && srun -n 1 --gpus-per-task=1 --cpu-bind=cores /usr/bin/time -v \
    python $HERE/benchmark_scripts/pyc2ray_pipeline_test.py $E/parameters.yml bench 2 2>&1 | tee pipeline.log | \
    grep -E "SLICE|PIPELINE OK|Traceback|Error|rror:|Elapsed|Maximum resident"
ls $RES | wc -l; du -sh $RES; cp $RES/*.log $E/ 2>/dev/null; [ "$RES" = "$E/results/" ] || rm -r -- "/scratch/local/e3_$SLURM_JOB_ID"
