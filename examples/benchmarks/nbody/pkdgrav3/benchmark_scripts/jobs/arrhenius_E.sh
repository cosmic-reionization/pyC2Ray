#!/bin/bash
#SBATCH -J pkd-E
#SBATCH -A naiss2026-4-1146-gpu
#SBATCH -p gpu
#SBATCH -N 1 -n 1 -c 72
#SBATCH --gpus-per-node=1
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out

# E: pkdgrav3 -> pyC2Ray pipeline test. pyC2Ray (native CUDA build of the ASORA benchmarks,
# envs/arrhenius_cuda.sh) with C2Ray_fstar (benchmark_scripts/pyc2ray_pipeline_test.py) on input made by to_pyc2ray.py:
# density = the 256^3 PCS grids of the D run (1024^3, steps 108-109, z = 5.037 -> 5.0),
# sources = the z = 5 FoF catalogue of the B4 256^3 run (same seed and cosmology; the D run's
# own FoF statistics are corrupted by the in-situ grid hook). One redshift slice, 2 steps.
# Paths are in benchmark_scripts/pyc2ray_pipeline_test.yml (copied to the run directory).
: "${PYC2RAY_VENV:=/nobackup/proj/disk/cosmic_reion_2026/personal/sgiri/projects/pyc2ray_benchmarking/venv_arrhenius}"
export PYC2RAY_VENV
HERE=$PWD
source ../../envs/arrhenius_cuda.sh || { echo "submit from examples/benchmarks/nbody/pkdgrav3"; exit 1; }
E=/nobackup/proj/disk/cosmic_reion_2026/personal/sgiri/projects/matched_ic_nbody/bench_runs/E/pipeline_test
python -c "import pyc2ray, tools21cm; print('pyc2ray', pyc2ray.__file__)"
cd $E && srun -n 1 --gpus-per-task=1 --cpu-bind=cores /usr/bin/time -v \
    python $HERE/benchmark_scripts/pyc2ray_pipeline_test.py $E/parameters.yml bench 2 2>&1 | tee pipeline.log | \
    grep -E "PIPELINE OK|Traceback|Error|rror:|Elapsed|Maximum resident"
ls $E/results | head
