# Environment for running pkdgrav3 on Arrhenius (NSC) GPU nodes:
# 4x NVIDIA GH200 per node (aarch64 Grace CPU, 72 cores + 1 GPU per superchip, sm_90).
# Sourced by the job scripts, which are submitted from examples/benchmarks/nbody/pkdgrav3, e.g.
#   sbatch benchmark_scripts/jobs/arrhenius_B1.sh
# The login node is x86_64: the conda env and the pkdgrav3 build are aarch64 and only run
# on the GPU nodes. Do not use --export=NONE: srun steps then fail the TaskProlog.

# Paths (override before submitting if needed). The x86 `cpu` partition (CPU-only
# comparison, B3) uses the x86 miniforge with an env of the same name.
if [ "$(uname -m)" = x86_64 ]; then
    : "${PKD_MINIFORGE:=$HOME/miniforge3}"
else
    : "${PKD_MINIFORGE:=/nobackup/proj/disk/cosmic_reion_2026/personal/sgiri/home_offload/miniforge3-aarch64}"
fi
: "${PKD_CONDA_ENV:=matched_ic}"
: "${PKDGRAV3_SRC:=/nobackup/proj/disk/cosmic_reion_2026/personal/sgiri/projects/matched_ic_nbody/pkdgrav3-develop}"
: "${PKDGRAV3_EXE:=$PKDGRAV3_SRC/build-gh200/pkdgrav3}"
# Run directories (simulation outputs, not tracked): $PKD_RUN_ROOT/<test>/<job id>/<run label>
: "${PKD_RUN_ROOT:=/nobackup/proj/disk/cosmic_reion_2026/personal/sgiri/projects/matched_ic_nbody/bench_runs}"
export PKD_MINIFORGE PKD_CONDA_ENV PKDGRAV3_SRC PKDGRAV3_EXE PKD_RUN_ROOT

# Drop the x86 miniforge from PATH and any conda state inherited from the login node
export PATH=$(echo "$PATH" | tr : '\n' | grep -v miniforge | paste -sd:)
unset CONDA_EXE CONDA_PREFIX CONDA_SHLVL CONDA_DEFAULT_ENV CONDA_PYTHON_EXE MAMBA_EXE MAMBA_ROOT_PREFIX
source "$PKD_MINIFORGE/etc/profile.d/conda.sh"
conda activate "$PKD_CONDA_ENV"

# MPICH needs PMI2 for srun to wire the ranks (otherwise every rank is a singleton)
export SLURM_MPI_TYPE=pmi2
export BENCH_SYSTEM=arrhenius
: "${BENCH_BUILD:=cuda-sm90}"
export BENCH_BUILD
[ -x "$PKDGRAV3_EXE" ] || { echo "pkdgrav3 binary not found: $PKDGRAV3_EXE"; return 1; }

# Building pkdgrav3 for GH200 (on a GPU node; see matched_ic_nbody/jobs/test_develop_gh200.sbatch):
#   cmake -S $PKDGRAV3_SRC -B $PKDGRAV3_SRC/build-gh200 -DCMAKE_BUILD_TYPE=Release \
#     -DCMAKE_CUDA_ARCHITECTURES=90 -DTARGET_ARCHITECTURE=armv9-a -DCMAKE_PREFIX_PATH=$CONDA_PREFIX \
#     -DFFTW_ROOT=$CONDA_PREFIX -DBOOST_ROOT=$CONDA_PREFIX -DGSL_ROOT_DIR=$CONDA_PREFIX \
#     -DPython3_EXECUTABLE=$CONDA_PREFIX/bin/python
#   (GCC 13 -march=native breaks the sse2neon FRINT intrinsics on Grace: use armv9-a)
