#!/bin/bash
#SBATCH -J pkd-A1
#SBATCH -A naiss2026-4-1146-gpu
#SBATCH -p gpu
#SBATCH -N 1 -n 1 -c 72
#SBATCH --gpus-per-node=1
#SBATCH -t 00:40:00
#SBATCH -o logs/%x-%j.out

# A1: pkdgrav3's ctest suite on the GPU build, with the testdata submodule checked out
# (git submodule update --init testdata: CLASS file for the lin_* tests) and at most two
# tests at a time (with 8 at a time the 2-rank 128^3 ic_hybrid test ran out of memory).
source envs/arrhenius_gh200.sh || { echo "submit from examples/benchmarks/nbody/pkdgrav3"; exit 1; }
B=$(dirname $PKDGRAV3_EXE)
export CC=$CONDA_PREFIX/bin/gcc CXX=$CONDA_PREFIX/bin/g++ CUDAHOSTCXX=$CONDA_PREFIX/bin/g++
cmake $B > /dev/null && cmake --build $B -j 64 > /dev/null || { echo "reconfigure/build failed"; exit 1; }
echo "testdata: $(git -C $PKDGRAV3_SRC submodule status testdata)"
cd $B && timeout 2000 ctest --output-on-failure -j 2 2>&1 | tail -40
