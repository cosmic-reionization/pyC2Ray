# Build the CPU-only pkdgrav3 ($PKDGRAV3_SRC/build-<arch>-cpu) with the conda env already
# active; sets PKDGRAV3_CPU_EXE. Same flags as the GPU build, plus -DENABLE_CUDA=OFF.
arch=$(uname -m)
B=$PKDGRAV3_SRC/build-$arch-cpu
extra=""; [ "$arch" = aarch64 ] && extra="-DTARGET_ARCHITECTURE=armv9-a"
export CC=$CONDA_PREFIX/bin/gcc CXX=$CONDA_PREFIX/bin/g++
if [ ! -x $B/pkdgrav3 ]; then
  cmake -S $PKDGRAV3_SRC -B $B -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=OFF $extra \
    -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DFFTW_ROOT=$CONDA_PREFIX -DBOOST_ROOT=$CONDA_PREFIX \
    -DGSL_ROOT_DIR=$CONDA_PREFIX -DPython3_EXECUTABLE=$CONDA_PREFIX/bin/python > $B.cmake.log 2>&1 \
    || { tail -20 $B.cmake.log; return 1; }
  cmake --build $B -j ${SLURM_CPUS_PER_TASK:-32} > $B.build.log 2>&1 || { grep -E " error" $B.build.log | head; return 1; }
fi
grep -E "^USE_CUDA|CMAKE_CUDA_COMPILER:" $B/CMakeCache.txt
export PKDGRAV3_CPU_EXE=$B/pkdgrav3
echo "CPU-only build: $PKDGRAV3_CPU_EXE ($(git -C $PKDGRAV3_SRC log -1 --format=%h))"
