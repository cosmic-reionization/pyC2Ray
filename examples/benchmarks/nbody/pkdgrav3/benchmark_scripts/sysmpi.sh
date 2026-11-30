#!/bin/bash
# Run a command against the system MPICH (Slingshot: ch4:ofi + HPE libfabric/cxi) instead of
# the conda MPICH (UCX, no Slingshot support), e.g. as  srun ... sysmpi.sh pkdgrav3 x.par.
# Both are MPICH with the libmpi.so.12 ABI, so pkdgrav3, FFTW-MPI, HDF5 and mpi4py from the
# conda env work unchanged. pkdgrav3 has the conda lib dir as RPATH, which LD_LIBRARY_PATH
# cannot override: libmpi and its libfabric are preloaded instead.
S=/software/sse2/el9_gh200/manual
SYSMPI=${SYSMPI:-$S/MPICH/4.3.2/g14/cu13.0/hpc1}
SYSFABRIC=${SYSFABRIC:-$S/shs-libfabric/13.1/g11/hpc1}
export LD_LIBRARY_PATH=$SYSMPI/lib:$SYSFABRIC/lib:$S/CUDA/13.0.3_580.126.20/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# pkdgrav3 pins host buffers with cudaHostRegister (and uses the CUDA 12 runtime, the system
# MPICH CUDA 13): with MPICH's GPU support on, large receives fail ("cxil_map: write error",
# OFI trecv: Invalid argument). pkdgrav3 never passes device memory to MPI, so switch it off.
export MPIR_CVAR_ENABLE_GPU=${MPIR_CVAR_ENABLE_GPU:-0}
export LD_PRELOAD="$SYSFABRIC/lib/libfabric.so.1 $SYSMPI/lib/libmpi.so.12${LD_PRELOAD:+ $LD_PRELOAD}"
exec "$@"
