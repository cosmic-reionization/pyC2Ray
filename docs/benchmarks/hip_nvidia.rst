HIP on NVIDIA
=============

.. list-table::
   :widths: 25 75

   * - System
     - Arrhenius (NSC, NAISS): 4 NVIDIA GH200 Grace Hopper superchips per node, each an H100 GPU with 96 GB HBM3 and a 72-core NVIDIA Grace (Arm Neoverse-V2) CPU (see :doc:`cuda_nvidia`)
   * - Build
     - HIP for NVIDIA (``HIP_PLATFORM=nvidia``): ``hipcc`` calling ``nvcc`` from CUDA 13.0, ``sm_90``, with the HIP 7.2 headers
   * - Code
     - pyC2Ray `1.0.0 <https://github.com/cosmic-reionization/pyC2Ray/releases/tag/v1.0.0>`_. The runs used commit ``0a86ee7`` (PR `#53 <https://github.com/cosmic-reionization/pyC2Ray/pull/53>`_), whose code is identical to 1.0.0
   * - A GPU
     - one GH200; one MPI rank per GPU

Since the HIP port, ASORA has a single source for CUDA and HIP. On NVIDIA GPUs it can be built either with ``nvcc`` directly (:doc:`cuda_nvidia`) or with ``hipcc``, which then calls ``nvcc``. This page shows that both builds give the same results at the same speed, so the figures on the :doc:`CUDA on NVIDIA <cuda_nvidia>` page apply to this build as well.

Building
--------

On NVIDIA, HIP is a thin header layer over the CUDA runtime: only the HIP headers and ``hipcc`` are needed, not ROCm. They are not packaged for Arm (aarch64) systems such as the GH200 and were built from the ``HIP``, ``hipother`` and ``hipcc`` sources.

- **HIP version:** the headers of HIP 7.2 or later are needed with CUDA 13; earlier ones do not compile against it.
- **Native file:** ``pip install . -Csetup-args=--native-file=$PWD/hipnative_nvidia.ini -Csetup-args=-Dgpu-architecture=90``, with ``HIP_PLATFORM=nvidia`` set. ``hipnative_nvidia.ini`` declares ``hipcc`` as the CUDA compiler, because Meson does not recognise it as a C++ compiler on NVIDIA.
- **hipcc:** its NVIDIA backend (HIP 7.2) does not pass the HIP include path and ``-D__HIP_PLATFORM_NVIDIA__`` to ``nvcc``. These need to be added, either by patching ``hipcc`` or in the compiler flags.

The full recipe used here, with the ``hipcc`` patch, is ``envs/arrhenius_hip.sh`` in `examples/benchmarks <https://github.com/cosmic-reionization/pyC2Ray/tree/benchmarks-v1.0.0/examples/benchmarks>`_ at the tag ``benchmarks-v1.0.0`` (``benchmark`` branch).

A. Correctness
--------------

The output of the HIP build is **bit-identical** to that of the native CUDA build: every ionized-fraction and photoionization-rate file of the I-front (22 files), shadow (4) and multi-source tests (40) matches exactly. ``pytest tests`` passes. The comparisons with the analytical solution and with CPU raytracing are therefore the same as on the :doc:`CUDA on NVIDIA <cuda_nvidia>` page.

.. figure:: ../fig/benchmarks/hip_nvidia/A_ifront.png
   :width: 80%

   I-front test with the HIP build: radius (left) and velocity (right) of the ionization front, numerical against analytical.

.. figure:: ../fig/benchmarks/hip_nvidia/A_shadow.png
   :width: 90%

   Shadow test with the HIP build: ionized fraction (left) and photoionization rate (right) behind the dense clump (white contour).

B–E. Performance
----------------

All tests B–E were run with the same cases as the native CUDA build, and every point was compared with the same point of the native CUDA build.

.. figure:: ../fig/benchmarks/hip_nvidia/hip_vs_cuda.png
   :width: 100%

   HIP time / native CUDA time of every matched point of B–E (raytracing time per iteration for D, kernel time for E), with the median of each test on top. Open symbols: points shorter than 1 s.

- **The HIP build is as fast as native CUDA:** the median ratio is 0.997–1.002 for every test. The kernels are compiled by the same ``nvcc``, and the HIP calls map directly onto the CUDA runtime.
- **The kernel itself is unchanged:** its FP64 operation count is identical in the two builds, and its DRAM traffic agrees within 0.5 % (E).
- **The points that differ by more than 5 % are run-to-run noise,** in both directions: the shortest steps (C1/C2 at 4–16 GPUs, dominated by MPI Reduce + Bcast) and raytracing iterations of 9–150 ms (D).
- **B1 at** :math:`N_\mathrm{mesh}` **= 1024** (the low point) fills 94.5 of the 96 GB. Both builds then alternate between fast and slow calls, and their fastest calls agree (0.774 s and 0.775 s for 10\ :sup:`4` sources at R = 15). The native CUDA median happened to fall on a slow call.

All findings on the :doc:`CUDA on NVIDIA <cuda_nvidia>` page therefore hold for the HIP build.
