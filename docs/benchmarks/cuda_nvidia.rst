CUDA on NVIDIA
==============

.. list-table::
   :widths: 25 75

   * - System
     - Arrhenius (NSC, NAISS): 4 NVIDIA GH200 Grace Hopper superchips per node, each an H100 GPU with 96 GB HBM3 and a 72-core NVIDIA Grace (Arm Neoverse-V2) CPU, coupled by NVLink-C2C; Slingshot-11 interconnect
   * - Build
     - native CUDA: ``nvcc`` from CUDA 13.0, ``sm_90``
   * - Code
     - pyC2Ray before the HIP port (tag ``cuda-native-baseline``), as a reference. pyC2Ray `1.0.0 <https://github.com/cosmic-reionization/pyC2Ray/releases/tag/v1.0.0>`_ can still be built with ``nvcc``; it passes the test suite but was not benchmarked. The 1.0.0 HIP build on the same GPUs gives bit-identical results at the same speed (:doc:`hip_nvidia`)
   * - A GPU
     - one GH200; one MPI rank per GPU

The tests are described on the :doc:`Benchmarks <../benchmarks>` page, and the :doc:`overview` compares these results with the AMD GPUs. The HIP build on the same system gives identical results (:doc:`hip_nvidia`).

A. Correctness
--------------

All checks pass:

- **I-front:** the ionization front follows the analytical solution.
- **Shadow:** the clump casts the expected shadow.
- **Multiple sources, compared cell by cell with CPU raytracing:** the volume-averaged ionized fraction agrees to 4 digits at every redshift; per cell the mean difference in :math:`x_\mathrm{HII}` is 0.011–0.018, mostly at the ionization fronts.
- ``pytest tests`` passes.

.. figure:: ../fig/benchmarks/cuda_nvidia/A_ifront.png
   :width: 80%

   I-front test: radius (left) and velocity (right) of the ionization front, numerical against analytical.

.. figure:: ../fig/benchmarks/cuda_nvidia/A_shadow.png
   :width: 90%

   Shadow test: ionized fraction (left) and photoionization rate (right) behind the dense clump (white contour).

B. Single GPU
-------------

B1. Grid size
^^^^^^^^^^^^^

.. figure:: ../fig/benchmarks/cuda_nvidia/B1_grid_size.png
   :width: 100%

   Time per raytracing call (left) and device memory (right) against the grid size, batch size 8.

- At fixed R the time grows only weakly with the grid: 10\ :sup:`4` sources at R = 15 take 0.52 s at :math:`N_\mathrm{mesh}` = 64 and 0.67 s at 512.
- With R covering the whole box it grows steeply: 100 sources take 0.10 s at :math:`N_\mathrm{mesh}` = 64, 5.8 s at 256, 43 s at 512 and 337 s at 1024.
- :math:`N_\mathrm{mesh}` = 1024 fits (94.5 GB at batch 8). Close to full memory some calls are slower: the typical time for 10\ :sup:`4` sources at R = 15 is 0.78 s, while the median plotted here (1.56 s) includes slow calls.

B2. Number of sources
^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../fig/benchmarks/cuda_nvidia/B2_num_sources.png
   :width: 100%

   Time per call (left) and throughput (right) against the number of sources.

- The time is proportional to the number of sources above about 10\ :sup:`3`.
- At :math:`N_\mathrm{mesh}` = 256 the throughput is 1.5×10\ :sup:`4` sources/s at R = 15 and 2.3×10\ :sup:`3` at R = 30 (batch 8).

B3. Raytracing radius
^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../fig/benchmarks/cuda_nvidia/B3_radius.png
   :width: 100%

   Time per call (left), and device memory measured and estimated with the formula of the :doc:`memory tutorial <../tutorials/memory>` (right), against the raytracing radius R. The dotted vertical lines mark R covering the box.

- The time grows roughly as :math:`R^3`. At :math:`N_\mathrm{mesh}` = 256 with 10\ :sup:`4` sources: 0.076 s at R = 5, 0.65 s at 15, 4.4 s at 30, 35 s at 60, 250 s at 120 and 563 s with R covering the box.
- The memory does not depend on R: :math:`(3 + \mathrm{batch}) \times N_\mathrm{mesh}^3 \times 8` bytes, 1.48 GB at :math:`N_\mathrm{mesh}` = 256. The formula of the memory tutorial overestimates it by 2–3×.

B4. Batch size
^^^^^^^^^^^^^^

.. figure:: ../fig/benchmarks/cuda_nvidia/B4_batch_size.png
   :width: 100%

   Throughput (left) and device memory (right) against ``source_batch_size``.

- The default batch size of 8 is far from optimal. At :math:`N_\mathrm{mesh}` = 256 with 10\ :sup:`4` sources at R = 30, a call takes 4.35 s at batch 8, 0.75 s at 64 and 0.37 s at 256: 12× the throughput, using 35 GB.
- With 100 sources the throughput saturates at batch 128.
- At :math:`N_\mathrm{mesh}` = 512 the largest batch that fits is 64 (72 GB), with 2.5× the throughput of batch 8.

B5. Host↔device transfers
^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../fig/benchmarks/cuda_nvidia/B5_transfer.png
   :width: 100%

   Time of a full call and of the grid copies alone (left), and the share of the copies in the call (right), against the grid size.

- The host → device copies reach about 400 GB/s over NVLink-C2C, and all copies of a call together about 200 GB/s: 2 ms per call at :math:`N_\mathrm{mesh}` = 256 and 15 ms at 512.
- They matter only for cheap calls: 69 % of the call for 100 sources at R = 15 and :math:`N_\mathrm{mesh}` = 512, at most 2 % with 10\ :sup:`4` sources.

C. Multi-GPU
------------

Each MPI rank uses one GPU, holds the whole grid and raytraces its share of the sources; the photoionization rates of all ranks are then summed with MPI Reduce + Bcast through host memory.

C1. Strong scaling
^^^^^^^^^^^^^^^^^^

.. figure:: ../fig/benchmarks/cuda_nvidia/C1_strong_scaling.png
   :width: 100%

   Time per step with the Reduce + Bcast time (left) and speedup (right) against the number of GPUs, at fixed total work. 8 and 16 GPUs span 2 and 4 nodes.

.. list-table:: Speedup
   :header-rows: 1

   * - Case
     - 4 GPUs
     - 8 GPUs
     - 16 GPUs
   * - :math:`N_\mathrm{mesh}` = 256, 10\ :sup:`4` sources, R = 30
     - 3.5
     - 5.9
     - 9.4
   * - :math:`N_\mathrm{mesh}` = 256, 10\ :sup:`5` sources, R = 15
     - 3.7
     - 6.6
     - 10.4
   * - :math:`N_\mathrm{mesh}` = 256, 10\ :sup:`4` sources, R = 15
     - 2.5
     - 3.0
     - 2.7
   * - :math:`N_\mathrm{mesh}` = 100, 10\ :sup:`4` sources, R = 15
     - 3.7
     - 6.9
     - 11.8

- The limit is the fixed cost of summing the :math:`N_\mathrm{mesh}^3` rate grids through host memory: 0.2 s at :math:`N_\mathrm{mesh}` = 256 on 16 GPUs (0.01 s at :math:`N_\mathrm{mesh}` = 100), which is most of the step in the third case.

C2. Weak scaling
^^^^^^^^^^^^^^^^

.. figure:: ../fig/benchmarks/cuda_nvidia/C2_weak_scaling.png
   :width: 100%

   Time per step (left) and efficiency (right) with the number of sources growing with the number of GPUs.

- On 16 GPUs the efficiency is 95–96 % when each GPU has seconds of raytracing per step, and 75 % for 10\ :sup:`4` sources per GPU at R = 15, where the Reduce + Bcast is a large part of a short step.

D. End-to-end time step
-----------------------

.. figure:: ../fig/benchmarks/cuda_nvidia/D_timestep.png
   :width: 100%

   Split of an ``evolve3D`` time step into GPU raytracing, CPU chemistry and other host work (left), and the time per step with the number of raytracing + chemistry iterations (right). The labels give :math:`N_\mathrm{mesh}`, the number of sources and R; a case shown twice was run with batch 8 and then 64. :math:`N_\mathrm{mesh}` = 512 was run with batch 64 only.

``evolve3D`` alternates GPU raytracing and the Fortran chemistry, which runs on one CPU core, until the ionized fraction converges. The test uses a 100 cMpc box at z = 9 with 10 Myr steps.

- The chemistry costs 0.05 s per iteration at :math:`N_\mathrm{mesh}` = 100, 0.7 s at 256 and 5.9 s at 512, growing as :math:`N_\mathrm{mesh}^3` and independent of the sources.
- With batch 8 the raytracing dominates for many sources. With batch 64 it is 5–7× faster, and the chemistry becomes 41–82 % of the step at :math:`N_\mathrm{mesh}` = 256 and about 80 % at 512.
- Threading the chemistry (72 Grace cores per GPU) or moving it to the GPU is therefore the next speed-up for production steps.

E. Roofline
-----------

.. figure:: ../fig/benchmarks/cuda_nvidia/E_roofline.png
   :width: 100%

   Roofline of the raytracing kernel (left) and its achieved fraction of the peak bandwidth and FP64 rate against the batch size (right), :math:`N_\mathrm{mesh}` = 256, 1000 sources. Measured with Nsight Compute; peaks from the data sheet (4.0 TB/s, 34 TFLOP/s FP64).

- Up to batch 64 the kernel is limited by parallelism, not by a roof: each launch has one block of 256 threads per source in the batch, and the GPU has 132 SMs, so at most 64 SMs have work. It reaches 7–17 % of the bandwidth at batch 64 and about 2 % of the FP64 peak.
- Batch 256 fills the GPU better and reaches 36–39 % of the bandwidth (1.5 TB/s) and 4.5 % of FP64. The kernel time for 1000 sources drops 110× from batch 1 to 256.
- Larger batches cost memory; more threads per source would raise the occupancy without that cost.
