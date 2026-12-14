HIP on AMD
==========

.. list-table::
   :widths: 25 75

   * - System
     - Dardel-GPU (PDC, NAISS): 4 AMD Instinct MI250X per node, each with 2 GCDs (``gfx90a``) of 64 GB HBM2e, so 8 GPU devices per node; one 64-core AMD EPYC 7A53 CPU per node; Slingshot-11 interconnect
   * - Build
     - HIP with ROCm 7.0.2: ``hipcc`` with the ``hipnative.ini`` native file and ``gpu-architecture=gfx90a`` (see *AMD GPUs (HIP)* in the `README <https://github.com/cosmic-reionization/pyC2Ray#amd-gpus-hip>`_)
   * - Code
     - pyC2Ray `1.0.0 <https://github.com/cosmic-reionization/pyC2Ray/releases/tag/v1.0.0>`_. The runs used commit ``b3f28de``, before PR `#53 <https://github.com/cosmic-reionization/pyC2Ray/pull/53>`_. That PR leaves the AMD build unchanged (the preprocessed ASORA sources are byte-identical) and only changes how the number of GPUs is detected
   * - A GPU
     - one GCD, the device an MPI rank sees; one MPI rank per GCD

The tests are described on the :doc:`Benchmarks <../benchmarks>` page, and the :doc:`overview` compares these results with the NVIDIA GPUs.

A. Correctness
--------------

All checks pass:

- **I-front:** the ionization front follows the analytical solution.
- **Shadow:** the clump casts the expected shadow.
- **Multiple sources, compared cell by cell with CPU raytracing:** the volume-averaged ionized fraction agrees to 4 digits at every redshift; per cell the mean difference in :math:`x_\mathrm{HII}` is 0.011–0.018, mostly at the ionization fronts.
- ``pytest tests`` passes.

.. figure:: ../fig/benchmarks/hip_amd/A_ifront.png
   :width: 80%

   I-front test: radius (left) and velocity (right) of the ionization front, numerical against analytical.

.. figure:: ../fig/benchmarks/hip_amd/A_shadow.png
   :width: 90%

   Shadow test: ionized fraction (left) and photoionization rate (right) behind the dense clump (white contour).

B. Single GPU
-------------

B1. Grid size
^^^^^^^^^^^^^

.. figure:: ../fig/benchmarks/hip_amd/B1_grid_size.png
   :width: 100%

   Time per raytracing call (left) and device memory (right) against the grid size, batch size 8.

- At fixed R the time grows only weakly with the grid: 10\ :sup:`4` sources at R = 15 take 0.72 s at :math:`N_\mathrm{mesh}` = 64 and 1.40 s at 512.
- With R covering the whole box it grows steeply: 100 sources take 0.13 s at :math:`N_\mathrm{mesh}` = 64 and 106 s at 512.
- :math:`N_\mathrm{mesh}` = 1024 does not fit in a GCD: it needs 94.5 GB at batch 8.

B2. Number of sources
^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../fig/benchmarks/hip_amd/B2_num_sources.png
   :width: 100%

   Time per call (left) and throughput (right) against the number of sources.

- The time is proportional to the number of sources above about 10\ :sup:`3`.
- At :math:`N_\mathrm{mesh}` = 256 the throughput is 1.15×10\ :sup:`4` sources/s at R = 15 and 1.35×10\ :sup:`3` at R = 30 (batch 8); 1.7×10\ :sup:`4` at :math:`N_\mathrm{mesh}` = 100, R = 15.

B3. Raytracing radius
^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../fig/benchmarks/hip_amd/B3_radius.png
   :width: 100%

   Time per call (left), and device memory measured and estimated with the formula of the :doc:`memory tutorial <../tutorials/memory>` (right), against the raytracing radius R. The dotted vertical lines mark R covering the box.

- The time grows roughly as :math:`R^3`. At :math:`N_\mathrm{mesh}` = 256 with 10\ :sup:`4` sources: 0.095 s at R = 5, 0.86 s at 15, 7.4 s at 30, 71 s at 60, 524 s at 120 and 1070 s with R covering the box.
- The memory does not depend on R: :math:`(3 + \mathrm{batch}) \times N_\mathrm{mesh}^3 \times 8` bytes, 1.48 GB at :math:`N_\mathrm{mesh}` = 256. The formula of the memory tutorial overestimates it by 2–3×.

B4. Batch size
^^^^^^^^^^^^^^

.. figure:: ../fig/benchmarks/hip_amd/B4_batch_size.png
   :width: 100%

   Throughput (left) and device memory (right) against ``source_batch_size``.

- The default batch size of 8 is far from optimal. At :math:`N_\mathrm{mesh}` = 256 with 10\ :sup:`4` sources at R = 30, a call takes 7.5 s at batch 8 and 1.7 s at batch 64 (4.5× the throughput, 9 GB); larger batches give no further gain.
- At :math:`N_\mathrm{mesh}` = 512 the largest batch that fits is 32 (37.6 GB), with 1.5× the throughput of batch 8.

B5. Host↔device transfers
^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../fig/benchmarks/hip_amd/B5_transfer.png
   :width: 100%

   Time of a full call and of the grid copies alone (left), and the share of the copies in the call (right), against the grid size.

- Each call copies the grids at about 25 GB/s: 16 ms per call at :math:`N_\mathrm{mesh}` = 256 and 125 ms at 512.
- With few sources this dominates: 90 % of the call for 100 sources at R = 15 and :math:`N_\mathrm{mesh}` = 512. With 10\ :sup:`4` sources it is 9 % or less.

C. Multi-GPU
------------

Each MPI rank uses one GCD, holds the whole grid and raytraces its share of the sources; the photoionization rates of all ranks are then summed with MPI Reduce + Bcast through host memory.

C1. Strong scaling
^^^^^^^^^^^^^^^^^^

.. figure:: ../fig/benchmarks/hip_amd/C1_strong_scaling.png
   :width: 100%

   Time per step with the Reduce + Bcast time (left) and speedup (right) against the number of GCDs, at fixed total work. 16 GCDs span 2 nodes.

.. list-table:: Speedup
   :header-rows: 1

   * - Case
     - 4 GCDs
     - 8 GCDs
     - 16 GCDs
   * - :math:`N_\mathrm{mesh}` = 256, 10\ :sup:`4` sources, R = 30
     - 3.5
     - 5.9
     - 8.3
   * - :math:`N_\mathrm{mesh}` = 256, 10\ :sup:`5` sources, R = 15
     - 3.6
     - 6.1
     - 9.1
   * - :math:`N_\mathrm{mesh}` = 256, 10\ :sup:`4` sources, R = 15
     - 1.9
     - 2.0
     - 1.9
   * - :math:`N_\mathrm{mesh}` = 100, 10\ :sup:`4` sources, R = 15
     - 3.6
     - 6.3
     - 9.3

- The limit is the fixed cost of summing the :math:`N_\mathrm{mesh}^3` rate grids through host memory: 0.15 s on 2 GCDs and 0.4 s on 16 at :math:`N_\mathrm{mesh}` = 256 (0.03 s at :math:`N_\mathrm{mesh}` = 100). In the third case the raytracing itself takes only 0.09 s on 16 GCDs.

C2. Weak scaling
^^^^^^^^^^^^^^^^

.. figure:: ../fig/benchmarks/hip_amd/C2_weak_scaling.png
   :width: 100%

   Time per step (left) and efficiency (right) with the number of sources growing with the number of GCDs.

- On 16 GCDs the efficiency is 95–96 % when each GCD has seconds of raytracing per step, and 69 % for 10\ :sup:`4` sources per GCD at R = 15, where the Reduce + Bcast is a large part of a short step.

D. End-to-end time step
-----------------------

.. figure:: ../fig/benchmarks/hip_amd/D_timestep.png
   :width: 100%

   Split of an ``evolve3D`` time step into GPU raytracing, CPU chemistry and other host work (left), and the time per step with the number of raytracing + chemistry iterations (right). The labels give :math:`N_\mathrm{mesh}`, the number of sources and R; a case shown twice was run with batch 8 and then 64 (32 at :math:`N_\mathrm{mesh}` = 512).

``evolve3D`` alternates GPU raytracing and the Fortran chemistry, which runs on one CPU core, until the ionized fraction converges. The test uses a 100 cMpc box at z = 9 with 10 Myr steps.

- The chemistry costs 0.07 s per iteration at :math:`N_\mathrm{mesh}` = 100, 1.2 s at 256 and 10 s at 512, growing as :math:`N_\mathrm{mesh}^3` and independent of the sources. It is the larger part of the step up to about 10\ :sup:`4` sources at R = 15 with batch 8.
- With batch 64 the raytracing is 3.6–4× faster for 10\ :sup:`4` sources or more, and the chemistry becomes 33–80 % of the step at :math:`N_\mathrm{mesh}` = 256. At 512 it is 71–76 % already with batch 8 or 32.
- The other host work in ``evolve3D`` (array copies, convergence sums) adds about 0.25 s per iteration at :math:`N_\mathrm{mesh}` = 256.
- Threading the chemistry (63 of the 64 cores of a node are idle during it) or moving it to the GPU would cut the step time more than any further raytracing optimization.

E. Roofline
-----------

.. figure:: ../fig/benchmarks/hip_amd/E_roofline.png
   :width: 100%

   Roofline of the raytracing kernel (left) and its achieved fraction of the peak bandwidth and FP64 rate against the batch size (right), :math:`N_\mathrm{mesh}` = 256, 1000 sources. Measured with ``rocprofv3``; peaks from the data sheet (1.64 TB/s, 23.9 TFLOP/s FP64 per GCD). The FP64 count assumes all 64 lanes active, so the FP64 rate is an upper bound.

- At batch 8 the kernel reaches only 2–4 % of the bandwidth and 0.5 % of the FP64 peak: it is limited by parallelism, with one block of 256 threads per source in the batch, so only 8 of the 110 compute units have work.
- Batch 64 is 4–9× faster than batch 8, and larger batches give no further gain. There the kernel reaches 18–23 % of the bandwidth at 1.2–1.5 FLOP/byte, on the bandwidth side of the roofline; the rest is lost to scattered memory access in the full-grid column-density buffer of each batch slot.
- A more compact column-density buffer (around each source instead of a full grid per batch slot) would improve the memory access and also cut the memory use.
