Benchmarks
==========

These pages report how fast the GPU raytracing of ``pyc2ray`` (ASORA) runs, how much memory it needs and how it scales, on NVIDIA and AMD GPUs and with each way of building it. They are meant to help choose a system, a GPU count and the run parameters, in particular ``source_batch_size``, for production simulations.

The results are for **pyC2Ray 1.0.0**. The HIP runs on NVIDIA used exactly the code of 1.0.0; the HIP runs on AMD used the commit before the last code change for 1.0.0, which leaves the AMD build unchanged; the native CUDA runs are a reference from before the HIP port. The *Code* row on each page gives the details.

The same benchmark suite was run with three builds:

.. list-table::
   :header-rows: 1
   :widths: 22 28 50

   * - Build
     - System
     - GPU
   * - :doc:`CUDA on NVIDIA <benchmarks/cuda_nvidia>`
     - Arrhenius (NAISS)
     - NVIDIA GH200 Grace Hopper, 4 per node
   * - :doc:`HIP on NVIDIA <benchmarks/hip_nvidia>`
     - Arrhenius (NAISS)
     - NVIDIA GH200 Grace Hopper, 4 per node
   * - :doc:`HIP on AMD <benchmarks/hip_amd>`
     - Dardel-GPU (NAISS)
     - AMD Instinct MI250X, 8 GCDs per node

The :doc:`Overview <benchmarks/overview>` compares the two architectures and gives the recommended settings; the other pages show every test for one build.

Tests
-----

All tests use a synthetic problem (uniform density, randomly placed point sources), so that the raytracing is measured without I/O. Unless stated otherwise, ``source_batch_size`` is 8, the default.

.. list-table::
   :header-rows: 1
   :widths: 8 92

   * - Test
     - What is measured
   * - **A**
     - Correctness: the I-front, shadow and multi-source tests of the :doc:`examples <examples>`, compared with the analytical solution and with CPU raytracing, and ``pytest tests``.
   * - **B1**
     - Grid size: time and device memory against :math:`N_\mathrm{mesh}` (64–1024), for raytracing radii R = 15, 30 cells and R covering the whole box.
   * - **B2**
     - Number of sources: time and throughput (sources per second) for 1–10\ :sup:`6` sources.
   * - **B3**
     - Raytracing radius: time against R, from 5 cells to the whole box.
   * - **B4**
     - ``source_batch_size``: throughput and memory for batch sizes 1–256.
   * - **B5**
     - Host↔device transfers: time spent copying the grids to and from the GPU in each call.
   * - **C1, C2**
     - Strong and weak scaling over 1–16 GPUs with MPI (one GPU per rank).
   * - **D**
     - End-to-end time step (``evolve3D``): GPU raytracing against the CPU chemistry.
   * - **E**
     - Roofline: achieved memory bandwidth and FP64 rate of the raytracing kernel, from the GPU profilers.

The benchmark scripts, the Slurm job scripts, the raw results (JSON, one record per point, with the system, GPU, build and pyC2Ray commit) and the notebooks that make these figures are in `examples/benchmarks <https://github.com/cosmic-reionization/pyC2Ray/tree/benchmarks-v1.0.0/examples/benchmarks>`_ at the tag ``benchmarks-v1.0.0`` (``benchmark`` branch).

.. toctree::
   :maxdepth: 2
   :caption: Results:

   benchmarks/overview
   benchmarks/cuda_nvidia
   benchmarks/hip_nvidia
   benchmarks/hip_amd
