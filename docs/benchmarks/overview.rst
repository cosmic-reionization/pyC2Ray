Overview
========

This page compares the two GPU architectures, point by point over the same tests. The detailed results for each build are in :doc:`cuda_nvidia`, :doc:`hip_nvidia` and :doc:`hip_amd`; the tests are described on the :doc:`Benchmarks <../benchmarks>` page.

.. list-table:: Systems
   :header-rows: 1
   :widths: 20 40 40

   * -
     - Arrhenius (NAISS)
     - Dardel-GPU (NAISS)
   * - GPU
     - NVIDIA GH200 Grace Hopper (H100 GPU, 96 GB HBM3)
     - AMD Instinct MI250X; each of its 2 GCDs is one device with 64 GB HBM2e
   * - GPUs per node
     - 4
     - 8 GCDs (4 MI250X)
   * - CPU
     - one 72-core NVIDIA Grace (Arm) per GPU, coupled by NVLink-C2C
     - one 64-core AMD EPYC 7A53 per node
   * - Builds tested
     - :doc:`native CUDA <cuda_nvidia>` (CUDA 13.0) and :doc:`HIP <hip_nvidia>` (HIP 7.2 headers over CUDA 13.0)
     - :doc:`HIP <hip_amd>` (ROCm 7.0.2)

Below, a "GPU" is one GH200 on Arrhenius and one MI250X GCD on Dardel, the device one MPI rank uses. Ratios are Dardel time / Arrhenius time for the same point, so a ratio above 1 means the GH200 is faster. On Arrhenius the HIP build produces bit-identical output and the same timings as native CUDA (:doc:`hip_nvidia`), so the comparison holds for either build.

Summary
-------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * -
     - Result
   * - Speed per GPU, default batch size 8
     - GH200 1.4–2.0× faster (median per test); the two are equal at :math:`N_\mathrm{mesh}` = 100
   * - Optimal ``source_batch_size``
     - **64** on an MI250X GCD, **128–256** on a GH200
   * - Speed per GPU, each at its optimal batch size
     - GH200 3.2–6.8× faster
   * - Speed per node
     - about equal at batch size 8 when the raytracing dominates; at the optimal batch size an Arrhenius node does 1.6–3.4× the raytracing of a Dardel node
   * - Largest grid per GPU
     - :math:`N_\mathrm{mesh}` = 512 on a GCD, 1024 on a GH200
   * - Host↔device copies
     - 8× faster on the GH200 (up to 416 GB/s, against 25 GB/s)
   * - CPU chemistry (one core)
     - 1.65× faster on Grace, but the dominant part of a time step on both systems at the optimal batch size

Recommended settings
--------------------

- **Set** ``source_batch_size`` **explicitly; the default of 8 leaves most of the GPU idle.** Use 64 on an MI250X GCD and 256 on a GH200 (64 at :math:`N_\mathrm{mesh}` = 512, where memory limits it).
- **Device memory** is :math:`(3 + \mathrm{batch}) \times N_\mathrm{mesh}^3 \times 8` bytes on both systems, independent of the radius and the number of sources: 1.5 GB at :math:`N_\mathrm{mesh}` = 256 and 12 GB at 512 with batch 8, 9 GB and 72 GB with batch 64. Every MPI rank holds the whole grid, so this is also the limit with several GPUs. (The estimate in the :doc:`memory tutorial <../tutorials/memory>` is 2–3× higher.)
- **Spread the sources over more GPUs only while each GPU still has about a second or more of raytracing per call.** The rates of all ranks are summed through host memory (MPI Reduce + Bcast), which costs 0.06–0.4 s per step at :math:`N_\mathrm{mesh}` = 256 and limits short steps.
- **At large grids the single-core CPU chemistry, not the GPU, limits the time step** (1.2 s per iteration on an EPYC core and 0.7 s on a Grace core at :math:`N_\mathrm{mesh}` = 256, growing as :math:`N_\mathrm{mesh}^3`).

Speed per GPU
-------------

.. figure:: ../fig/benchmarks/overview/per_gpu.png
   :width: 100%

   Left: Dardel / Arrhenius time ratio of every point of B1–B3 and B5 against the time of the call on the GH200. Right: time per call against the raytracing radius at :math:`N_\mathrm{mesh}` = 256 (B3).

- The GH200 gains most on short calls: below about 10 ms per call on grids of :math:`N_\mathrm{mesh}` ≥ 256 it is 2.5–6.6× faster, because the per-call grid copies are 5–8× faster (see `Host↔device transfers`_).
- For calls of a second or more the ratio is 1.0–2.7 and grows with the grid size. At :math:`N_\mathrm{mesh}` = 256, 10\ :sup:`6` sources at R = 30 take 742 s on a GCD and 437 s on a GH200; at :math:`N_\mathrm{mesh}` = 100 the two are equal.
- At fixed work the GCD slows down with the grid size (1.5× from :math:`N_\mathrm{mesh}` = 100 to 256 for 10\ :sup:`4` sources at R = 15) and the GH200 hardly does (8 %); the larger L2 cache of the H100 is a likely reason.

Optimal batch size
------------------

.. figure:: ../fig/benchmarks/overview/batch_size.png
   :width: 100%

   B4: throughput (left) and device memory (right) against ``source_batch_size``. Colours are the systems, line styles the cases.

- Each batch is one kernel launch with one thread block per source. On a GCD the throughput stops growing at batch 64 (4.5× batch 8 at :math:`N_\mathrm{mesh}` = 256); on a GH200 it grows up to 128–256 (11.7× batch 8).
- At the optimal batch size of each, the GH200 is 3.2–6.8× faster per GPU (4.5× at :math:`N_\mathrm{mesh}` = 256), against 1.1–4× at batch 8.
- The memory per case is the same on both systems; at :math:`N_\mathrm{mesh}` = 512 a GCD fits batch 32 and a GH200 batch 64.

Host↔device transfers
---------------------

.. figure:: ../fig/benchmarks/overview/transfers.png
   :width: 100%

   B5: effective bandwidth of the grid copies made in each raytracing call (left), and their share of the call (right).

- Every raytracing call copies the grids to the GPU and the rates back. On Dardel this runs at 25 GB/s; on the GH200 the host → device copy reaches 416 GB/s over NVLink-C2C.
- At :math:`N_\mathrm{mesh}` = 512 the copies take 125 ms per call on Dardel and 15 ms on Arrhenius: 90 % and 69 % of a call with 100 sources, but only 9 % and 2 % with 10\ :sup:`4` sources.

End-to-end time step
--------------------

.. figure:: ../fig/benchmarks/overview/chemistry.png
   :width: 100%

   D: share of a raytracing + chemistry iteration of ``evolve3D`` (left; the labels give :math:`N_\mathrm{mesh}`, the number of sources, R and the batch size), and the chemistry time per iteration (right).

- The chemistry runs on one CPU core and grows as :math:`N_\mathrm{mesh}^3`: 1.2 s per iteration at :math:`N_\mathrm{mesh}` = 256 and 10 s at 512 on an EPYC 7A53 core, 0.7 s and 5.9 s on a Grace core.
- Both the GPU and the CPU core are faster on Arrhenius, so the split is similar: at :math:`N_\mathrm{mesh}` = 256 with batch 64 the chemistry is 33–80 % of an iteration on Dardel and 41–82 % on Arrhenius.

Multi-GPU and per node
----------------------

.. figure:: ../fig/benchmarks/overview/multi_gpu.png
   :width: 100%

   C1 strong scaling (left; thin dotted: MPI Reduce + Bcast of the rates) and C2 weak-scaling efficiency (right), against the number of GPUs. A Dardel node has 8 GCDs, an Arrhenius node 4 GH200.

- With batch 8 and one full node each, the two nodes are about equally fast when the raytracing dominates (1.27 s and 1.25 s per step for 10\ :sup:`4` sources at R = 30, :math:`N_\mathrm{mesh}` = 256).
- When the summation of the rates dominates, an Arrhenius node is up to 2× faster: each Reduce + Bcast is about 1.9× slower on Dardel, which also runs twice as many ranks per node.
- Weak scaling up to 16 GPUs is ≥ 95 % efficient on both systems when the raytracing dominates.
- At the optimal batch size, an Arrhenius node does 1.6–3.4× the raytracing of a Dardel node. This estimate is the single-GPU throughput (B4) times the GPUs per node, since the scaling tests ran at batch 8.

Fraction of peak
----------------

.. figure:: ../fig/benchmarks/overview/roofline.png
   :width: 100%

   E: achieved memory bandwidth (left) and FP64 rate (right) of the raytracing kernel as a fraction of the data-sheet peak (1.64 TB/s and 23.9 TFLOP/s per GCD; 4.0 TB/s and 34 TFLOP/s per GH200), :math:`N_\mathrm{mesh}` = 256, 1000 sources.

- Up to batch 64 the kernel is far from both limits on both GPUs (at most 21 % of the bandwidth, about 2 % of the FP64 peak): it is limited by the number of sources processed at once.
- At batch 256 the GH200 reaches 36–39 % of its bandwidth (1.5 TB/s), while a GCD stays at 23 % and gains nothing beyond batch 64; there the GH200 kernel is 4.5× faster.
