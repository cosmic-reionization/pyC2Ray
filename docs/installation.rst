Installation
============

``pyc2ray`` is installed with ``pip``. It is distributed as source code, so ``pip`` compiles it on your machine: the chemistry solver of ``C2Ray`` (Fortran) and, if a GPU compiler is found, the GPU raytracing library ASORA (CUDA or HIP).

Requirements
------------

- Python ``>=3.9``
- A C++ compiler that supports C++20 and a Fortran compiler, e.g. ``gcc`` and ``gfortran`` ``>=12``
- An MPI library with its development files (``mpicc``), needed to build ``mpi4py``
- For NVIDIA GPUs: the CUDA toolkit with ``nvcc``, version ``>=12``
- For AMD GPUs: ROCm with ``hipcc``

On an HPC system, load the modules that provide these before installing. Python dependencies such as ``numpy``, ``astropy`` and ``tools21cm`` are installed by ``pip``. We recommend a dedicated virtual environment:

.. code-block:: bash

        python3 -m venv pyc2ray-env
        source pyc2ray-env/bin/activate

*Remark:* without a GPU compiler, ``pyc2ray`` is built without ASORA and uses the CPU raytracing. The CPU version is meant for small test cases and tutorials, with at most a few hundred sources; we strongly recommend **not** using it for large cosmological simulations.

Install from PyPI
-----------------

.. code-block:: bash

        pip install pyc2ray

To build ASORA for NVIDIA GPUs, ``nvcc`` must be found during the installation. The GPU architecture is detected with ``nvidia-smi`` on the machine where you install; if that machine has no GPU (e.g. a login node), set it explicitly, otherwise it defaults to compute capability 6.0. For example, for the NVIDIA H100 or GH200 (compute capability 9.0):

.. code-block:: bash

        pip install pyc2ray -Csetup-args=-Dgpu-architecture=90

To use a different host compiler for ``nvcc`` than the default one:

.. code-block:: bash

        pip install pyc2ray -Csetup-args="-Dcuda_ccbindir=my-other-compiler"

``pip`` caches the package it has built. To rebuild with other options or after loading other modules, add ``--no-cache-dir --force-reinstall``.

Install from source
-------------------

To install the latest development version, or to build ASORA with HIP (see below), install from a clone of the repository. The same build options as above apply:

.. code-block:: bash

        git clone https://github.com/cosmic-reionization/pyC2Ray.git
        cd pyC2Ray/
        pip install .

AMD GPUs (HIP)
^^^^^^^^^^^^^^

ASORA has a single source for CUDA and HIP. To build it with ``hipcc`` instead of ``nvcc``, use the ``hipnative.ini`` native file from the repository. The GPU architecture is detected on the build machine; if it has no GPU, set it explicitly, for example for the AMD MI250X:

.. code-block:: bash

        pip install . -Csetup-args=--native-file=$PWD/hipnative.ini -Csetup-args=-Dgpu-architecture=gfx90a

NVIDIA GPUs with HIP
^^^^^^^^^^^^^^^^^^^^

ASORA can also be built with HIP on NVIDIA GPUs, where ``hipcc`` calls ``nvcc``. This needs a HIP installation for the NVIDIA platform (``hipcc`` and the headers of the HIP and ``hipother`` repositories); with CUDA 13, use HIP 7.2 or later. Use the ``hipnative_nvidia.ini`` native file, for example for the NVIDIA H100:

.. code-block:: bash

        export HIP_PLATFORM=nvidia
        pip install . -Csetup-args=--native-file=$PWD/hipnative_nvidia.ini -Csetup-args=-Dgpu-architecture=90

The :doc:`benchmarks <benchmarks>` show that this build gives the same results at the same speed as the ``nvcc`` build.

Check the installation
----------------------

Check that ``pyc2ray`` imports and whether ASORA was built:

.. code-block:: bash

        python -c "import pyc2ray; from pyc2ray.load_extensions import load_asora; print('ASORA (GPU raytracing) built:', load_asora() is not None)"

To run the test suite, install ``pytest`` and run it from the repository (or from the unpacked source package):

.. code-block:: bash

        pip install pytest pytest-benchmark
        pytest tests

The ASORA tests are skipped if ASORA was not built; on a GPU node, all tests should pass.

Uninstall
---------

.. code-block:: bash

        pip uninstall pyc2ray
