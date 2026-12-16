.. image:: fig/logo.png
.. _pyc2ray:

pyC2Ray: A Flexible and GPU-Accelerated Radiative Transfer Framework for EoR
============================================================================

The **pyC2Ray** code is an updated version of the massively parallel ray-tracing and chemistry code, *C2Ray* (`Mellema, Iliev, Alvarez & Shapiro 2006 <https://ui.adsabs.harvard.edu/abs/2006NewA...11..374M/abstract>`_), which has been extensively used in reionization simulations and often requires millions of CPU-core hours on several thousand computing nodes in high-performance computing (HPC) environments.

The most time-consuming part of the code is calculating the hydrogen column density along the path of ionizing photons. With the **pyC2Ray** update, we introduce the *Accelerated Short-characteristics Octahedral RAytracing (ASORA)* method, a ray-tracing algorithm specifically designed to run on GPUs.  

The algorithm is written in *C++/CUDA* and wrapped in a *Python* interface, allowing for easy and customized use of the code without compromising computational efficiency. ASORA and the Python interface were first developed by `Patrick Hirling <https://github.com/phirling>`_ at EPFL, in a project supervised by Michele Bianco, and are described in `Hirling et al. (2024) <https://arxiv.org/abs/2311.01492>`_. The people who develop and maintain the code are listed on the :doc:`contributors` page. For the detailed code, see the `GitHub repository <https://github.com/cosmic-reionization/pyC2Ray>`_.


Reporting Issues and Contributing
=================================

If you encounter any bugs or unexpected behavior in the code, please feel free to open a GitHub `issue`_. The issue page is also the best place to ask for help or provide suggestions.

.. _issue: https://github.com/cosmic-reionization/pyC2Ray/issues


Citing pyC2Ray
==============

If you use ``pyc2ray`` in a publication, please cite `Hirling, Bianco, Giri, Iliev, Mellema & Kneib (2024)`_, and `Mellema, Iliev, Alvarez & Shapiro (2006)`_ for the C2Ray method.

.. _Hirling, Bianco, Giri, Iliev, Mellema & Kneib (2024): https://arxiv.org/abs/2311.01492
.. _Mellema, Iliev, Alvarez & Shapiro (2006): https://ui.adsabs.harvard.edu/abs/2006NewA...11..374M/abstract


Indices and Tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`


.. toctree::
   :hidden:
   :maxdepth: 2

   installation
   tutorials
   examples
   benchmarks
   modules
   contributors
   releasing
