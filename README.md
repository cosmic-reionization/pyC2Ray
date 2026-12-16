<div align="left">
    <a name="logo"><img src="https://raw.githubusercontent.com/cosmic-reionization/pyC2Ray/main/docs/fig/banner.jpg" width="800"></img></a>
</div>

# pyC2Ray: A flexible and GPU-accelerated radiative transfer framework
`pyc2ray` is the updated version of [C2Ray](https://github.com/garrelt/C2-Ray3Dm/tree/factorization) [(G. Mellema, I.T. Iliev, A. Alvarez & P.R. Shapiro, 2006)](https://ui.adsabs.harvard.edu/abs/2006NewA...11..374M/abstract), an astrophysical radiative transfer code widely used to simulate the Epoch of Reionization (EoR). `pyc2ray` features a new raytracing method developed for GPUs, named <b>A</b>ccelerated <b>S</b>hort-characteristics <b>O</b>ctahedral <b>RA</b>ytracing (<b>ASORA</b>). `pyc2ray` has a modern python interface that allows easy and customizable use of the code without compromising computational efficiency. ASORA and the Python interface were first developed by [Patrick Hirling](https://github.com/phirling) at EPFL, in a project supervised by Michele Bianco ([original version](https://github.com/phirling/pyc2ray)). A full description of the update and new raytracing method can be found at [Hirling, Bianco, Giri, Iliev, Mellema & Kneib (2024)](https://arxiv.org/abs/2311.01492). The people who develop and maintain the code are listed on the [Contributors](https://pyc2ray.readthedocs.io/en/latest/contributors.html) page.

The core features of `C2Ray`, written in Fortran90, are wrapped using `f2py` as a Python extension module, while the new raytracing library, _ASORA_, is implemented in C++ using CUDA, and can also be built with HIP for AMD GPUs. Both are native Python C extensions and can be directly accessed from any Python script.

Visit the [ReadTheDocs](https://pyc2ray.readthedocs.io) of `pyc2ray` for the complete documentation, tutorials, installation instructions, and more.

## Installation

**Requirements**:
- C++ compiler that supports the c++20 standard, e.g. gcc >= 12.0
- Fortran compiler, e.g. gfortran >= 12.0
- MPI library with development files (`mpicc`), for `mpi4py`
- For NVIDIA GPUs: CUDA toolkit with `nvcc` compiler, at least version 12.0
- For AMD GPUs: ROCm with the `hipcc` compiler

`pyc2ray` is on [PyPI](https://pypi.org/project/pyc2ray/) as source code, which `pip` compiles on your machine. In your environment simply run

```bash
pip install pyc2ray
```

ASORA is built for NVIDIA GPUs if `nvcc` is found. The GPU architecture is detected with `nvidia-smi`; on a machine without a GPU (e.g. a login node), set it explicitly, for example for the NVIDIA H100 or GH200:

```bash
pip install pyc2ray -Csetup-args=-Dgpu-architecture=90
```

To specify a different host compiler for `nvcc` than the default one, you can run

```bash
pip install pyc2ray -Csetup-args="-Dcuda_ccbindir=my-other-compiler"
```

To install from source instead, for the latest development version or to build with HIP (below), clone the repository and run `pip install .` in it, with the same options.

### AMD GPUs (HIP)

ASORA is a single source for CUDA and HIP. To build it with `hipcc` instead of `nvcc`, use the `hipnative.ini` native file:

```bash
pip install . -Csetup-args=--native-file=$PWD/hipnative.ini
```

The GPU architecture is detected on the build machine; if it has no GPU (e.g. a login node), set it explicitly, for example for the AMD MI250X:

```bash
pip install . -Csetup-args=--native-file=$PWD/hipnative.ini -Csetup-args=-Dgpu-architecture=gfx90a
```

### NVIDIA GPUs with HIP

ASORA can also be built with HIP on NVIDIA GPUs, where `hipcc` calls `nvcc`. This needs a HIP installation for the NVIDIA platform (`hipcc` and the headers of the HIP and `hipother` repositories); with CUDA 13, use HIP 7.2 or later. Use the `hipnative_nvidia.ini` native file, for example for the NVIDIA H100 (compute capability 9.0):

```bash
export HIP_PLATFORM=nvidia
pip install . -Csetup-args=--native-file=$PWD/hipnative_nvidia.ini -Csetup-args=-Dgpu-architecture=90
```

Please see our [documentation](https://pyc2ray.readthedocs.io/en/latest/installation.html) for step-by-step instructions on how to install `pyc2ray`.

A few example scripts summarizing the installation steps can be found in the repository [`/install_script/`](https://github.com/cosmic-reionization/pyC2Ray/tree/main/install_scripts).

<!--
Additionally, once built, `pyc2ray` requires the `astropy` and `tools21cm` python packages to work. A few example scripts, that summarize the installation steps shown here below, are given in the repository `/install_script/`.

### 1. Build Fortran extension module (C2Ray)

The tool to build the module is `f2py`, provided by the `numpy` package. The build requires version 1.24.4 or higher, to check run `f2py` without any options. If the version is too old or the command doesn't exist, install the latest numpy version in your current virtual environment. To build the extension module, run
```
cd src/c2ray/
make
cp libc2ray.*.so ../../pyc2ray/lib
```
The last command line moves the resulting shared library file `libc2ray.*.so` to the previously created `/pyc2ray/lib/` directory.
### 2. Build CUDA extension module (Asora)
```
cd ../asora/
```
Edit the Makefile and add the correct include paths of your `python` (line 3, `PYTHONINC`) and `numpy` library (line 4, `NUMPYINC`). To find the correct python include path (line 3), you can run from your terminal
```
python -c "import sysconfig; print(sysconfig.get_path(name='include'))"
```
and to find the correct numpy include path (line 4), run
```
python -c "import numpy as np; print(np.get_include())"
```
Then, build the extension module by running `make`, and again move the file `libasora.so` to `/pyc2ray/lib/`.
```
make
cp libasora.so ../../pyc2ray/lib
```
Finally, you can add `pyc2ray` path to your `PYTHONPATH`.
```
cd ../..
PYC2RAY_PATH=$(pwd)
export PYTHONPATH="$PYC2RAY_PATH:$PYTHONPATH"
```
### 3. Test the Install
You can quickly double-check with the command line:
```
python -c "import pyc2ray as pc2r"
```
If the build was successful it should not give any error message. Moreover, you can use of the test script in `/test/unit_tests_hackathon/1_single_source` and run
```
mkdir results
python run_example.py --gpu
```
This performs a RT simulation with a single source in a uniform volume, and checks for errors.

## Reproduce tests from the paper
The four tests performed in the paper are located in `paper_tests`, along with the script used to perform the raytracing benchmark. Each directory contains a Jupyter notebook with basic instructions to reproduce the plots shown in the paper. Note that for some of these tests, a reference output from the original C2Ray code is used for comparison. In these cases, you have the choice to either run C2Ray yourself by making the appropriate adjustments in the source code, or download the binary output directly, which is currently hosted [here](https://drive.proton.me/urls/0W5XJ6WXXC#QWHTxmY9qQ99).

### Note on raytracing benchmark
The raytracing benchmark (Figure 8 in the paper) might be an especially useful test to reproduce on your system. 
<div align="left">
   <a name="scaling"><img src="https://raw.githubusercontent.com/cosmic-reionization/pyC2Ray/main/docs/fig/scaling.jpg" width="800" height="auto"></img></a>
</div>

The relevant script is located at `paper_tests/raytracing_benchmark/run_test.py`. This script is quite general, and allows you to measure the runtime of the GPU raytracing function for a varying number of sources, batch sizes and raytracing radii. The steps to reproduce exactly the test shown in the paper are outlined in the Jupyter Notebooks in `paper_tests/raytracing_benchmark/`. 

## Usage
A `pyc2ray` simulation is set up by creating an instance of a subclass of `C2Ray`. A few examples are provided, but in principle the idea is to create a new subclass and tailor it for the specific requirements of the simulation you wish to perform. The core functions (e.g. time evolution, raytracing, chemistry) are defined in the `C2Ray` base class, while auxilary methods specific to your use case are free to be overloaded as you wish.
-->

## TODO list
Here we list a series of numerical and astrophysical implementations we would like to include in future version of `pyc2ray`.
- Helium ionization, HeII and HeIII
- Sources radiative feedback
- Sources X-ray heating
- GPU implementation of the chemistry solver
- multi-frequency UV radiation

## CONTRIBUTING

If you find any bugs or unexpected behavior in the code, please feel free to open a [Github issue](https://github.com/cosmic-reionization/pyC2Ray/issues).
The issue page is also good if you seek help or have suggestions for us.

### Submitting changes to the code

Please follow these instructions to ensure a smooth integration, at least until a CI system is put into place:

0. **Only the first time**, install `pre-commit` in your enviornment and the pre-commit hooks with `pre-commit install`.
1. Create a new branch off the main trunk and make your modifications there.
2. Commit your changes and fix any issue highlighted by the pre-commit hooks; code format is automatically fixed.
3. Push your branch to the remote repository.
4. Open a Pull Request on GitHub to the main branch.
5. It is strongly suggested to squash all the commits into one.
6. In the PR's description on GitHub, specify blocking dependencies with the message "Depends on #..." and close issues with "Closes #...".
7. Ask the code to be reviewed before merging.

### Releasing

Publishing a GitHub release also publishes the same version on [PyPI](https://pypi.org/project/pyc2ray/): the workflow `.github/workflows/publish.yml` does it with trusted publishing, without a token.

1. **Set the new version in a PR.** Choose the number (z for bug fixes, y for new features, x for breaking changes) and edit the version line in `meson.build`, the only place it is set:
   ```
   version: '1.0.1',
   ```
   Merge the PR into `main`.
2. **Publish a GitHub release on `main`**, with the tag `v` plus the version. Either on GitHub (*Releases → Draft a new release*, tag `v1.0.1`, target `main`, notes, *Publish release*), or:
   ```bash
   gh release create v1.0.1 --target main --title "pyC2Ray 1.0.1" --notes "..."
   ```
   A draft release doesn't start the workflow; it starts when the release is published.
3. **The workflow does the rest**, in about a minute (*Actions → Publish to PyPI*): it checks that the tag matches the version in `meson.build`, builds the source distribution, attaches it to the GitHub release and uploads it to PyPI. Then check https://pypi.org/project/pyc2ray/.

If something goes wrong:
- **Tag and version don't match:** the workflow stops before uploading anything. Delete the release and its tag, fix the version or the tag, and publish again.
- **Another failure before the PyPI upload:** fix it, then rerun by hand (*Actions → Publish to PyPI → Run workflow*, with the tag). Move the tag first only if the fix changed files.
- **A version already on PyPI can't be replaced,** not even after deleting it there. Any further fix needs a new version.

## Contributors

The people who develop and maintain `pyc2ray`. This list follows the [all-contributors](https://allcontributors.org) specification ([emoji key](https://allcontributors.org/docs/en/emoji-key)); it is generated from `.all-contributorsrc`.

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="25%"><a href="https://www.chosun.ac.kr/kjahn"><img src="https://avatars.githubusercontent.com/u/25333098?s=100" width="100px;" alt="Kyungjin Ahn"/><br /><sub><b>Kyungjin Ahn</b></sub></a><br /><a href="#ideas-KJ-Ahn" title="Ideas, Planning, & Feedback">🤔</a></td>
      <td align="center" valign="top" width="25%"><a href="https://github.com/david-attard"><img src="https://avatars.githubusercontent.com/u/44621600?s=100" width="100px;" alt="David Attard"/><br /><sub><b>David Attard</b></sub></a><br /><a href="https://github.com/cosmic-reionization/pyC2Ray/commits?author=david-attard" title="Code">💻</a> <a href="https://github.com/cosmic-reionization/pyC2Ray/issues?q=author%3Adavid-attard" title="Bug reports">🐛</a></td>
      <td align="center" valign="top" width="25%"><a href="https://micbia.github.io/"><img src="https://avatars.githubusercontent.com/u/42578987?s=100" width="100px;" alt="Michele Bianco"/><br /><sub><b>Michele Bianco</b></sub></a><br /><a href="https://github.com/cosmic-reionization/pyC2Ray/commits?author=micbia" title="Code">💻</a> <a href="#maintenance-micbia" title="Maintenance">🚧</a> <a href="https://github.com/cosmic-reionization/pyC2Ray/commits?author=micbia" title="Documentation">📖</a> <a href="https://github.com/cosmic-reionization/pyC2Ray/commits?author=micbia" title="Tests">⚠️</a> <a href="https://github.com/cosmic-reionization/pyC2Ray/pulls?q=is%3Apr+reviewed-by%3Amicbia" title="Reviewed Pull Requests">👀</a> <a href="#projectManagement-micbia" title="Project Management">📆</a></td>
      <td align="center" valign="top" width="25%"><a href="https://github.com/tboschi"><img src="https://avatars.githubusercontent.com/u/18047937?s=100" width="100px;" alt="Tommaso Boschi"/><br /><sub><b>Tommaso Boschi</b></sub></a><br /><a href="https://github.com/cosmic-reionization/pyC2Ray/commits?author=tboschi" title="Code">💻</a> <a href="#maintenance-tboschi" title="Maintenance">🚧</a> <a href="#infra-tboschi" title="Infrastructure (Hosting, Build-Tools, etc)">🚇</a> <a href="https://github.com/cosmic-reionization/pyC2Ray/commits?author=tboschi" title="Tests">⚠️</a> <a href="https://github.com/cosmic-reionization/pyC2Ray/pulls?q=is%3Apr+reviewed-by%3Atboschi" title="Reviewed Pull Requests">👀</a> <a href="https://github.com/cosmic-reionization/pyC2Ray/issues?q=author%3Atboschi" title="Bug reports">🐛</a></td>
    </tr>
    <tr>
      <td align="center" valign="top" width="25%"><a href="https://sambit-giri.github.io/"><img src="https://avatars.githubusercontent.com/u/16431442?s=100" width="100px;" alt="Sambit K. Giri"/><br /><sub><b>Sambit K. Giri</b></sub></a><br /><a href="https://github.com/cosmic-reionization/pyC2Ray/commits?author=sambit-giri" title="Code">💻</a> <a href="https://github.com/cosmic-reionization/pyC2Ray/commits?author=sambit-giri" title="Documentation">📖</a> <a href="https://github.com/cosmic-reionization/pyC2Ray/commits?author=sambit-giri" title="Tests">⚠️</a> <a href="https://github.com/cosmic-reionization/pyC2Ray/issues?q=author%3Asambit-giri" title="Bug reports">🐛</a> <a href="#maintenance-sambit-giri" title="Maintenance">🚧</a> <a href="https://github.com/cosmic-reionization/pyC2Ray/pulls?q=is%3Apr+reviewed-by%3Asambit-giri" title="Reviewed Pull Requests">👀</a></td>
      <td align="center" valign="top" width="25%"><a href="https://github.com/phirling"><img src="https://avatars.githubusercontent.com/u/90903147?s=100" width="100px;" alt="Patrick Hirling"/><br /><sub><b>Patrick Hirling</b></sub></a><br /><a href="https://github.com/cosmic-reionization/pyC2Ray/commits?author=phirling" title="Code">💻</a> <a href="#research-phirling" title="Research">🔬</a> <a href="#ideas-phirling" title="Ideas, Planning, & Feedback">🤔</a></td>
      <td align="center" valign="top" width="25%"><a href="https://profiles.sussex.ac.uk/p219022-ilian-iliev"><img src="https://avatars.githubusercontent.com/u/1564050?s=100" width="100px;" alt="Ilian T. Iliev"/><br /><sub><b>Ilian T. Iliev</b></sub></a><br /><a href="#ideas-iliantiliev" title="Ideas, Planning, & Feedback">🤔</a> <a href="#research-iliantiliev" title="Research">🔬</a></td>
      <td align="center" valign="top" width="25%"><a href="https://www.su.se/english/profiles/gmell-1.184545"><img src="https://avatars.githubusercontent.com/u/856731?s=100" width="100px;" alt="Garrelt Mellema"/><br /><sub><b>Garrelt Mellema</b></sub></a><br /><a href="#research-garrelt" title="Research">🔬</a> <a href="https://github.com/cosmic-reionization/pyC2Ray/commits?author=garrelt" title="Code">💻</a> <a href="#ideas-garrelt" title="Ideas, Planning, & Feedback">🤔</a></td>
    </tr>
  </tbody>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

## Citing pyC2Ray

If you use `pyc2ray` in a publication, please cite [Hirling, Bianco, Giri, Iliev, Mellema & Kneib (2024)](https://arxiv.org/abs/2311.01492), and [Mellema, Iliev, Alvarez & Shapiro (2006)](https://ui.adsabs.harvard.edu/abs/2006NewA...11..374M/abstract) for the C2Ray method.
