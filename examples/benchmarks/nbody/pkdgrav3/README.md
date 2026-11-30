# pkdgrav3 benchmarks

Benchmarks of the N-body code [pkdgrav3](https://bitbucket.org/dpotter/pkdgrav3), which
produces the density fields and halo catalogues that pyC2Ray post-processes. Tracked in
issue [#47](https://github.com/cosmic-reionization/pyC2Ray/issues/47) (Arrhenius, NVIDIA GH200).
Test definitions, checklist and findings are in the issue.

## Results

[`../pkdgrav3_benchmarks_arrhenius.ipynb`](../pkdgrav3_benchmarks_arrhenius.ipynb): launch
check, B1 and B2 on Arrhenius, with figures and a first resource projection. It is stored with
its outputs and only reads `pkdgrav3/benchmark_results/`.

## Running

Submit from this folder (`examples/benchmarks/nbody/pkdgrav3`):
```
sbatch benchmark_scripts/jobs/arrhenius_smoke.sh   # launch check: direct, srun 1 rank, srun 4 ranks
sbatch benchmark_scripts/jobs/arrhenius_B1.sh      # B1/B5: N = 128^3..512^3 on one GH200, z = 150 -> 5
```
`envs/arrhenius_gh200.sh` sets the conda env, the pkdgrav3 source and binary
(`PKDGRAV3_SRC`, `PKDGRAV3_EXE`) and where the simulations run (`PKD_RUN_ROOT`); override
them before submitting to benchmark another build.

`benchmark_scripts/pkdbench.py` runs one simulation: it writes the `.par` file from the
common setup (Giri+24 cosmology, L = 100 Mpc/h, z = 150 → 5, 100 steps, no outputs) plus
`--set` overrides, launches pkdgrav3, samples GPU memory, and parses the per-step timers
(`.timing`), redshifts (`.log`) and stdout (GPU tiles, Gflops, bytes per particle, max RSS).

## Layout

```
benchmark_scripts/pkdbench.py          run one simulation, append its record to the result file
benchmark_scripts/jobs/arrhenius_*.sh  Slurm job scripts, one per test
benchmark_results/<system>/<test>/<test>_<slurm job id>.json
envs/arrhenius_gh200.sh                environment sourced by the job scripts
logs/                                  Slurm logs (not tracked)
```

Each result file holds the metadata of the job (system, GPUs, CPU, Slurm job, pkdgrav3
commit/branch/dirty flag and binary, conda env with a hash of its explicit package list,
pyC2Ray commit of these scripts) and one record per run: the full parameter set, the
launcher, per-step timers and redshifts, GPU memory and utilisation, and run status.
Simulation outputs stay in `PKD_RUN_ROOT` (snapshots are deleted unless `--keep-outputs`).
