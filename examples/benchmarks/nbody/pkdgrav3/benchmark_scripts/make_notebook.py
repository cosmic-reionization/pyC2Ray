"""Build and execute ../../pkdgrav3_benchmarks_arrhenius.ipynb (stored with its outputs).

    python benchmark_scripts/make_notebook.py [--kernel NAME]

Needs nbformat and nbclient; the kernel needs numpy and matplotlib. Run it on the login
node after new results land in benchmark_results/.

The sections follow the checklist of pyC2Ray issue #47 (prerequisites, A-F). Every checklist
item has a section; items that are not done, not possible or not relevant on this system say so
in a "Status" line.
"""
import argparse
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

NBODY = Path(__file__).resolve().parents[2]   # examples/benchmarks/nbody
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
md("""# pkdgrav3 benchmarks on Arrhenius (NVIDIA GH200)

Results of the pkdgrav3 benchmarks tracked in
[#47](https://github.com/cosmic-reionization/pyC2Ray/issues/47), in the order of its checklist.
This notebook only reads `pkdgrav3/benchmark_results/arrhenius/` (and a few run directories);
the job scripts that produce them are in `pkdgrav3/benchmark_scripts/jobs/` (submitted from
`nbody/pkdgrav3`).

Common setup unless stated otherwise: Ω_m = 0.32, h = 0.67, σ_8 = 0.83, L = 100 Mpc/h, 2LPT ICs
at z = 150, 100 equal steps in time to z = 5, no snapshots, FoF or P(k).

| item | status | job script |
|---|---|---|
| P1 GPU build | done | (built in `gh200_setup` / `pkd_dev_gh200` jobs) |
| P2 CPU-only builds | done (Grace and x86) | `build_cpu.sh` |
| P3 MPI launch | done | `arrhenius_smoke.sh`, `arrhenius_C_net.sh` |
| A1 test suite | done: 35/37 pass | `arrhenius_A1.sh` |
| A2 GPU vs. CPU-only results | done: agree | `arrhenius_A2.sh` (+ `pk`) |
| A3 ICs vs. rank count | done | `arrhenius_A_B3.sh` |
| A4 output readable for pyC2Ray | done | `arrhenius_E.sh` |
| B1 particles per GPU | done | `arrhenius_B1.sh` |
| B2 rank/thread layout | done | `arrhenius_B2.sh` |
| B3 GPU vs. CPU-only cost | done | `arrhenius_A_B3.sh`, `arrhenius_B3_x86.sh` |
| B4 accuracy vs. cost | done | `arrhenius_B4.sh`, `arrhenius_B4acc.sh` |
| B5 cost vs. redshift | done (B1, D) | — |
| C1 strong scaling | done (high and low z) | `arrhenius_C.sh`, `arrhenius_C_lowz.sh` |
| C2 weak scaling | done for 1 → 8 nodes; 64 nodes (4096³) dropped | `arrhenius_C.sh` |
| C3 FFT parts timed separately | done | `arrhenius_C3.sh` |
| D1 reduced production run | done; rerun with valid halo catalogues (D1b) | `arrhenius_D.sh`, `arrhenius_D_halo.sh` |
| D2 time split | done | `arrhenius_D.sh` |
| D3 I/O | done | `arrhenius_D_io.sh` |
| E1 conversion | done | `arrhenius_E.sh` |
| E2 where it runs | decided | — |
| E3 pyC2Ray run on D output | done to z = 5.54 (x_HII = 0.82) | `arrhenius_E.sh`, `arrhenius_E3.sh` |
| F1 resource estimates | done (projection from measured rates) | — |
| F2 combined with pyC2Ray (#45) | done (projection from E3 + #45 rates) | — |"""),
code("""import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("pkdgrav3/benchmark_results/arrhenius")
RUNS = Path("/nobackup/proj/disk/cosmic_reion_2026/personal/sgiri/projects/matched_ic_nbody/bench_runs")

def load(test):
    \"\"\"All result files of a test merged: records from every job (a later job replaces a
    run with the same label), sorted by N; "jobs" keeps the metadata of each job.\"\"\"
    files = sorted((RESULTS / test).glob(f"{test}_*.json"))
    if not files:
        print(f"no results for {test}: run pkdgrav3/benchmark_scripts/jobs/arrhenius_{test}.sh")
        return None
    jobs, recs = [], {}
    for f in files:
        d = json.loads(f.read_text())
        jobs.append(d["metadata"])
        for r in d["records"]:
            recs[r["label"]] = {**r, "job": d["metadata"]["slurm_job_id"]}
    return {"jobs": jobs, "records": sorted(recs.values(), key=lambda r: r["n_particles"])}

smoke, B1, B2 = load("smoke"), load("B1"), load("B2")

# Categorical slots in fixed order (blue, orange, aqua, yellow), neutral text and grid
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
GREY, TEXT = "#9c9c9c", "#191919"
plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "lines.linewidth": 2,
    "legend.frameon": False, "font.size": 10,
})

def per_step(r):
    \"\"\"Wall time of every step after step 0 (step 0 includes the IC generation).\"\"\"
    return np.array(r["step_total_s"][1:])"""),
md("## Provenance"),
code("""for name, d in (("launch check", smoke), ("B1", B1), ("B2", B2)):
    if d is None:
        continue
    for m in d["jobs"]:
        p = m["pkdgrav3"]
        runs = ", ".join(r["label"] for r in d["records"] if r["job"] == m["slurm_job_id"])
        print(f"{name:13s} job {m['slurm_job_id']:8s} {m['date']}  node {m['hostname']}  "
              f"pkdgrav3 {p['branch']}@{p['commit']}{' (dirty)' if p['dirty'] else ''}  "
              f"{m['gpu'][0]}  {m['conda']['mpich']}  runs: {runs}")"""),

# ---------------------------------------------------------------- prerequisites
md("""## Prerequisites"""),
md("""### P1: GPU build

**Status: done.** pkdgrav3 `develop` (branch `sgiri-develop`, which adds a FoF fix; the commit is
in every result file), CUDA `sm_90`, built on a GH200 node (aarch64) in the `matched_ic` conda env
(`build-gh200/`). #47 planned `master` v3.5.1; `develop` is used instead because it is what the
production runs will use. The conda MPICH is used on one node; across nodes it crashes (UCX), so
multi-node runs swap in the system MPICH 4.3.2 (ch4:ofi, Slingshot cxi) at run time
(`benchmark_scripts/sysmpi.sh`)."""),
md("""### P2: CPU-only build

**Status: done.** The same commit with `-DENABLE_CUDA=OFF` (`benchmark_scripts/build_cpu.sh`), built
for aarch64 (Grace, `build-aarch64-cpu/`) and for x86_64 (`build-x86_64-cpu/`, run on the `cpu`
partition)."""),
md("""### P3: MPI launch and binding

**Status: done.** All three launches must run on the GPU (100 % of gravity tiles). `srun` needs
`SLURM_MPI_TYPE=pmi2` and must not be combined with `--export=NONE`. Production layout (B2): 4
ranks per node, `--gpus-per-task=1`, 72 cores per rank, `--cpu-bind=cores`. Across nodes the
system MPICH reaches 23 GB/s in an MPI ping-pong over Slingshot, with `MPIR_CVAR_ENABLE_GPU=0`.
Some nodes fail in MPI with `cxil_map: write error` on their first NIC (n28, n29, n71, n143, n145,
n411, n443); they are excluded."""),
code("""if smoke:
    print(f"{'launch':8s} {'wall [s]':>9s} {'steps':>6s} {'GPU tiles':>10s}  GPUs used per process")
    for r in smoke["records"]:
        g = r["gpu_mem"].get("gpus_per_process") or "(not sampled in this job)"
        print(f"{r['label']:8s} {r['wall_s']:9.1f} {r['steps_done']:6d} "
              f"{100*r['tiles_gpu']/r['tiles_total']:9.1f}%  {g}")"""),

# ---------------------------------------------------------------- A
md("""## A: correctness"""),
md("""### A1: pkdgrav3 test suite

**Status: done, 35 of 37 pass.** `ctest` on the GPU build, with the `testdata` submodule checked
out. Passing: gravity on CPU and GPU, IC generation and comparison across FFT backends, linear
species, cosmology, hydro. `fof` fails: the group angular momentum differs from the reference file
for 7 of 939 groups (values ~1e-7 in the reference, ~1e-10 here; all other group fields agree).
`cosmo-sf-par-nodec` (star formation) hung once and passed once. Log: `logs/pkd-A1-5809668.out`."""),
md("""### A2: GPU vs. CPU-only build, same ICs

**Status: done, agree.** 256³ from the same ICs with the GPU build (1 GH200) and the CPU-only build
(its 72 Grace cores), θ switch, step boundaries at z = 10, 8, 6, 5 (`arrhenius_A2.sh`). P(k): 256³
grid, PCS, interlaced, from the analysis hook (job `arrhenius_A2.sh pk`; pkdgrav3's own P(k) is
only measured at step 0 with the default integrator). Haloes: pkdgrav3's FoF (0.2 of the mean
spacing, ≥ 20 particles, i.e. ≥ 1.1 × 10¹¹ M☉/h) from the first job."""),
code("""A2 = load("A2")
if A2:
    import sys
    sys.path.insert(0, "pkdgrav3/benchmark_scripts")
    from read_fofstats import read_fofstats
    rec = {r["label"]: Path(r["run_dir"]) for r in A2["records"]}
    zs = ((40, 10), (60, 8), (85, 6), (100, 5))
    mp = 2.77536627e11 * 0.32 * 100**3 / 256**3       # particle mass [Msun/h]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    print(f"{'z':>3s} {'max |ΔP/P| k<1':>15s} {'k<4':>8s} {'k<8 h/Mpc':>10s}  {'haloes GPU':>10s} {'CPU':>6s}")
    for c, (s, z) in zip(C, zs):
        a = np.loadtxt(rec["N256_gpu_pk"] / "pk" / f"bench.{s:05d}.pk")
        b = np.loadtxt(rec["N256_grace_pk"] / "pk" / f"bench.{s:05d}.pk")
        k = a[:, 0]; d = 100 * (a[:, 1] / b[:, 1] - 1)
        a1.semilogx(k, d, color=c, label=f"z = {z}")
        g = {l: read_fofstats(str(rec[l] / f"bench.{s:05d}")) for l in ("N256_gpu", "N256_grace")}
        for l, ls in (("N256_gpu", "-"), ("N256_grace", "--")):
            M = np.sort(g[l]["nDM"] * mp)[::-1]
            if len(M) > 5:
                a2.loglog(M, np.arange(1, len(M) + 1) / 100**3, ls, color=c,
                          label=f"z = {z}" if l == "N256_gpu" else None)
        print(f"{z:3d} {np.abs(d[k<1]).max():14.4f}% {np.abs(d[k<4]).max():7.4f}% {np.abs(d[k<8]).max():9.4f}%  "
              f"{len(g['N256_gpu']):10d} {len(g['N256_grace']):6d}")
    a1.axhline(0, color=GREY, lw=1); a1.set_xlabel("k [h/Mpc]"); a1.set_ylabel("P_GPU / P_CPU − 1 [%]")
    a1.legend(loc="upper left"); a1.set_title("P(k), GPU vs. CPU-only build", loc="left", color=TEXT)
    a2.set_xlabel("M [M☉/h]"); a2.set_ylabel("n(> M) [(Mpc/h)⁻³]"); a2.legend(loc="lower left")
    a2.set_title("halo mass function (solid GPU, dashed CPU)", loc="left", color=TEXT)
    plt.tight_layout(); plt.show()"""),
md("""The two builds agree to < 0.02 % in P(k) for k < 4 h/Mpc and ~0.1 % up to the Nyquist frequency
of a 256³ RT grid, and the halo mass functions coincide; the halo counts differ by 1–2 % at
z ≤ 6. That is the level at which two GPU runs of the same build differ (the force sums are not
bitwise reproducible across threads; D1b), so it is not a GPU error."""),
md("""### A3: ICs reproducible across rank counts

**Status: done.** 256³ ICs from the same `iSeed` on 1, 2 and 4 ranks are bitwise identical."""),
code("""A = load("A")
if A:
    print("A3 runs:", ", ".join(f"{r['label']} ({r['wall_s']:.0f} s)" for r in A["records"]))
    print("comparison printed by the job: logs/pkd-A-B3-<job>.out (lines starting with 'A3')")"""),
md("""### A4: output readable for pyC2Ray

**Status: done** (details in E). The in-situ density grids load with `tools21cm.Pkdgrav3data`,
and pyC2Ray's `C2Ray_fstar` runs on the converted grids and halo lists. Caveat: tools21cm's default
FoF record (112 bytes) does not match pkdgrav3 `develop` (136 bytes), so `.fofstats` must be read
with an explicit `dtype` (`benchmark_scripts/read_fofstats.py`)."""),

# ---------------------------------------------------------------- B
md("""## B: single-node benchmarks"""),
md("""### B1: particles per GPU (one GH200 superchip, one rank)

**Status: done.** 1 GPU + 72 Grace cores, full runs from z = 150 to z = 5. The largest N per
superchip is set by host memory (~118 B/particle), not by the GPU: 512³ uses < 1 GiB of HBM.

**Cost per particle and step vs. redshift.** Normalised by N so that the sizes share one axis.
Above 256³ the cost is ≈ 70 ns per particle per step and nearly flat in z: at L = 100 Mpc/h all
particles stay on rung 0, so a run costs ≈ N × n_steps × 70 ns."""),
code("""if B1:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    # fixed colour per size, so a size keeps its colour when runs are added
    colour = {"N128": C[0], "N256": C[1], "N512": C[2], "N384": C[3]}
    for r in B1["records"]:
        c = colour.get(r["label"], GREY)
        z = np.array(r["log"]["z"][1:]); t = per_step(r)
        ns = 1e9 * t / r["n_particles"]
        ax.plot(z, ns, color=c, label=f"{r['label'][1:]}³")
    ax.invert_xaxis(); ax.set_xscale("log")
    ax.set_xticks([100, 50, 20, 10, 5]); ax.set_xticklabels(["100", "50", "20", "10", "5"])
    ax.set_xlabel("redshift z"); ax.set_ylabel("ns / particle / step")
    ax.set_ylim(0, None); ax.legend(title="N", loc="upper left")
    ax.set_title("B1: cost per particle and step, one GH200", loc="left", color=TEXT)
    plt.show()"""),
md("""**Wall time and memory vs. N.** Left: wall time of the full run, with the ideal ∝ N line
through 512³. Right: peak host memory (max RSS) with a linear fit; the slope is the memory per
particle. Peak GPU memory is shown for comparison: pkdgrav3 streams work to the GPU, so HBM is
not what limits the problem size."""),
code("""if B1:
    N = np.array([r["n_particles"] for r in B1["records"]], float)
    wall = np.array([r["wall_s"] for r in B1["records"]])
    rss = np.array([max(r["max_rss_gb_per_rank"]) for r in B1["records"]])
    gpu = np.array([max(r["gpu_mem"]["peak_used_mib"].values()) / 1024 for r in B1["records"]])
    labels = [f"{r['label'][1:]}³" for r in B1["records"]]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    a1.loglog(N, wall, "o-", color=C[0], ms=8, label="measured")
    a1.loglog(N, wall[-1] * N / N[-1], "--", color=GREY, lw=1.2, label="∝ N")
    for x, y, l in zip(N, wall, labels):
        a1.annotate(f"{l}: {y:.0f} s", (x, y), xytext=(6, -12), textcoords="offset points", fontsize=9, color=TEXT)
    a1.set_xlabel("particles N"); a1.set_ylabel("wall time z = 150 → 5 [s]"); a1.legend(loc="upper left")
    a1.set_title("run time", loc="left", color=TEXT)

    slope, icpt = np.polyfit(N, rss, 1)
    a2.plot(N / 1e6, rss, "o-", color=C[0], ms=8, label="host (max RSS)")
    a2.plot(N / 1e6, gpu, "o-", color=C[1], ms=8, label="GPU (peak)")
    a2.text(0.97, 0.45, f"fit: {slope*2**30:.0f} B/particle + {icpt:.0f} GB", transform=a2.transAxes,
            ha="right", fontsize=9, color=TEXT)
    a2.set_xlabel("particles N [10⁶]"); a2.set_ylabel("memory [GB]"); a2.set_ylim(0, None)
    a2.legend(loc="upper left"); a2.set_title("memory", loc="left", color=TEXT)
    plt.tight_layout(); plt.show()"""),
md("""**Where the time goes.** Share of the summed step time per pkdgrav3 timer, and the GPU
utilisation sampled by `nvidia-smi`. Gravity (tree walk on the CPU, interactions on the GPU)
dominates; the GPU is busy only about a third of the time, and the 72 Grace cores are saturated:
the CPU side limits the step."""),
code("""if B1:
    parts = ["Gravity", "DomainDecom", "Tree"]
    fig, ax = plt.subplots(figsize=(7, 2.6))
    for i, r in enumerate(B1["records"]):
        t = r["timing"]; total = sum(r["step_total_s"])
        shares = [sum(t[k]) / total for k in parts]
        shares.append(1 - sum(shares))
        left = 0
        for j, s in enumerate(shares):
            ax.barh(i, s, left=left, color=(C + [GREY])[j] if j < 3 else GREY, height=0.6,
                    edgecolor="white", linewidth=2, label=(parts + ["other"])[j] if i == 0 else None)
            if s > 0.07:
                ax.text(left + s / 2, i, f"{100*s:.0f}%", ha="center", va="center", color="white", fontsize=9)
            left += s
        util = np.mean(list(r["gpu_mem"]["mean_util_pct"].values()))
        ax.text(1.02, i, f"GPU busy {util:.0f}%", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(B1["records"]))); ax.set_yticklabels([f"{r['label'][1:]}³" for r in B1["records"]])
    ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100*v:.0f}%"))
    ax.grid(axis="y", visible=False); ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
    plt.show()"""),
md("""### B2: rank/thread layout on one node (4 GH200), 1024³

**Status: done.** The first 12 steps of the same 100-step schedule (B1: the cost per step is
nearly flat in z). Median step time over steps 1–12. Lower is better."""),
code("""if B2:
    names = {"r1x287": "1 rank × 287 threads, 4 GPUs", "r4x72_g1": "4 ranks × 72, 1 GPU each",
             "r4x72": "4 ranks × 72, all GPUs visible", "r8x36": "8 ranks × 36, all GPUs visible",
             "r16x18": "16 ranks × 18, all GPUs visible"}
    recs = B2["records"]
    med = np.array([np.median(per_step(r)) for r in recs])
    best = int(np.argmin(med))
    fig, ax = plt.subplots(figsize=(7, 3))
    y = np.arange(len(recs))[::-1]
    ax.barh(y, med, color=[C[0] if i == best else "#84b9f3" for i in range(len(recs))], height=0.6)
    for yi, m, r in zip(y, med, recs):
        ns = 1e9 * m / r["n_particles"]
        ax.text(m + 0.3, yi, f"{m:.1f} s  ({ns:.1f} ns/particle/step)", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y); ax.set_yticklabels([names.get(r["label"], r["label"]) for r in recs])
    ax.set_xlim(0, med.max() * 1.45); ax.set_xlabel("median step time [s]"); ax.grid(axis="y", visible=False)
    ax.set_title("B2: step time per layout, 1024³ on one node", loc="left", color=TEXT)
    plt.show()

    print(f"{'layout':32s} {'step [s]':>8s} {'IC+step0 [s]':>12s} {'GPU busy':>8s} {'RSS/rank [GB]':>13s}  GPUs per process")
    for r, m in zip(recs, med):
        util = np.mean(list(r["gpu_mem"]["mean_util_pct"].values()))
        gp = sorted({tuple(v) for v in r["gpu_mem"]["gpus_per_process"].values()})
        print(f"{names.get(r['label'], r['label']):32s} {m:8.2f} {r['wall_s'] - per_step(r).sum():12.0f} "
              f"{util:7.0f}% {max(r['max_rss_gb_per_rank']):13.0f}  {gp}")"""),
md("""One rank per GH200 with its own GPU is the fastest layout. Per GPU it costs about the same as
one GH200 in B1, so the node scales nearly linearly from 1 to 4 GPUs. More ranks per GPU (more
MPI threads feeding the GPUs) do not help: the CPU side of the tree walk is the limit, not the
funnelled GPU submission."""),
md("""### B3: GPU vs. CPU-only

**Status: done.** The same run (256³, z = 150 → 5, pkdgrav3's standard θ switch, FoF every step)
with the GPU build on one GH200 (1 GPU + 72 Grace cores), the CPU-only build on the same 72 Grace
cores, and the CPU-only build on one x86 `cpu` node (2× AMD EPYC, 256 cores)."""),
code("""B3, B4 = load("B3"), load("B4")
rows = []
if B4:
    rows += [("GH200: GPU + 72 Grace cores", r) for r in B4["records"] if r["label"] == "N256_switch"]
if B3:
    names = {"N256_switch_grace": "GH200: 72 Grace cores, CPU only", "N256_switch_x86": "x86 node: 256 EPYC cores, CPU only"}
    rows += [(names.get(r["label"], r["label"]), r) for r in B3["records"]]
if rows:
    fig, ax = plt.subplots(figsize=(7, 0.6 + 0.55 * len(rows)))
    y = np.arange(len(rows))[::-1]
    w = [r["wall_s"] for _, r in rows]
    ax.barh(y, w, color=C[0], height=0.6)
    for yi, wi in zip(y, w):
        ax.text(wi + 3, yi, f"{wi:.0f} s  ({wi / w[0]:.2f}× the GPU run)", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y); ax.set_yticklabels([n for n, _ in rows]); ax.set_xlim(0, max(w) * 1.5)
    ax.set_xlabel("wall time z = 150 → 5, 256³ [s]"); ax.grid(axis="y", visible=False)
    ax.set_title("B3: GPU vs. CPU-only", loc="left", color=TEXT)
    plt.show()"""),
md("""The bars compare one GH200 *superchip* (a quarter of a GPU node) with a whole x86 node. The GPU
speeds a superchip up by only ~1.6× over its own 72 Grace cores, because the CPU side of the tree
walk limits the step (B1). Per node, a GH200 node (4 superchips) is ~3.5× faster than an x86 node
for problems that load all four GPUs; at 256³ an x86 node is a cheap alternative for small runs."""),
md("""### B4: accuracy vs. cost

**Status: done.** B1/B2 used a constant opening angle θ = 0.7. pkdgrav3's own cosmology example
uses `classic_theta_switch()` (θ = 0.4 above z = 20, 0.55 for 20 > z > 2, 0.7 below) with two
periodic replicas while θ < 0.52. Each setting is a full 256³ run to z = 5 on one GH200 with FoF
every step; accuracy is the matter P(k) at z = 5 (256³ grid, PCS, interlaced) against the θ = 0.4
run. The RT grid of a 256³ pyC2Ray run in this box has its Nyquist frequency at k ≈ 8 h/Mpc.
Not varied: the time-step accuracy `dEta` (all particles stay on rung 0 in this box, B1) and the
halo mass function (the FoF catalogues of these runs are not used as a reference)."""),
code("""B4acc = load("B4acc")
labels = {"N256_theta04": "θ = 0.4 (reference)", "N256_theta07": "θ = 0.7", "N256_theta055": "θ = 0.55",
          "N256_switch": "θ switch (standard)", "N256_switch_g256": "switch, nGroup 256", "N256_switch_b32": "switch, nBucket 32"}
if B4acc:
    pk = {}
    for r in B4acc["records"]:
        f = Path(r["run_dir"]) / "pk" / "bench.00100.pk"
        if f.exists():
            pk[r["label"]] = np.loadtxt(f)
    ref = pk["N256_theta04"]; k = ref[:, 0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    colour = {"N256_theta07": C[1], "N256_theta055": C[3], "N256_switch": C[0]}
    for l, c in colour.items():
        if l in pk:
            a1.semilogx(k, 100 * (pk[l][:, 1] / ref[:, 1] - 1), color=c, label=labels[l])
    a1.axhline(0, color=GREY, lw=1); a1.axvspan(4, k.max(), color="#f2f2f2", zorder=0)
    a1.set_xlabel("k [h/Mpc]"); a1.set_ylabel("P(k) / P_θ=0.4(k) − 1 [%]"); a1.legend(loc="upper left")
    a1.set_title("P(k) at z = 5 vs. θ = 0.4", loc="left", color=TEXT)

    wall = {r["label"]: r["wall_s"] for r in B4acc["records"]}
    for l in pk:
        if l == "N256_theta04":
            continue
        err = 100 * np.abs(pk[l][:, 1] / ref[:, 1] - 1)[k < 4].max()
        a2.scatter(wall[l], err, s=60, color=colour.get(l, "#84b9f3"), zorder=3)
        if l in colour:   # the nGroup/nBucket variants sit on top of the switch: one label
            name = labels[l] + (" (+ nGroup, nBucket variants)" if l == "N256_switch" else "")
            a2.annotate(name, (wall[l], err), xytext=(-20, -16) if l == "N256_switch" else (-8, 8),
                        textcoords="offset points", fontsize=9, color=TEXT, ha="left")
    a2.axvline(wall["N256_theta04"], color=GREY, ls="--", lw=1)
    a2.set_yscale("log"); a2.set_ylim(0.01, 1)
    a2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    a2.text(wall["N256_theta04"] - 1, 0.012, "θ = 0.4 run time", fontsize=8, color=TEXT, ha="right")
    a2.set_xlim(min(wall.values()) - 15, wall["N256_theta04"] + 5)
    a2.set_xlabel("wall time z = 150 → 5 [s]"); a2.set_ylabel("max |ΔP/P|, k < 4 h/Mpc [%]")
    a2.set_title("accuracy vs. cost, 256³", loc="left", color=TEXT)
    plt.tight_layout(); plt.show()

    print(f"{'setting':22s} {'wall [s]':>8s} {'k<1':>8s} {'k<4':>8s} {'k<8 h/Mpc':>10s}")
    for l in labels:
        if l in pk:
            d = np.abs(pk[l][:, 1] / ref[:, 1] - 1) * 100
            print(f"{labels[l]:22s} {wall[l]:8.0f} {d[k<1].max():7.3f}% {d[k<4].max():7.3f}% {d[k<8].max():9.3f}%")
if B4:
    w = {r["label"]: r["wall_s"] for r in B4["records"]}
    if "N512_switch" in w and B1:
        b1 = {r["label"]: r["wall_s"] for r in B1["records"]}
        SWITCH_COST = w["N512_switch"] / b1["N512"]
        print(f"\\n512³: θ switch {w['N512_switch']:.0f} s vs. θ = 0.7 (B1) {b1['N512']:.0f} s: × {SWITCH_COST:.2f}")"""),
md("""The θ switch is about 20× more accurate than a constant θ = 0.7 (0.025 % vs. 0.46 % in P(k)
for k < 4 h/Mpc), at 15–25 % more cost. The θ = 0.7 error is already there at k < 1 h/Mpc: it is
a large-scale amplitude error from loose forces at high z, where the switch uses θ = 0.4.
`nGroup` and `nBucket` change neither cost nor accuracy. **Production setting: the θ switch.**"""),
md("""### B5: cost vs. redshift

**Status: done, no separate run needed.** The B1 figure shows the cost per particle and step over
the full z = 150 → 5 range: nearly flat, because at L = 100 Mpc/h all particles stay on the base
rung down to z = 5 (no time-step hierarchy builds up). The D figure shows the same for 1024³ on a
full node, including FoF and outputs. A run's cost is therefore ≈ N × n_steps × the per-step cost
measured at any z."""),

# ---------------------------------------------------------------- C
md("""## C: multi-node scaling

One rank per GH200 (4 per node), system MPICH over Slingshot (`benchmark_scripts/sysmpi.sh`; the
conda MPICH crashes across nodes), nodes with the `cxil_map` failure excluded."""),
md("""### C1: strong scaling

**Status: done (high and low z).** High z: the first 12 steps (z = 150 → 22.8, θ = 0.7) as B2,
median step time over steps 1–12. Low z: steps 81–86 (z = 5.96 → 5.63) of the same schedule,
where clustering could change the load balance (`arrhenius_C_lowz.sh`). 1024³ is restarted from
a snapshot at step 80 on each node count; 2048³ runs straight to step 86 on each node count (its
~310 GB snapshot does not fit in the project's disk quota). 2048³ needs at least 3 nodes for
memory, so it starts at 4."""),
code("""Cres = load("C")
pts = {}
if Cres:
    for r in Cres["records"]:
        m = re.match(r"N(\\d+)_n(\\d+)$", r["label"])
        if not m or r["returncode"] != 0 or r["steps_done"] < 13:
            continue
        n, nodes = int(m[1]), int(m[2])
        pts.setdefault(n, []).append((nodes, np.median(per_step(r)), r["wall_s"] - per_step(r).sum(), r["n_particles"]))
    # efficiency against the single-node rate (1024^3 on 1 node), so all sizes share one scale
    ref_rate = min(s * x / Np for n, p in pts.items() for x, s, _, Np in p if x == 1) if any(
        x == 1 for p in pts.values() for x, *_ in p) else None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    allnodes = sorted({x for p in pts.values() for x, *_ in p})
    for c, (n, p) in zip(C, sorted(pts.items())):
        p.sort(); nodes, step, ic, Np = map(np.array, zip(*p))
        a1.loglog(nodes, step, "o-", color=c, ms=8, label=f"{n}³")
        a1.loglog(nodes, step[0] * nodes[0] / nodes, "--", color=c, lw=1, alpha=0.6)
        if ref_rate:
            a2.plot(nodes, ref_rate / (step * nodes / Np), "o-", color=c, ms=8, label=f"{n}³")
        for x, s_, i_ in zip(nodes, step, ic):
            print(f"{n}³ on {x:3d} nodes: {s_:7.2f} s/step, {1e9 * s_ * x / Np[0]:6.2f} ns/particle/step/node, IC + step 0 {i_:6.0f} s")
    for a in (a1, a2):
        a.set_xscale("log"); a.set_xticks(allnodes); a.set_xticklabels([str(x) for x in allnodes]); a.minorticks_off()
    a1.set_yticks([t for t in (2, 5, 10, 20, 50, 100, 200) if t <= 2 * max(s for p in pts.values() for _, s, *_ in p)])
    a1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}")); a1.yaxis.set_minor_formatter(plt.NullFormatter())
    a1.set_xlabel("nodes (4 GH200 each)"); a1.set_ylabel("median step time [s]"); a1.legend(loc="upper right")
    a1.set_title("strong scaling, high z (dashed: ideal)", loc="left", color=TEXT)
    a2.set_ylim(0, 1.1); a2.set_xlabel("nodes"); a2.set_ylabel("efficiency vs. 1 node")
    a2.legend(loc="lower left"); a2.set_title("cost per particle and step, relative to 1 node", loc="left", color=TEXT)
    plt.tight_layout(); plt.show()"""),
code("""Cl = load("C_lowz")
low = {}
if Cl:
    for r in Cl["records"]:
        m = re.match(r"N(\\d+)_n(\\d+)(_full)?$", r["label"])
        if not m or r.get("timed_out"):   # a run that hung at exit after its last step counts
            continue
        st = np.array(r["step_total_s"])
        if (m[3] and len(st) < 87) or (not m[3] and len(st) < 7):
            continue
        t = np.median(st[-6:]) if m[3] else np.median(st[1:])   # restart: step 0 includes the read
        low.setdefault(int(m[1]), []).append((int(m[2]), t, r["n_particles"]))
if low and pts:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    ref = min(s * x / Np for p in pts.values() for x, s, _, Np in p if x == 1)
    for c, n in zip(C, sorted(set(pts) | set(low))):
        for data, ls, mk, tag in ((pts.get(n, []), "--", "o", "z ≈ 20"), (low.get(n, []), "-", "s", "z ≈ 5.8")):
            if not data:
                continue
            d = sorted((q[0], q[1], q[-1]) for q in data)
            nodes, step, Np = map(np.array, zip(*d))
            a1.loglog(nodes, step, ls, marker=mk, color=c, ms=7, label=f"{n}³, {tag}")
            a2.plot(nodes, ref / (step * nodes / Np), ls, marker=mk, color=c, ms=7, label=f"{n}³, {tag}")
            if tag != "z ≈ 20":
                for x, s_ in zip(nodes, step):
                    print(f"{n}³ on {x:3d} nodes, z ≈ 5.8: {s_:7.2f} s/step, {1e9 * s_ * x / Np[0]:6.2f} ns/particle/step/node")
    allnodes = sorted({x for p in list(pts.values()) + list(low.values()) for x, *_ in p})
    for a in (a1, a2):
        a.set_xscale("log"); a.set_xticks(allnodes); a.set_xticklabels([str(x) for x in allnodes]); a.minorticks_off()
    a1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}")); a1.yaxis.set_minor_formatter(plt.NullFormatter())
    a1.set_yticks([2, 3, 5, 10, 20, 50]); a1.set_ylim(2, 60)
    a1.set_xlabel("nodes (4 GH200 each)"); a1.set_ylabel("median step time [s]"); a1.legend(loc="upper right", fontsize=8)
    a1.set_title("strong scaling, high z (dashed) and low z (solid)", loc="left", color=TEXT)
    a2.set_ylim(0, 1.1); a2.set_xlabel("nodes"); a2.set_ylabel("efficiency vs. 1 node, high z")
    a2.legend(loc="lower left", fontsize=8); a2.set_title("cost per particle and step", loc="left", color=TEXT)
    plt.tight_layout(); plt.show()"""),
md("""Rule of thumb from the high-z data: keep at least ~5 × 10⁸ particles per node for ≥ 85 %
efficiency. The low-z points are relative to the same high-z 1-node rate, so they also show how
much more a step costs once haloes have formed. **At z ≈ 5.8 the cost per step and the scaling
are the same as at z ≈ 20** (within a few %): at L = 100 Mpc/h and these resolutions clustering
does not yet unbalance the domains or deepen the time-step hierarchy, so the high-z numbers
can be used for the whole run."""),
md("""### C2: weak scaling

**Status: done for 1 → 8 nodes.** Fixed particles per node (1024³ = 1.07 × 10⁹), taken from the
C1 runs. The third point, 4096³ on 64 nodes (~50 GPU-h), is dropped: that is a production-size
run, not a benchmark, and earlier attempts failed in MPI start-up on nodes with the `cxil_map`
error (a 64-node job almost always gets one of them)."""),
code("""if pts:
    print(f"{'run':16s} {'step [s]':>9s} {'ns/particle/step/node':>22s} {'efficiency':>11s}")
    ref = None
    for n, x in ((1024, 1), (2048, 8), (4096, 64)):
        hit = [p for p in pts.get(n, []) if p[0] == x]
        if not hit:
            print(f"{n}³ on {x:2d} nodes  {'not run':>9s}")
            continue
        _, s, _, Np = hit[0]
        ns = 1e9 * s * x / Np
        ref = ref or ns
        print(f"{n}³ on {x:2d} nodes  {s:9.2f} {ns:22.2f} {ref / ns:10.0%}")"""),
md("""### C3: FFT-based parts timed separately

**Status: done.** `arrhenius_C3.sh`: the C1 case (1024³, 12 high-z steps, θ = 0.7, 4 ranks per
node) on 1, 2, 4, 8 nodes with the analysis hook at steps 10-12: P(k) on a 512³ grid (PCS,
interlaced, distributed FFT) and PCS density grids at 256³ and 512³ (mass assignment + parallel
write of the grid file). IC generation (2LPT, several FFTs on the 1024³ grid) is part of step 0.
Times are the mean over the 3 steps, as measured by the hook on the master.

Result: IC generation and P(k) scale with the node count (1 → 8 nodes: 43 → 9 s and
0.54 → 0.13 s); the grids do not (≈ 0.15 s at 256³, ≈ 0.6-0.7 s at 512³, mostly writing the file),
so their share of a step grows with the node count: the 512³ grid is 4 % of a step on 1 node and
18 % on 8 nodes (the 256³ grid 1 % and 4 %). Writing a 512³ grid at every step would therefore cost
noticeably on many nodes; the 256³ grids of the production setup do not."""),
code("""C3 = load("C3")
if C3:
    print(f"{'nodes':>5s} {'IC + step 0 [s]':>15s} {'step [s]':>9s} {'P(k) 512³ [s]':>14s} {'grid 256³ [s]':>14s} {'grid 512³ [s]':>14s}")
    for r in sorted((r for r in C3["records"] if r["returncode"] == 0), key=lambda r: int(r["label"].split("_n")[1])):
        t = np.loadtxt(Path(r["run_dir"]) / "insitu_timing.txt", dtype=str)
        m = {w: t[t[:, 2] == w, 3].astype(float).mean() for w in ("pk", "grid256", "grid512")}
        print(f"{r['label'].split('_n')[1]:>5s} {r['step_total_s'][0]:15.1f} {np.median(per_step(r)):9.2f} "
              f"{m['pk']:14.2f} {m['grid256']:14.2f} {m['grid512']:14.2f}")"""),

# ---------------------------------------------------------------- D
md("""## D: end-to-end run"""),
md("""### D1: reduced production run

**Status: done; its halo catalogues are invalid, see D1b.** 1024³ in L = 100 Mpc/h on one node (4 GH200,
one rank each), z = 150 → 5: 10 steps to z = 30, then 99 equal steps (≈ 10.8 Myr, the output
cadence), θ = 0.7. At every step pkdgrav3 runs FoF (0.2 of the mean spacing, ≥ 10 particles) and
the analysis hook (`benchmark_scripts/insitu.py`) writes PCS density grids at 256³ and 512³ from
z = 30 on; snapshots and checkpoints at a few steps (written serially, pkdgrav3's default).

**Caveats** (details in #47):
- pkdgrav3 writes `.fofstats` only at output steps; FoF statistics at every step need a small
  change in pkdgrav3 (write them after its own FoF). Running FoF again from the hook crashed
  pkdgrav3's FoF on 4 ranks.
- With the grid hook active, the `.fofstats` that pkdgrav3 writes are corrupted (the grids and
  the group table share the ephemeral memory). The grids and timings of this run are valid; its
  halo catalogues are not. Fixed and rerun: D1b."""),
md("""### D1b: rerun with valid halo catalogues at every step

pkdgrav3 change (branch `sgiri-fofstats`, `benchmark_scripts/pkdgrav3_iFofInterval.patch`): a
parameter `iFofInterval` writes the `.fofstats` every n steps straight after the step, before the
Python analysis runs. Tested on 128³ with 4 ranks: with and without the grid hook every step's
catalogue is valid, and the two runs differ only as much as any two GPU runs do (1–3 % in the
number of 10–30 particle groups; the energy diagnostics already differ at 10⁻⁴).

The rerun (`arrhenius_D_halo.sh`) uses the production settings: θ switch, FoF and `.fofstats` at
every step, PCS density grid 256³ from z = 30; no snapshots/checkpoints (D3) and no 512³ grids
(disk quota)."""),
code("""D = load("D")
Dh = next((r for r in (D or {"records": []})["records"] if r["label"] == "N1024_halo"), None)
if Dh:
    import sys
    sys.path.insert(0, "pkdgrav3/benchmark_scripts")
    from read_fofstats import read_fofstats
    R = Path(Dh["run_dir"]); z = np.array(Dh["log"]["z"]); t = Dh["timing"]; tot = sum(Dh["step_total_s"])
    print(f"wall {Dh['wall_s']:.0f} s on 1 node ({4 * Dh['wall_s'] / 3600:.1f} GPU-h), {Dh['steps_done']} steps, "
          f"pkdgrav3 {Dh['exe']}")
    for k in ("Gravity", "FoF", "IO", "DomainDecom", "Tree"):
        print(f"  {k:12s} {sum(t[k]):7.0f} s  {100 * sum(t[k]) / tot:5.1f} %")
    files = sorted(R.glob("bench.*.fofstats.0"))
    steps = np.array([int(f.name.split(".")[1]) for f in files])
    nh = np.array([len(read_fofstats(str(f)[:-len(".fofstats.0")])) for f in files])
    size = np.array([f.stat().st_size for f in files]) / 1e6
    print(f"  .fofstats: {len(files)} files, {size.sum() / 1e3:.1f} GB in total, {size[-1]:.0f} MB at z = {z[steps[-1]]:.2f}")
    m = nh > 0
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.semilogy(z[steps[m]], nh[m], color=C[0])
    ax.invert_xaxis(); ax.set_xlabel("redshift z"); ax.set_ylabel("FoF haloes (≥ 10 particles)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_title("D1b: haloes per step, 1024³ in 100 Mpc/h", loc="left", color=TEXT)
    plt.show()"""),
md("""### D2: time split

**Status: done.** Total per pkdgrav3 timer and per in-situ task, and the time per step."""),
code("""D = load("D")
if D:
    r = next(x for x in D["records"] if x["label"] == "N1024_prod")
    t = r["timing"]; tot = np.array(r["step_total_s"]); z = np.array(r["log"]["z"])
    parts = [k for k in sorted(t, key=lambda k: -sum(t[k])) if k != "step" and sum(t[k]) > 1]
    print(f"wall {r['wall_s']:.0f} s = {r['wall_s'] / 3600:.2f} h on 1 node ({4 * r['wall_s'] / 3600:.1f} GPU-h), {len(tot)} steps")
    for k in parts:
        print(f"  {k:12s} {sum(t[k]):7.0f} s  {100 * sum(t[k]) / tot.sum():5.1f} %")
    ins = np.loadtxt(Path(r["run_dir"]) / "insitu_timing.txt", dtype=str)
    for what in sorted(set(ins[:, 2])):
        s = ins[ins[:, 2] == what, 3].astype(float)
        print(f"  in-situ {what:8s} {len(s)} calls, {s.mean():.2f} s each")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    io = np.array(t["IO"])
    ax.semilogy(z, tot, color=C[0], label="step total")
    ax.semilogy(z, np.array(t["Gravity"]), color=C[1], label="gravity")
    ax.semilogy(z, np.array(t["FoF"]), color=C[2], label="FoF")
    m = io > 10
    ax.scatter(z[m], io[m], color=C[3], s=40, zorder=3, label="I/O (snapshot, checkpoint; serial)")
    ax.invert_xaxis(); ax.set_xscale("log"); ax.set_xticks([100, 50, 30, 20, 10, 5]); ax.set_xticklabels(["100", "50", "30", "20", "10", "5"])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("redshift z"); ax.set_ylabel("time per step [s]"); ax.legend(loc="upper left", ncol=2)
    ax.set_title("D: 1024³ on one node, time per step", loc="left", color=TEXT)
    plt.show()"""),
md("""### D3: I/O

**Status: done.** A quarter of the D run was snapshot and checkpoint writing: pkdgrav3 writes
serially by default (~150 MB/s). The same 1024³ snapshot + checkpoint after one step, written three
ways (`arrhenius_D_io.sh`):"""),
code("""Dio = load("D_io")
if Dio:
    names = {"serial_nobackup": "serial, /nobackup (default)", "para_nobackup": "bParaWrite, /nobackup",
             "para_local": "bParaWrite, node-local NVMe"}
    for r in Dio["records"]:
        io = r["timing"]["IO"][1] if len(r["timing"].get("IO", [])) > 1 else float("nan")
        print(f"{names.get(r['label'], r['label']):30s} I/O at step 1: {io:6.1f} s   (wall {r['wall_s']:.0f} s)")"""),
md("""`bParaWrite = True` (one file per writer, `achIoPath = "{name}.{step:05d}{type}.{i}"`) makes the
writes ~50× faster on `/nobackup`; the node-local NVMe is slower than that. **Production setting:
`bParaWrite = True` to `/nobackup`.** (The timer measures the writes as pkdgrav3 sees them; part of
the data may still be in the page cache.)"""),

# ---------------------------------------------------------------- E
md("""## E: post-processing for pyC2Ray"""),
md("""### E1: conversion to pyC2Ray input

**Status: done.** pyC2Ray's pkdgrav3 path (`C2Ray_fstar`, `c2ray_thesan`, `pasc_arts4ska`) reads
the density as raw pkdgrav3 grids through `tools21cm.Pkdgrav3data` and the sources as text tables
(M, x, y, z). `benchmark_scripts/to_pyc2ray.py` links the in-situ grids under pkdgrav3's naming
(`<name>.<step>.den.<N>.0`), converts `.fofstats` to source tables, writes the redshift lists, and
loads every density file with tools21cm as a check.

Two things to fix outside these scripts: tools21cm's default FoF record (112 bytes) lacks the
trailing fields of pkdgrav3 `develop` (136 bytes), so reading `.fofstats` without an explicit
`dtype` gives garbage; and `examples/pasc_arts4ska` no longer matches pyC2Ray's source model.
In pyC2Ray's `read_haloes`, positions above the box are wrapped as `L - x` instead of `x - L`."""),
code("""for run, what in (("5811038/N1024_prod", "D1 (FoF statistics corrupted)"), ("5836347/N1024_halo", "D1b")):
    conv = RUNS / "D" / run / "pyc2ray_input" / "timing.json"
    if conv.exists():
        c = json.loads(conv.read_text())
        src = conv.parent / "sources"
        size = sum(f.stat().st_size for f in src.glob("*.fof.txt")) / 1e9
        print(f"{what}: {c['n_density']} density files ({c['grid']}³, linked + loaded with tools21cm), "
              f"{c['s_per_density']:.2f} s each; {c['n_sources']} source files, {c['s_per_source_file']:.2f} s each, "
              f"{size:.1f} GB of text")"""),
md("""### E2: where the post-processing runs

**Status: decided.** The density grids are made in-situ by pkdgrav3 (`add_analysis` hook, < 1 s
per step at 512³, D2), which avoids writing a 1024³+ snapshot per output. The halo lists come
from pkdgrav3's own FoF. The conversion to pyC2Ray's file layout costs ~0.4 s per density output
and ~1.5 s per halo file at 1024³, negligible next to the N-body run, and can run anywhere after
the simulation (login node or the `cpu` partition)."""),
md("""### E3: pyC2Ray run on the converted output

**Status: done.** `pyc2ray_pipeline_test.py` runs pyC2Ray's `C2Ray_fstar` unchanged (parameters of
`examples/fstar_simulation`) on the converted files, 2 pyC2Ray steps per slice, one GH200:
- `arrhenius_E.sh`: first plumbing test, one slice at z = 5.04 → 5.0 (D1 density, sources from the
  256³ B4 run, since the D1 catalogues are corrupted);
- `arrhenius_E3.sh [FIRST LAST]`: density *and* haloes of D1b, from pkdgrav3 step 20 (z = 18) on,
  one slice per pkdgrav3 step (≈ 10.8 Myr), aimed at step 109 (z = 5). The run (job 5846437)
  reached slice 75 (z = 5.54, ⟨x_HII⟩ = 0.82) in its 16 h limit and was not continued: the
  remaining 14 slices would take ~70 h more.

**The cost per slice follows the ionized fraction, not the number of sources**: from slice 50 to
75 the sources grow by 65 % (0.56 → 0.92 million) but the time per slice by 20× (330 s → 6500 s),
about +15 % per slice once ⟨x_HII⟩ > 0.5. Likely cause: in ionized regions the rays from each source travel
much further before they are absorbed, and C2Ray needs more iterations to converge. For a
production run (#45) the end of reionization dominates the RT cost, and that is where the
settings that limit the ray length (`r_RT`/max. distance, source merging) matter most.

The source model and its parameters are the fstar example's, not calibrated for this box: the
history shows the pipeline works end to end and what a slice costs, not a reionization prediction."""),
code("""def slices(d):
    f = RUNS / "E" / d / "pipeline.log"
    pat = re.compile(r"SLICE (\\d+): step (\\d+), z ([\\d.]+) -> ([\\d.]+), (\\d+) sources, <x_HII> = ([-+.\\deE]+), elapsed (\\d+)")
    rows = [m.groups() for m in map(pat.match, f.read_text().splitlines()) if m] if f.exists() else []
    return np.array(rows, float) if rows else None

e3 = next((a for a in (slices(d) for d in ("d_halo_20_109", "d_halo_20_60")) if a is not None and len(a) > 7), None)
if e3 is not None:
    k, step, zi, zf, nsrc, xh, el = e3.T
    dt = np.diff(np.concatenate([[0], el]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    a1.semilogy(zf, xh, color=C[0]); a1.invert_xaxis()
    a1.set_xlabel("redshift z"); a1.set_ylabel("volume-averaged ionized fraction")
    a1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    a1.set_title("E3: pyC2Ray on pkdgrav3 D1b output", loc="left", color=TEXT)
    a2.semilogy(xh, dt, "o", color=C[0], ms=4)
    a2.set_xlabel("volume-averaged ionized fraction at the end of the slice"); a2.set_ylabel("wall time per slice (2 steps) [s]")
    a2.set_yticks([t for t in (20, 50, 100, 200, 500, 1000, 2000, 5000) if t < 2 * dt.max()])
    a2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}")); a2.yaxis.set_minor_formatter(plt.NullFormatter())
    for i in (0, 20, 40, 60, len(dt) - 1):
        a2.annotate(f"{nsrc[i] / 1e3:.0f}k sources" if nsrc[i] >= 1e3 else f"{nsrc[i]:.0f} sources", (xh[i], dt[i]), textcoords="offset points", xytext=(6, -10), fontsize=8, color=TEXT)
    a2.set_title("cost per slice vs. ionized fraction, 256³ mesh, 1 GH200", loc="left", color=TEXT)
    plt.tight_layout(); plt.show()
    print(f"{len(k)} slices, z = {zi[0]:.2f} -> {zf[-1]:.2f}, {el[-1] / 3600:.2f} h on one GH200; "
          f"last slice {nsrc[-1]:.0f} sources, {dt[-1]:.0f} s, <x_HII> = {xh[-1]:.3f}")

for d, what in (("pipeline_test", "E: D1 density at z = 5.037 -> 5.0, B4 z = 5 haloes"),
                ("d_halo", "E3: D1b density and haloes, z = 18.0 -> 14.5")):
    plog = RUNS / "E" / d / "pipeline.log"
    if plog.exists():
        lines = plog.read_text().splitlines()
        print(f"pyC2Ray on pkdgrav3 output (1 GH200, 256³ mesh), {what}:")
        for l in lines:
            if l.startswith("SLICE"):
                print("  " + l)
        print("  " + next((l for l in lines if l.startswith("PIPELINE OK")), "no PIPELINE OK line: see the log"))"""),

# ---------------------------------------------------------------- F
md("""## F: resource estimates"""),
md("""### F1: production configurations

**Status: projection from measured rates.** Measured end to end (D1b): 1024³ in 100 Mpc/h, θ switch,
FoF and halo catalogues at every step, 256³ density grids, z = 150 → 5 in 109 steps: **4.3 GPU-h**
on one node (gravity 72 %, FoF 9 %), 10 GB of halo catalogues and 6.3 GB of grids. C1 shows that
the per-step cost and the scaling at z ≈ 6 equal those at z ≈ 20, so the rates below hold for the
whole run. Memory: the host memory
per particle measured at 1024³ in B2, against the memory Slurm lets a job use per node:
`RealMemory` = 485,854 MiB, the LPDDR5X only (pkdgrav3 reports 858 GB per node because it also
counts the HBM, which a job cannot allocate). Cost: the best B2 layout (θ = 0.7, per node), times
the θ-switch factor from B4 at 512³, ideal scaling, 100 steps, no outputs (D measures those). C1
shows how far multi-node runs are from ideal."""),
code("""if B1 and B2:
    r = B2["records"][best]
    ns_node = 1e9 * med[best] / r["n_particles"]               # per node (4 GPUs), theta 0.7
    bpp = sum(r["max_rss_gb_per_rank"]) * 2**30 / r["n_particles"]
    node_mem = 485854 * 2**20
    f = globals().get("SWITCH_COST", 1.0)
    print(f"per node: {ns_node:.1f} ns/particle/step (θ = 0.7), × {f:.2f} for the θ switch; "
          f"host memory {bpp:.0f} B/particle; usable {node_mem / 1e9:.0f} GB per node\\n")
    print(f"{'run':20s} {'particles':>10s} {'min nodes':>9s} {'GPU-h, 100 steps, θ switch':>27s}")
    for n, L in ((1024, 100), (2048, 100), (4096, 100), (4096, 200)):
        Np = n**3
        nodes = int(np.ceil(Np * bpp / node_mem))
        gpuh = Np * 100 * ns_node * f * 1e-9 * 4 / 3600
        print(f"{n}³ L = {L} Mpc/h  {Np:10.2e} {nodes:9d} {gpuh:27.0f}")"""),
md("""### F2: combined N-body + pyC2Ray estimate

**Status: projection from measured rates** (model in the cells below). No
production setup is run; each part is a scaling relation calibrated on a measurement.

- **pkdgrav3**: D1b (4.3 GPU-h for 1024³, z = 150 → 5 with FoF and grids at every step) times the
  number of particles, divided by the C2 weak-scaling efficiency (0.93) on more than one node.
- **pyC2Ray**: one slice per pkdgrav3 step (89 slices, z = 18 → 5, 2 pyC2Ray steps each) as in E3.
  Per slice t = c · n_src · n_iter · R³ + o · n_iter, with
  - n_src the *occupied mesh cells* (pyC2Ray sums the haloes per cell): counted from the D1b halo
    catalogues for each mesh (first cell below; matches the E3 log to one source). Twice/8× finer
    mass resolution: extrapolated with the local slope of occupied cells vs. minimum halo mass
    (10 vs. 20 particles), capped at the number of cells: a rough, likely high estimate;
  - R the ray radius in cells: the Worseck+14 mean free path pyC2Ray uses (26 cells at z > 8,
    73 at z = 5.5, 130 at z = 5 on the 256³ mesh), capped at 0.58 N (rays fill the box);
  - c, o fitted to E3 (2 % median error per slice); n_iter as measured in E3, 15 per slice after
    slice 75;
  - other meshes from the pyC2Ray benchmark (#45): per-source time vs. mesh (B1) and the largest
    source batch that fits in the 96 GB of a GH200 (B4: 128 at 256³, 64 at 512³, 8 at 1024³);
    o scales with N³;
  - several GPUs: sources split over the GPUs at 95 % efficiency (pyC2Ray C2, R = 30), plus the
    per-iteration overhead and MPI reduction, which do not shrink.

**Units caveat.** pyC2Ray's base class takes `Grid: boxsize` as comoving Mpc (log: "Simulation
Box size (comoving Mpc)"), while the parameter file says Mpc/h and `c2ray_fstar` bins the sources
in Mpc/h. With `boxsize: 100` the ray radius in cells is therefore 1/h = 1.49× too large. The
"consistent units" column uses R in cells for a box of 100 Mpc/h = 149 cMpc: the raytracing
cost drops by h³ ≈ 0.3. To be raised in pyC2Ray."""),
code("""# Sources for other meshes and mass resolutions. pyC2Ray (c2ray_fstar) sums the haloes into mesh
# cells (utils.other_utils.bin_sources, on N + 1 bins), so a "source" is an occupied cell. Counted
# here from the D1b halo catalogues (positions rPot, as in to_pyc2ray.py) for every step, meshes
# 128/256/512 and minimum halo sizes of 10, 20, 40, 80 particles. Reading the catalogues (~10 GB)
# takes ~10 min, so the counts are saved next to the D1b pyC2Ray input and reused.
import sys
sys.path.insert(0, "pkdgrav3/benchmark_scripts")
from read_fofstats import read_fofstats

D1B = RUNS / "D" / "5836347" / "N1024_halo"
OCC = D1B / "pyc2ray_input" / "occupied_cells.json"
if not OCC.exists() and any(D1B.glob("bench.00109.fofstats.*")):
    occ = {"meshes": [128, 256, 512], "nmin": [10, 20, 40, 80], "steps": [], "haloes": [], "cells": {}}
    for s in range(20, 110):
        g = read_fofstats(str(D1B / f"bench.{s:05d}"))
        x = (np.asarray(g["rPot"], float) + 0.5) % 1.0
        occ["steps"].append(s); occ["haloes"].append(int(len(g)))
        for nmin in occ["nmin"]:
            m = g["nDM"] >= nmin
            for N in occ["meshes"]:
                M = N + 1
                i = np.floor(x[m] * M).astype(np.int64).clip(0, M - 1)
                occ["cells"].setdefault(f"{N}_{nmin}", []).append(int(np.unique((i[:, 0] * M + i[:, 1]) * M + i[:, 2]).size))
    OCC.write_text(json.dumps(occ))
if OCC.exists():
    occ = json.loads(OCC.read_text())
    st = np.array(occ["steps"]); cells = {k: np.array(v, float) for k, v in occ["cells"].items()}
    print("pyC2Ray sources (occupied cells) at z = 5 for haloes with at least 10 / 80 particles:")
    for N in occ["meshes"]:
        print(f"  {N}³ mesh: {cells[f'{N}_10'][-1]:9.0f} / {cells[f'{N}_80'][-1]:8.0f}")"""),
code("""# Cost model of the pyC2Ray part. Per slice (2 pyC2Ray steps): t = c * n_src * n_iter * R^3 + o * n_iter
A_MFP, ETA, Z1, ETA1 = 210.0, -9.0, 6.0, 9.0   # Worseck+14 parameters in pyc2ray_d_halo.yml

def mfp(z):
    # mean free path [cMpc], as pyc2ray.sinks_model.mfp_Worseck2014
    return A_MFP * ((1 + z) / 5.0) ** ETA * (1 + ((1 + z) / (1 + Z1)) ** ETA1)

def e3_slices(log):
    # per E3 slice: step, z_start, z_end, sources, <x_HII>, wall [s], iterations, R [cells]
    rows, its, Rs, prev = [], [], [], 0
    pat = re.compile(r"SLICE (\\d+): step (\\d+), z ([\\d.]+) -> ([\\d.]+), (\\d+) sources, <x_HII> = ([-+.\\deE]+), elapsed (\\d+)")
    for l in Path(log).read_text().splitlines():
        if m := re.search(r"convergence reached after (\\d+) ray-tracing", l):
            its.append(int(m.group(1)))
        if m := re.search(r"corresponds to ([\\d.]+) grid cells", l):
            Rs.append(float(m.group(1)))
        if m := pat.match(l):
            k, s, zi, zf, n, x, el = m.groups()
            R = np.mean(Rs[-3:-1]) if len(Rs) >= 3 else Rs[0]   # R of the two steps of this slice
            rows.append((int(s), float(zi), float(zf), int(n), float(x), int(el) - prev, sum(its), R))
            prev, its = int(el), []
    return np.array(rows, float)

def fit(sl, nmin_src=1e4):
    # least squares t = c * n * I * R^3 + o * I over the slices with more than nmin_src sources
    s, zi, zf, n, x, dt, I, R = sl.T
    m = n > nmin_src
    (c, o), *_ = np.linalg.lstsq(np.column_stack([n[m] * I[m] * R[m] ** 3, I[m]]), dt[m], rcond=None)
    return c, o

def project(sl, src, steps, zs, N, L, c, o, iters_late=15, h=None):
    # raytracing and overhead time [s] of all slices on one GPU; R as pyC2Ray computes it (box size
    # taken as cMpc), or with the box in Mpc/h converted to cMpc when h is given; R capped at 0.58 N
    I_meas = {int(a): b for a, b in zip(sl[:, 0], sl[:, 6])}
    rt = oh = 0.0
    for s, n in zip(steps, src):
        if s + 1 not in zs:
            break
        R = min(mfp(0.5 * (zs[s] + zs[s + 1])) * N / (L / h if h else L), 0.58 * N)
        I = I_meas.get(s, iters_late)
        rt += c * n * I * R ** 3
        oh += o * I * (N / 256) ** 3
    return rt, oh

def mass_extrapolate(c10, c20, factor, Ncells):
    # occupied cells for haloes `factor` times lighter: local power law through 10 and 20 particles
    slope = np.log(np.maximum(c10, 1) / np.maximum(c20, 1)) / np.log(2.0)
    return np.minimum(c10 * factor ** slope, Ncells)

E3D = RUNS / "E" / "d_halo_20_109"
PYC = Path("../benchmark_results/arrhenius")   # pyC2Ray benchmark (#45)
if (E3D / "pipeline.log").exists() and OCC.exists():
    sl = e3_slices(E3D / "pipeline.log")
    c, o = fit(sl)
    zs = {int(a): b for a, b in np.loadtxt(E3D / "input" / "redshift_checkpoints.txt")}
    def pyc(test):
        return [r for f in sorted((PYC / test).glob("*.json")) for r in json.loads(f.read_text())["records"]]
    def tps(recs, **k):
        return next(r["time_per_source_s"] for r in recs if all(r[a] == b for a, b in k.items()))
    b1, b4 = pyc("B1_grid_size"), pyc("B4_batch_size")
    # per-source raytracing time relative to the E3 setting (256^3, batch 128), R = 30, 10^4 sources
    ref = tps(b4, mesh_size=256, radius="30", num_sources=10000, batch_size=128)
    batch = {256: 128, 512: 64}
    cf = {256: 1.0,
          512: tps(b4, mesh_size=256, radius="30", num_sources=10000, batch_size=64) / ref
               * tps(b1, mesh_size=512, radius="30", num_sources=10000) / tps(b1, mesh_size=256, radius="30", num_sources=10000)}
    print(f"E3 fit: c = {c:.3g} s per (source · iteration · cell³), o = {o:.2f} s per iteration; "
          f"cost factor 512³ mesh (batch 64) vs. 256³ (batch 128): {cf[512]:.2f}")
    print(f"ray radius on the 256³ mesh: z = 10: {mfp(10) * 2.56:.0f}, z = 6: {mfp(6) * 2.56:.0f}, z = 5: {mfp(5) * 2.56:.0f} cells\\n")

    Ncfg = [("1024³, 100 Mpc/h, RT 256³ (E3)", 1024, 100, 256, cells["256_10"]),
            ("1024³, 100 Mpc/h, RT 512³", 1024, 100, 512, cells["512_10"]),
            ("2048³, 100 Mpc/h, RT 256³", 2048, 100, 256, mass_extrapolate(cells["256_10"], cells["256_20"], 8, 257**3)),
            ("2048³, 100 Mpc/h, RT 512³", 2048, 100, 512, mass_extrapolate(cells["512_10"], cells["512_20"], 8, 513**3)),
            ("4096³, 200 Mpc/h, RT 512³", 4096, 200, 512, 8 * mass_extrapolate(cells["256_10"], cells["256_20"], 8, 257**3))]
    P, EFF, H = 16, 0.95, 0.67
    hdr = (f"{'configuration':31s} {'sources z=5':>11s} {'N-body':>7s} {'RT, 1 GPU':>10s} {'RT wall, 16 GPUs':>17s} "
           f"{'total':>7s} {'total, consistent units':>24s}")
    print(hdr); print(" " * 44 + "[GPU-h]  [GPU-h]   [h]" + " " * 15 + "[GPU-h]  [GPU-h]")
    for name, npart, L, N, src in Ncfg:
        nb = 4.3 * (npart / 1024) ** 3 / (0.93 if npart > 1024 else 1.0)
        out = []
        for h in (None, H):
            rt, oh = project(sl, src, st, zs, N, L, c * cf[N], o, h=h)
            comm = 0.25 * (N / 256) ** 3 * sl[:, 6].mean() * len(src) / 3600   # MPI reduce per iteration
            wall = rt / (P * EFF) / 3600 + oh / 3600 + comm
            out.append((rt / 3600, wall, nb + P * wall))
        (rt1, wall, tot), (_, _, tot_c) = out
        print(f"{name:31s} {src[-1]:11.3g} {nb:7.0f} {rt1:10.0f} {wall:17.1f} {tot:7.0f} {tot_c:24.0f}")
    print("\\nRT 1 GPU: raytracing only, one GH200. Totals: N-body + pyC2Ray on 16 GPUs (4 nodes).")
    print("1024³ RT mesh: not possible in practice (94.5 GB of GPU memory already at batch 8, ~10× slower per source).")"""),
md("""Reading the table:

- The radiative transfer, not the N-body run, sets the cost: for 1024³ in 100 Mpc/h the
  pyC2Ray run costs ~20× the pkdgrav3 run. Its cost scales with the number of occupied cells
  times R³, so the mesh resolution enters twice (more occupied cells and R in cells ∝ N), and
  the last ~15 slices (z < 6, where the mean free path grows quickly) take most of the time.
- The choices that matter most for an allocation request are therefore the RT mesh and the
  mean-free-path model / maximum ray radius (and the units issue above), more than the N-body
  resolution.
- Several GPUs shorten the wall time almost ideally (the raytracing is split by source), so the
  GPU-hours barely depend on the GPU count."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
ap = argparse.ArgumentParser()
ap.add_argument("--kernel", default="python3", help="Jupyter kernel to execute with")
args = ap.parse_args()
out = NBODY / "pkdgrav3_benchmarks_arrhenius.ipynb"
NotebookClient(nb, timeout=300, kernel_name=args.kernel, resources={"metadata": {"path": str(NBODY)}}).execute()
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, out)
errors = [o for c in nb.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
print("written", out, "errors:", len(errors))
