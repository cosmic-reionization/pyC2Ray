"""Run one pkdgrav3 benchmark and write its result file.

Writes a .par file from the common setup plus overrides, launches pkdgrav3 (directly, or
under a launcher such as srun), samples GPU memory with nvidia-smi while it runs, parses
pkdgrav3's per-step timers (.timing), redshifts (.log) and stdout, and writes

    benchmark_results/<system>/<test>/<test>_<slurm job id>.json

Several runs of one job go into the same file (appended to "records"). Example:

    python benchmark_scripts/pkdbench.py --test B1 --label N256 --set nGrid=256
    python benchmark_scripts/pkdbench.py --test smoke --label srun4 \
        --launcher "srun -n 4 --cpus-per-task=72 --gpus-per-task=1" --set nGrid=256 nSteps=10
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import socket
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH_DIR = HERE.parent

# Common setup (Giri+24 cosmology, L = 100 Mpc/h, z = 150 -> 5). Values are Python
# expressions, as in a pkdgrav3 .par file.
COMMON = {
    "dBoxSize": "100",
    "nGrid": "256",
    "iLPT": "2",
    "iSeed": "314159265",
    "dRedFrom": "150",
    "dRedTo": "5",
    "nSteps": "100",
    "achTfFile": '"euclid_z0_transfer_combined.dat"',
    "h": "0.67",
    "dOmega0": "0.32",
    "dLambda": "0.68",
    "dSigma8": "0.83",
    "dSpectral": "0.96",
    "bComove": "True",
    "bPeriodic": "True",
    "bEwald": "True",
    "bOverwrite": "True",
    # Benchmarks B/C time the simulation itself: no snapshots, groups or P(k) unless set
    "iOutInterval": "0",
    "iCheckInterval": "0",
    "bFindGroups": "False",
    "nGridPk": "0",
}
TF_FILE = Path(os.environ.get("PKD_TF_FILE", BENCH_DIR / "benchmark_scripts" / "euclid_z0_transfer_combined.dat"))


def _run(cmd, cwd=None):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=False, cwd=cwd).stdout
    except OSError:
        return ""


def _git(src):
    if not src or not Path(src).is_dir():
        return {}
    g = lambda *a: _run(["git", "-C", str(src), *a]).strip()
    return {
        "path": str(src),
        "commit": g("rev-parse", "--short=8", "HEAD"),
        "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
        "describe": g("describe", "--tags", "--always"),
        "dirty": bool(g("status", "--porcelain", "--untracked-files=no")),
    }


def _conda_env():
    prefix = os.environ.get("CONDA_PREFIX", "")
    explicit = _run(["conda", "list", "--explicit"]) if prefix else ""
    return {
        "prefix": prefix,
        "name": os.environ.get("CONDA_DEFAULT_ENV", ""),
        "explicit_sha256": hashlib.sha256(explicit.encode()).hexdigest()[:16] if explicit else "",
        "mpich": next((l.split("/")[-1] for l in explicit.splitlines() if "/mpich-" in l), ""),
        "cuda": next((l.split("/")[-1] for l in explicit.splitlines() if "/cuda-version-" in l), ""),
    }


def _cpu_model():
    out = _run(["lscpu"])
    m = re.search(r"Model name:\s*(.+)", out)
    return m.group(1).strip() if m else platform.processor()


def metadata():
    env = os.environ.get
    smi = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    return {
        "system": env("BENCH_SYSTEM") or env("SLURM_CLUSTER_NAME") or socket.gethostname(),
        "build": env("BENCH_BUILD", ""),
        "hostname": socket.gethostname(),
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "slurm": {
            k: env("SLURM_" + k.upper(), "")
            for k in ("job_id", "cluster_name", "job_partition", "job_nodelist", "job_num_nodes",
                      "gpus_on_node", "cpus_per_task", "ntasks", "mem_per_node", "mem_per_cpu")
        },
        "slurm_job_id": env("SLURM_JOB_ID", ""),
        "gpu": [l.strip() for l in smi.splitlines() if l.strip()],
        "cpu": _cpu_model(),
        "cpu_arch": platform.machine(),
        "pkdgrav3": {**_git(env("PKDGRAV3_SRC")), "exe": env("PKDGRAV3_EXE", "")},
        "conda": _conda_env(),
        "benchmark_setup": _git(BENCH_DIR),  # pyC2Ray checkout holding these scripts
    }


# ----------------------------------------------------------------------------
# Parsing pkdgrav3 output
# ----------------------------------------------------------------------------
def parse_timing(path):
    """Per-step accumulated timers: {"step": [...], "Gravity": [...], ...}."""
    cols, rows = None, []
    if not path.exists():
        return {}
    for line in path.read_text().splitlines():
        if line.startswith("# Step"):
            cols = line[2:].split()
        elif line.strip() and cols:
            rows.append([float(x) for x in line.split()])
    out = {c: [r[i] for r in rows] for i, c in enumerate(cols or [])}
    if "Step" in out:
        out["step"] = [int(s) for s in out.pop("Step")]
    return out


def parse_log(path):
    """Time and redshift of each logged step (columns 0 and 1 of the .log file)."""
    if not path.exists():
        return {}
    rows = [l.split() for l in path.read_text().splitlines() if l.strip() and not l.startswith("#")]
    return {"time": [float(r[0]) for r in rows], "z": [float(r[1]) for r in rows]}


def parse_stdout(text):
    num = r"([-+0-9.eE]+)"
    out = {}
    tiles = re.findall(rf"Total tiles processed: {num}, on the GPU: {num}", text)
    if tiles:
        out["tiles_total"] = sum(float(a) for a, _ in tiles)
        out["tiles_gpu"] = sum(float(b) for _, b in tiles)
    gf = re.findall(rf"Gflops: CPU:{num},{num} GPU:{num},{num}\s+Gflop: CPU:{num},{num} GPU:{num},{num}", text)
    if gf:
        out["gflops_gpu"] = [float(g[2]) for g in gf]
        out["gflop_gpu"] = [float(g[6]) for g in gf]
        out["gflop_cpu"] = [float(g[4]) + float(g[5]) for g in gf]
    m = re.search(r"Particles: (\d+) bytes \(persistent\) \+ (\d+) bytes \(ephemeral\) , Nodes: (\d+) bytes", text)
    if m:
        out["bytes_per_particle"] = {"persistent": int(m[1]), "ephemeral": int(m[2]), "node": int(m[3])}
    m = re.search(r"Memory Models: (.+)", text)
    if m:
        out["memory_models"] = m[1].split()
    m = re.findall(r"hwloc: core \d+ \(\d+ PUs\) reserved for the MPI thread; (\d+) workers pinned", text)
    if m:
        out["worker_threads_per_rank"] = [int(x) for x in m]
    rss = re.findall(r"Maximum resident set size \(kbytes\): (\d+)", text)
    if rss:
        out["max_rss_gb_per_rank"] = [int(x) / 1024**2 for x in rss]
    for key, pat in (("ic_noise_s", r"Generating primordial noise\s+\.\.\. ([0-9.]+) secs"),):
        out[key] = [float(x) for x in re.findall(pat, text)]
    out["finished"] = bool(re.search(r"Exit status: 0", text)) and "Elapsed" in text
    return out


# ----------------------------------------------------------------------------
def gpu_sampler(path):
    """Background nvidia-smi sampling every 0.5 s: used memory (MiB) and utilisation per GPU,
    and which processes run on which GPU (<path stem>_apps.csv)."""
    if not shutil.which("nvidia-smi"):
        return []
    q = ["--format=csv,noheader,nounits", "-lms", "500"]
    apps = Path(path).with_name(Path(path).stem + "_apps.csv")
    return [
        subprocess.Popen(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", *q],
                         stdout=open(path, "w"), stderr=subprocess.DEVNULL),
        subprocess.Popen(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,used_memory", *q],
                         stdout=open(apps, "w"), stderr=subprocess.DEVNULL),
    ]


def gpu_peak(path):
    peak, util = {}, {}
    for line in Path(path).read_text().splitlines() if Path(path).exists() else []:
        try:
            i, mem, u = (int(x) for x in line.split(","))
        except ValueError:
            continue
        peak[i] = max(peak.get(i, 0), mem)
        util.setdefault(i, []).append(u)
    bus = {}
    smi = _run(["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"])
    for line in smi.splitlines():
        i, b = (x.strip() for x in line.split(","))
        bus[b.lower()] = int(i)
    procs = {}  # pid -> sorted GPU indices it ever used
    apps = Path(path).with_name(Path(path).stem + "_apps.csv")
    for line in apps.read_text().splitlines() if apps.exists() else []:
        f = [x.strip() for x in line.split(",")]
        if len(f) == 3 and f[1].isdigit():
            procs.setdefault(f[1], set()).add(bus.get(f[0].lower(), f[0]))
    return {
        "peak_used_mib": peak,
        "mean_util_pct": {i: sum(v) / len(v) for i, v in util.items()},
        "gpus_per_process": {pid: sorted(g) for pid, g in procs.items()},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True, help="test name, e.g. B1 (results subfolder)")
    ap.add_argument("--label", required=True, help="run label within the job, e.g. N256")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override/add .par entries")
    ap.add_argument("--launcher", default="", help='launch prefix, e.g. "srun -n 4 ..." (default: run directly)')
    ap.add_argument("--timeout", type=float, default=0, help="kill the run after this many seconds (0: none)")
    ap.add_argument("--append", default="", help="Python file appended to the .par (e.g. in-situ analysis)")
    ap.add_argument("--keep-outputs", action="store_true", help="also keep snapshots in the run directory")
    ap.add_argument("--expect-steps", type=int, default=0,
                    help="stop the run 300 s after this step is in bench.timing (pkdgrav3 can hang at exit; default: nSteps)")
    ap.add_argument("--n-particles", type=int, default=0,
                    help="particle count when nGrid is dropped (e.g. --set nGrid= achInFile=...)")
    args = ap.parse_args()

    par = dict(COMMON)
    for kv in args.set:
        k, v = kv.split("=", 1)
        if v == "":          # KEY= drops the entry (e.g. nGrid= to start from achInFile)
            par.pop(k, None)
        else:
            par[k] = v
    par.setdefault("achOutName", '"bench"')
    par["achOutName"] = '"bench"'

    job = os.environ.get("SLURM_JOB_ID", "nojob")
    run_dir = Path(os.environ.get("PKD_RUN_ROOT", BENCH_DIR / "runs")) / args.test / job / args.label
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(TF_FILE, run_dir / TF_FILE.name)
    # pkdgrav3's accuracy helpers, so --set dTheta="classic_theta_switch()" works
    head = "from accuracy import classic_theta_switch, classic_replicas_switch\n"
    tail = Path(args.append).read_text() if args.append else ""
    (run_dir / "bench.par").write_text(head + "".join(f"{k} = {v}\n" for k, v in par.items()) + tail)

    if not args.expect_steps:   # default: the last step of the schedule (nSteps or a list of them)
        try:
            ns = eval(par.get("nSteps", "0"))
            args.expect_steps = int(sum(ns) if isinstance(ns, (list, tuple)) else ns)
        except Exception:
            pass
    exe = os.environ["PKDGRAV3_EXE"]
    cmd = shlex.split(args.launcher) + ["/usr/bin/time", "-v", exe, "bench.par"]
    print(f"[{args.test}/{args.label}] {' '.join(cmd)}  (in {run_dir})", flush=True)

    smi = gpu_sampler(run_dir / "gpu_mem.csv")
    t0 = time.perf_counter()
    with open(run_dir / "run.log", "w") as log:
        proc = subprocess.Popen(cmd, cwd=run_dir, stdout=log, stderr=subprocess.STDOUT)
        timed_out = hung = False
        done_at = None
        while True:
            try:
                rc = proc.wait(timeout=10)
                break
            except subprocess.TimeoutExpired:
                pass
            now = time.perf_counter()
            timed_out = bool(args.timeout) and now - t0 > args.timeout
            if args.expect_steps and not timed_out:
                steps = parse_timing(run_dir / "bench.timing").get("step", [])
                if steps and steps[-1] >= args.expect_steps:
                    done_at = done_at or now
                    hung = now - done_at > 300   # all steps done (and a final output written), no exit
            if timed_out or hung:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                rc = proc.returncode
                break
    wall = time.perf_counter() - t0
    for p in smi:
        p.terminate()

    stdout = (run_dir / "run.log").read_text(errors="replace")
    timing = parse_timing(run_dir / "bench.timing")
    zlog = parse_log(run_dir / "bench.log")
    info = parse_stdout(stdout)
    n = int(eval(par["nGrid"])) ** 3 if "nGrid" in par else args.n_particles
    steps_done = len(timing.get("step", []))
    total_timers = [sum(v[i] for k, v in timing.items() if k != "step") for i in range(steps_done)]
    record = {
        "label": args.label,
        "exe": exe,
        "build": os.environ.get("BENCH_BUILD", ""),
        "params": par,
        "launcher": args.launcher,
        "append": args.append,
        "n_particles": n,
        "returncode": rc,
        "timed_out": timed_out,
        "hung_at_exit": hung,   # all expected steps done, then stopped (pkdgrav3 did not exit)
        "wall_s": wall,
        "steps_done": steps_done,
        "z_reached": zlog["z"][-1] if zlog.get("z") else None,
        "timing": timing,
        "step_total_s": total_timers,
        "log": zlog,
        "gpu_mem": gpu_peak(run_dir / "gpu_mem.csv"),
        **info,
        "run_dir": str(run_dir),
    }
    if steps_done:
        record["ns_per_particle_step_mean"] = 1e9 * sum(total_timers[1:] or total_timers) / max(1, len(total_timers[1:] or total_timers)) / n

    out = BENCH_DIR / "benchmark_results" / os.environ.get("BENCH_SYSTEM", "local") / args.test / f"{args.test}_{job}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(out.read_text()) if out.exists() else {"test": args.test, "metadata": metadata(), "records": []}
    data["records"] = [r for r in data["records"] if r["label"] != args.label] + [record]
    out.write_text(json.dumps(data, indent=1))

    if not args.keep_outputs:  # delete snapshots, keep P(k) and FoF statistics
        for f in run_dir.glob("bench.[0-9]*"):
            if not (f.name.endswith(".pk") or ".fofstats" in f.name):
                f.unlink()
    status = "TIMEOUT" if timed_out else ("OK" if rc == 0 else "OK (hung at exit, stopped)" if hung else f"FAILED rc={rc}")
    print(f"[{args.test}/{args.label}] {status}: wall {wall:.1f} s, {steps_done} steps, z = {record['z_reached']}, "
          f"GPU tiles {info.get('tiles_gpu', 0):.3g}/{info.get('tiles_total', 0):.3g}, "
          f"peak GPU mem {record['gpu_mem']['peak_used_mib']} MiB, "
          f"GPUs per process {record['gpu_mem']['gpus_per_process']} -> {out.relative_to(BENCH_DIR)}", flush=True)
    return 0 if (rc == 0 or hung) and not timed_out else 1


if __name__ == "__main__":
    raise SystemExit(main())
