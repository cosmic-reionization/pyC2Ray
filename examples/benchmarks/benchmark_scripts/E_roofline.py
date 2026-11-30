"""E. Roofline characterization of the ASORA raytracing kernel (asora::evolve0D_gpu).

Reads the profiler output written by jobs/<system>_E.sh (one directory per case:
rocprofv3 on AMD, Nsight Compute on NVIDIA) for E_roofline_app.py and writes one result file with, per case: kernel time,
DRAM traffic, FP64 operations, arithmetic intensity, achieved bandwidth and
FP64 rate, compared with the published peaks of the GPU.

Counters (AMD CDNA2, rocprofv3):
  FETCH_SIZE, WRITE_SIZE   DRAM traffic in KiB (per dispatch)
  SQ_INSTS_VALU_{ADD,MUL,FMA,TRANS}_F64
                           FP64 vector instructions per wavefront; FLOPs are
                           64 lanes x (ADD + MUL + TRANS + 2 FMA), an upper
                           bound when lanes are masked off
The trace and the two counter sets come from three separate runs of the same
deterministic application; counters are summed over all evolve0D_gpu dispatches
(warm-up and timed call), and so is the kernel time.

Metrics (NVIDIA, Nsight Compute; one run, <case>/ncu.csv = `ncu --page raw --csv`):
  gpu__time_duration.sum   kernel time per dispatch (with --clock-control none)
  dram__bytes_{read,write}.sum
                           DRAM traffic per dispatch
  smsp__sass_thread_inst_executed_op_{dadd,dmul,dfma}_pred_on.sum
                           FP64 instructions per active thread; FLOPs are
                           ADD + MUL + 2 FMA, exact (masked-off threads are not
                           counted, unlike the AMD upper bound)
  launch__grid_size, sm__warps_active.avg.pct_of_peak_sustained_active
                           blocks per dispatch and achieved occupancy (median)

Usage (on a GPU node, after the profiling runs):
  python benchmark_scripts/E_roofline.py --profiles <dir> [--cases 256:1000:15:8 ...]
"""

import argparse
import collections
import csv
from pathlib import Path

import numpy as np

import common

KERNEL = "evolve0D_gpu"
F64_COUNTERS = ["SQ_INSTS_VALU_ADD_F64", "SQ_INSTS_VALU_MUL_F64", "SQ_INSTS_VALU_FMA_F64", "SQ_INSTS_VALU_TRANS_F64"]

# Published peaks per GPU (one device as seen by HIP/CUDA): DRAM bandwidth [B/s],
# FP64 vector rate [FLOP/s]
PEAKS = {
    "MI250X": {"bandwidth_Bps": 1.6384e12, "fp64_flops": 23.95e12,
               "source": "AMD Instinct MI250X data sheet, per GCD (half of the 2-GCD package)"},
    "H100": {"bandwidth_Bps": 4.0e12, "fp64_flops": 34.0e12,
             "source": "NVIDIA GH200 (H100, 96 GB HBM3) data sheet, FP64 vector"},
}
PEAKS["GH200"] = PEAKS["H100"]  # the GPU name reported on Arrhenius is "NVIDIA GH200 120GB"

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--profiles", required=True, help="directory with one <N>_<src>_<R>_<batch> subdirectory per case")
p.add_argument("--cases", nargs="+", help="N:num_sources:R:batch (default: every subdirectory)")
args = p.parse_args()


def counters(csv_file):
    """Sum of each counter over all dispatches of the raytracing kernel."""
    total = collections.defaultdict(float)
    for row in csv.DictReader(open(csv_file)):
        if KERNEL in row["Kernel_Name"]:
            total[row["Counter_Name"]] += float(row["Counter_Value"])
    return total


NCU_SCALE = {"": 1, "byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "ns": 1e-9, "nsecond": 1e-9,
             "us": 1e-6, "usecond": 1e-6, "ms": 1e-3, "msecond": 1e-3, "s": 1, "second": 1, "inst": 1, "%": 1}


def ncu_metrics(csv_file):
    """Nsight Compute raw page (header, units, one row per profiled dispatch) of the raytracing kernel:
    per-metric lists over the dispatches, in SI units."""
    rows = list(csv.reader(open(csv_file)))
    hdr, units = rows[0], rows[1]
    ik = hdr.index("Kernel Name")
    out = collections.defaultdict(list)
    for row in rows[2:]:
        if KERNEL not in row[ik]:
            continue
        for i, (name, unit) in enumerate(zip(hdr, units)):
            try:
                out[name].append(float(row[i].replace(",", "")) * NCU_SCALE.get(unit, 1))
            except ValueError:
                pass
    return out


def kernel_time(trace_csv):
    t, n = 0.0, 0
    for row in csv.DictReader(open(trace_csv)):
        if KERNEL in row["Kernel_Name"]:
            t += (int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) * 1e-9
            n += 1
    return t, n


meta_gpu = common.metadata()["gpu"] or ""
peaks = next((v for k, v in PEAKS.items() if k in meta_gpu), None)
root = Path(args.profiles)
cases = args.cases or sorted(d.name.replace("_", ":") for d in root.iterdir() if d.is_dir())
records = []
for case in cases:
    N, nsrc, R, batch = case.split(":")
    d = root / case.replace(":", "_")
    rec = {"mesh_size": int(N), "num_sources": int(nsrc), "radius": R, "batch_size": int(batch)}
    if (d / "ncu.csv").exists():  # NVIDIA
        m = ncu_metrics(d / "ncu.csv")
        t, dispatches = sum(m["gpu__time_duration.sum"]), len(m["gpu__time_duration.sum"])
        fl = {k: sum(m[f"smsp__sass_thread_inst_executed_op_{k}_pred_on.sum"]) for k in ("dadd", "dmul", "dfma")}
        flops = fl["dadd"] + fl["dmul"] + 2 * fl["dfma"]
        fetch, write = sum(m["dram__bytes_read.sum"]), sum(m["dram__bytes_write.sum"])
        rec.update({
            "kernel_dispatches": dispatches, "kernel_time_s": t, "dram_fetch_bytes": fetch, "dram_write_bytes": write,
            "f64_instructions": fl, "fp64_flops": flops,
            "arithmetic_intensity": flops / (fetch + write) if fetch + write else None,
            "achieved_bandwidth_Bps": (fetch + write) / t, "achieved_fp64_flops": flops / t,
            "grid_size": float(np.median(m["launch__grid_size"])),
            "warps_active_pct": float(np.median(m["sm__warps_active.avg.pct_of_peak_sustained_active"])),
            "valid": t > 0 and fetch + write > 0,
        })
        if peaks:
            rec["bandwidth_fraction"] = rec["achieved_bandwidth_Bps"] / peaks["bandwidth_Bps"]
            rec["fp64_fraction"] = rec["achieved_fp64_flops"] / peaks["fp64_flops"]
        records.append(rec)
        print(f"{case}: kernel {t:.4f} s over {dispatches} dispatches, DRAM {(fetch + write) / 1e9:.3f} GB, "
              f"{flops / 1e9:.2f} GFLOP, AI {rec['arithmetic_intensity']:.2f} FLOP/B, "
              f"{rec['achieved_bandwidth_Bps'] / 1e9:.1f} GB/s, {rec['achieved_fp64_flops'] / 1e9:.1f} GFLOP/s, "
              f"warps active {rec['warps_active_pct']:.1f} %", flush=True)
        continue
    try:
        t, dispatches = kernel_time(next(d.glob("trace/*kernel_trace.csv")))
        mem = counters(next(d.glob("mem/*counter_collection.csv")))
        fl = counters(next(d.glob("flops/*counter_collection.csv")))
    except StopIteration:
        rec["skipped"] = f"missing profiler output in {d}"
        records.append(rec)
        print(f"{case}: {rec['skipped']}")
        continue
    bytes_dram = (mem["FETCH_SIZE"] + mem["WRITE_SIZE"]) * 1024
    flops = 64 * (fl["SQ_INSTS_VALU_ADD_F64"] + fl["SQ_INSTS_VALU_MUL_F64"] + fl["SQ_INSTS_VALU_TRANS_F64"]
                  + 2 * fl["SQ_INSTS_VALU_FMA_F64"])
    rec.update({
        "kernel_dispatches": dispatches, "kernel_time_s": t,
        "dram_fetch_bytes": mem["FETCH_SIZE"] * 1024, "dram_write_bytes": mem["WRITE_SIZE"] * 1024,
        "f64_instructions": {k: fl[k] for k in F64_COUNTERS}, "fp64_flops": flops,
        "arithmetic_intensity": flops / bytes_dram if bytes_dram else None,
        "achieved_bandwidth_Bps": bytes_dram / t, "achieved_fp64_flops": flops / t,
        "valid": t > 0 and bytes_dram > 0,
    })
    if peaks:
        rec["bandwidth_fraction"] = rec["achieved_bandwidth_Bps"] / peaks["bandwidth_Bps"]
        rec["fp64_fraction"] = rec["achieved_fp64_flops"] / peaks["fp64_flops"]
    records.append(rec)
    print(f"{case}: kernel {t:.4f} s over {dispatches} dispatches, DRAM {bytes_dram / 1e9:.3f} GB, "
          f"{flops / 1e9:.2f} GFLOP, AI {rec['arithmetic_intensity']:.2f} FLOP/B, "
          f"{rec['achieved_bandwidth_Bps'] / 1e9:.1f} GB/s, {rec['achieved_fp64_flops'] / 1e9:.1f} GFLOP/s", flush=True)

common.save_results("E_roofline", {"profiles": str(root), "peaks": peaks, "kernel": KERNEL}, records)
