"""E. Roofline characterization of the ASORA raytracing kernel (asora::evolve0D_gpu).

Reads the rocprofv3 output written by jobs/<system>_E.sh (one directory per case
with a kernel trace, memory counters and FP64 instruction counters of
E_roofline_app.py) and writes one result file with, per case: kernel time,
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

Usage (on a GPU node, after the profiling runs):
  python benchmark_scripts/E_roofline.py --profiles <dir> [--cases 256:1000:15:8 ...]
"""

import argparse
import collections
import csv
from pathlib import Path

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
