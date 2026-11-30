#!/bin/bash
#SBATCH -J bench-E
#SBATCH -A naiss2026-4-1146
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -t 00:45:00
#SBATCH -o logs/%x-%j.out
#SBATCH --gpus-per-node=1

# E: roofline of the ASORA raytracing kernel on one MI250X GCD with rocprofv3
# (rocprof-compute cannot be used on Dardel: its amd-smi call requires the
# render/video groups). Per case three runs of E_roofline_app.py: kernel trace,
# DRAM counters, FP64 instruction counters; then E_roofline.py writes the results.
# Raw profiler output goes to e_profiles/dardel/<job id>/ (not tracked).
source envs/dardel_hip.sh || { echo "submit from examples/benchmarks"; exit 1; }
export PATH=/opt/rocm-7.0.2/bin:$PATH
OUT=e_profiles/dardel/${SLURM_JOB_ID:-local}
CASES=${CASES:-"256:1000:15:1 256:1000:15:8 256:1000:15:64 256:1000:15:256 256:1000:30:1 256:1000:30:8 256:1000:30:64 256:1000:30:256"}
F='allocated\|Deallocating\|selected ID\|GPU Device\|output_stream\|simple_timer'
for c in $CASES; do
    IFS=: read N S R B <<< "$c"
    d=$OUT/${N}_${S}_${R}_${B}
    app="python benchmark_scripts/E_roofline_app.py --mesh-size $N --num-sources $S --radius $R --batch-size $B"
    echo "=== $c ($(date +%T))"
    rocprofv3 --kernel-trace --output-format csv -d $d/trace -o run -- $app 2>&1 | grep -v "$F"
    rocprofv3 --pmc FETCH_SIZE WRITE_SIZE --output-format csv -d $d/mem -o run -- $app 2>&1 | grep -v "$F"
    rocprofv3 --pmc SQ_INSTS_VALU_ADD_F64 SQ_INSTS_VALU_MUL_F64 SQ_INSTS_VALU_FMA_F64 SQ_INSTS_VALU_TRANS_F64 \
        --output-format csv -d $d/flops -o run -- $app 2>&1 | grep -v "$F"
done
python benchmark_scripts/E_roofline.py --profiles $OUT --cases $CASES 2>&1 | grep -v "$F"
