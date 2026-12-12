#!/bin/bash
#SBATCH -J bench-hip-E
#SBATCH -A naiss2026-4-1146-gpu
#SBATCH -p gpu
#SBATCH -N 1 --exclusive --mem=0
#SBATCH -t 01:30:00
#SBATCH -o logs/%x-%j.out
#SBATCH --gpus-per-node=4

# HIP build on NVIDIA (envs/arrhenius_hip.sh), otherwise the same as arrhenius_E.sh:
# E: roofline of the ASORA raytracing kernel on one GH200 with Nsight Compute, same cases as
# dardel_E.sh. Per case one run of E_roofline_app.py under ncu, every evolve0D_gpu dispatch with
# kernel time (clocks not locked), DRAM traffic, FP64 instructions and occupancy; then
# E_roofline.py writes the results. Raw profiler output goes to e_profiles/arrhenius_hip/<job id>/
# (not tracked). The cases run four at a time, one per GPU.
source envs/arrhenius_hip.sh || { echo "submit from examples/benchmarks"; exit 1; }
NCU=$(dirname $(which nvcc))/ncu
OUT=e_profiles/arrhenius_hip/${SLURM_JOB_ID:-local}
CASES=${CASES:-"256:1000:15:1 256:1000:15:8 256:1000:15:64 256:1000:15:256 256:1000:30:1 256:1000:30:8 256:1000:30:64 256:1000:30:256"}
METRICS=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,launch__grid_size
METRICS=$METRICS,smsp__sass_thread_inst_executed_op_dadd_pred_on.sum,smsp__sass_thread_inst_executed_op_dmul_pred_on.sum
METRICS=$METRICS,smsp__sass_thread_inst_executed_op_dfma_pred_on.sum,sm__warps_active.avg.pct_of_peak_sustained_active
F='allocated\|Deallocating\|selected ID\|GPU Device\|==PROF=='
$NCU --version | tail -1
i=0
for c in $CASES; do
    IFS=: read N S R B <<< "$c"
    d=$OUT/${N}_${S}_${R}_${B}; mkdir -p $d
    g=$((i % 4)); i=$((i + 1))
    (
      CUDA_VISIBLE_DEVICES=$g taskset -c $((g * 72))-$((g * 72 + 71)) $NCU --kernel-name evolve0D_gpu \
        --clock-control none --metrics $METRICS -f -o $d/ncu \
        python benchmark_scripts/E_roofline_app.py --mesh-size $N --num-sources $S --radius $R --batch-size $B \
        2>&1 | grep -v "$F" | sed "s/^/[$c] /"
      $NCU --import $d/ncu.ncu-rep --page raw --csv > $d/ncu.csv
    ) &
    [ $((i % 4)) -eq 0 ] && wait
done
wait
python benchmark_scripts/E_roofline.py --profiles $OUT --cases $CASES 2>&1 | grep -v "$F"
