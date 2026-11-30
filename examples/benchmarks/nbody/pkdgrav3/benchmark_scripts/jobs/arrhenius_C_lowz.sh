#!/bin/bash
#SBATCH -J pkd-C-lowz
#SBATCH -A naiss2026-4-1146-gpu
#SBATCH -p gpu
#SBATCH --exclusive --mem=0
#SBATCH --gpus-per-node=4
#SBATCH -o logs/%x-%j.out

# C1 at low z: strong scaling at z ~ 6, where clustering may change the load balance. The
# high-z C runs time steps 1-12 of the 100-step schedule (z = 150 -> 5, theta 0.7); here
#   snap N         run N^3 on the job's nodes to step 80 of that schedule (z = 5.956) and keep
#                  the snapshot (parallel write, one file per writer)
#   restart N DIR  start from DIR/bench.00080.* on the job's nodes and time 6 steps
#                  (z -> 5.631, steps 81-86 of the same schedule)
#   dry            128^3: snap on 4 ranks, restart on 2 ranks (checks the restart path)
#   full N T       no snapshot: run N^3 straight to step 86 on the job's nodes (timeout T s);
#                  the notebook times steps 81-86. Used for 2048^3, whose ~310 GB snapshot
#                  does not fit in the project's disk quota.
# One rank per GH200, system MPICH (sysmpi.sh), cxil_map failures retried as in arrhenius_C.sh.
#   sbatch -N 1  -t 01:30:00 benchmark_scripts/jobs/arrhenius_C_lowz.sh snap 1024
#   sbatch -N 4  -t 00:30:00 benchmark_scripts/jobs/arrhenius_C_lowz.sh restart 1024 <snap dir>
source envs/arrhenius_gh200.sh || { echo "submit from examples/benchmarks/nbody/pkdgrav3"; exit 1; }
nn=$SLURM_JOB_NUM_NODES
Z80=5.9558994045; Z86=5.6308239948
PW=(bParaWrite=True 'achIoPath="{name}.{step:05d}{type}.{i}"')
srun -N $nn -n $nn --ntasks-per-node=1 hostname | sort | tr '\n' ' '; echo
L() { echo "srun -N $nn -n $1 --ntasks-per-node=$(( $1 < 4 ? $1 : 4 )) -c 72 --gpus-per-task=1 --cpu-bind=cores $PWD/benchmark_scripts/sysmpi.sh"; }

bench() {  # label, timeout, launcher, pkdbench args...: retry cxil_map failures
    label=$1; to=$2; launcher=$3; shift 3
    for attempt in 1 2 3; do
        echo "=== $label on $nn nodes, attempt $attempt"
        python benchmark_scripts/pkdbench.py --test C_lowz --label $label --timeout $to --launcher "$launcher" "$@" && return 0
        grep -aq "cxil_map" $PKD_RUN_ROOT/C_lowz/$SLURM_JOB_ID/$label/run.log || return 1
        mv $PKD_RUN_ROOT/C_lowz/$SLURM_JOB_ID/$label $PKD_RUN_ROOT/C_lowz/$SLURM_JOB_ID/$label.cxifail$attempt
    done
    return 1
}
snap() {     # N label timeout launcher
    bench $2 $3 "$4" --keep-outputs --set nGrid=$1 nSteps=80 dRedTo=$Z80 iOutInterval=80 "${PW[@]}"
}
restart() {  # N dir label timeout launcher
    ls $2/bench.00080* >/dev/null || { echo "no snapshot in $2"; return 1; }
    bench $3 $4 "$5" --expect-steps 6 --n-particles $(( $1 * $1 * $1 )) --set nGrid= \
      "achInFile=sorted(__import__('glob').glob('$2/bench.00080*'))" nSteps=6 dRedTo=$Z86
}

case $1 in
  dry)
    snap 128 N128_dry_snap 900 "$(L 4)" || exit 1
    D=$PKD_RUN_ROOT/C_lowz/$SLURM_JOB_ID/N128_dry_snap
    ls -la $D | grep bench.00080
    restart 128 $D N128_dry_r2 900 "$(L 2)" || exit 1
    grep -a -iE "Reading|redshift|^Step" $PKD_RUN_ROOT/C_lowz/$SLURM_JOB_ID/N128_dry_r2/run.log | head -12
    tail -3 $PKD_RUN_ROOT/C_lowz/$SLURM_JOB_ID/N128_dry_r2/bench.log ;;
  snap)
    snap $2 N${2}_snap $3 "$(L $((4 * nn)))" && du -sh $PKD_RUN_ROOT/C_lowz/$SLURM_JOB_ID/N${2}_snap ;;
  restart)
    restart $2 $3 N${2}_n${nn} 3000 "$(L $((4 * nn)))" ;;
  full)
    bench N${2}_n${nn}_full $3 "$(L $((4 * nn)))" --expect-steps 86 --set nGrid=$2 nSteps=86 dRedTo=$Z86 ;;
  *) echo "usage: $0 dry | snap N TIMEOUT | restart N DIR | full N TIMEOUT"; exit 2 ;;
esac
