#!/bin/bash
# Theme H: scib-metrics evaluation of every finished leaf, one process per (target, replicate), resumable (only missing rows computed).
#   bash run_scib_eval.sh [tag] [inputs_dir] [root] [student_regime root] [targets...]   (defaults: native benchmark)
cd "$(dirname "$0")"
TAG=${1:-native}; IN=${2:-/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs}; ROOT=${3:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
SR=${4:-$ROOT/student_regime}; shift 4 2>/dev/null
TARGETS=${*:-MDD DLPFC_Anderson Midbrain_Adams DLPFC_Ma PFC_Zhu}
REPS=${REPS:-0 1 2}; P=${P:-4}; EXTRA=${EXTRA:-}
LOGS=/home/mcb/users/dmannk/scMultiCLIP/outputs/batch_benchmark/$TAG/logs; mkdir -p $LOGS
export MKL_THREADING_LAYER=GNU OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 NUMBA_NUM_THREADS=3 CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu \
       XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=3" PYTHONNOUSERSITE=1
for r in $REPS; do for t in $TARGETS; do echo "$t $r"; done; done | \
  xargs -P $P -L 1 bash -c 'echo "$(date +%T) start $0 $1"; '"$HOME"'/.conda/envs/eclare_env/bin/python -u scib_eval.py --targets $0 --reps $1 --tag '"$TAG"' --inputs_dir '"$IN"' --root '"$ROOT"' --sr '"$SR"' '"$EXTRA"' > '"$LOGS"'/$0_$1.log 2>&1; echo "$(date +%T) end $0 $1 (exit $?)"'
echo "$(date +%T) all done"
