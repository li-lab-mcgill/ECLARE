#!/bin/bash
## ensemble_diagnostics.py with one teacher source replaced by its degraded variant (rep 0), for every paired target and source
## usage: bash run_deg_diagnostics.sh <mode: shuf|nomic> <gpu> [<gpu> ...]
HERE=$(cd "$(dirname "$0")" && pwd); MODE=$1; shift
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs} ZS_INPUTS=${ZS_INPUTS:-/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs}
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=~/.conda/envs/eclare_env/bin/python; OUT=$OUTPATH/student_regime/ensemble_diag_$MODE; mkdir -p $OUT
GPUS=("$@"); JOBS=()
for t in DLPFC_Anderson Midbrain_Adams DLPFC_Ma PFC_Zhu; do for s in DLPFC_Anderson Midbrain_Adams DLPFC_Ma PFC_Zhu; do [ $s != $t ] && JOBS+=("$t $s"); done; done
i=0
for job in "${JOBS[@]}"; do
  set -- $job
  [ -f $OUT/batches_$1_0_deg_$2.csv ] && continue
  g=${GPUS[$((i % ${#GPUS[@]}))]}
  ( CUDA_VISIBLE_DEVICES=$g $PY $HERE/ensemble_diagnostics.py --target $1 --rep 0 --deg $2 --deg_mode $MODE --outdir $OUT > $OUT/log_$1_$2.txt 2>&1; echo "$(date +%T) done $1 deg $2 (exit $?)" ) &
  i=$((i+1)); if (( i % ${#GPUS[@]} == 0 )); then wait; fi
done
wait; echo "all deg diagnostics finished ($MODE)"
