#!/bin/bash
## ensemble_diagnostics.py for every paired target x replicate and MDD, one job per GPU slot (usage: bash run_ensemble_diagnostics.sh 1 2 3 4)
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs} ZS_INPUTS=${ZS_INPUTS:-/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs}
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=~/.conda/envs/eclare_env/bin/python
OUT=$OUTPATH/student_regime/ensemble_diag; mkdir -p $OUT
GPUS=("$@"); JOBS=()
for r in 0 1 2; do for t in DLPFC_Anderson Midbrain_Adams DLPFC_Ma PFC_Zhu MDD; do JOBS+=("$t $r"); done; done
i=0
for job in "${JOBS[@]}"; do
  set -- $job
  [ -f $OUT/batches_$1_$2.csv ] && continue
  g=${GPUS[$((i % ${#GPUS[@]}))]}
  ( CUDA_VISIBLE_DEVICES=$g $PY $HERE/ensemble_diagnostics.py --target $1 --rep $2 > $OUT/log_$1_$2.txt 2>&1; echo "$(date +%T) done $1 $2 (exit $?)" ) &
  i=$((i+1))
  if (( i % ${#GPUS[@]} == 0 )); then wait; fi
done
wait
echo "all diagnostics finished"
