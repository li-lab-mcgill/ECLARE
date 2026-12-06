#!/bin/bash
## batch effects completion : batch MMD 3 on the Fig. 2 model itself (no dropout, LOSO-weighted consensus OT), so that the
## batch-correction rows no longer rest on the uniform-weight student; then scib evaluation of the new leaves (resumable) and figures.
##   bash run_loso_bmmd.sh "3 4 5 7 8"
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:?set OUTPATH} ZS_INPUTS=${ZS_INPUTS:-$OUTPATH/zeroshot_inputs}
export DATAPATH=${DATAPATH:?set DATAPATH} PYTHONNOUSERSITE=1 MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=python
G=$1
echo "$(date '+%F %T') students"
$PY -u $HERE/../students/regime_sweep.py --max_cpu 3 --gpus $G --methods eclare --reps 0 1 2 \
  --targets MDD DLPFC_Anderson Midbrain_Adams DLPFC_Ma PFC_Zhu --configs 'p0+mmd10+mid+otfused+fraw+wloso+bmmd3'
echo "$(date '+%F %T') scib (native, new rows only)"
cd $HERE && P=4 bash run_scib_eval.sh native $OUTPATH/zeroshot_inputs $OUTPATH $OUTPATH/student_regime
echo "$(date '+%F %T') summaries"; $PY summarize_batch.py
echo "$(date '+%F %T') run_loso_bmmd finished"
