#!/bin/bash
## Block A of the student-variant re-decision (user go 2026-11-29). ECLARE, LOSO consensus OT, 4 human brain teachers / the 3 other datasets.
##  EMDD / EPAIR  epoch gate: 100 training epochs (--monitor logs mixing / pairing every epoch), both families (p0 = no dropout, clean =
##       dropout 0.3 + clean-pass MMD); MDD reps 0-2, paired reps 0-1. 10-epoch references exist: eclare_{p0,clean}+mmd10+mid+otfused+fraw+wloso
##  BB            clean-pass bad-teacher cells, plain vs LOSO consensus, replicates 1-2 on the paired targets (shuffled-pair and
##                cell-type-swapped teacher); replicate 0 and the MDD cells exist
## 7 GPU slots (<= 31 GB RSS per paired student, 217 GB peak): three GPU groups, each starting with its own queue and then taking whatever
## the others have not claimed (leaves are claimed exclusively by regime_sweep.py, so the instances share the work). Resumable.
## Log: $OUTPATH/student_regime/blockA.log      bash run_variant_blockA.sh
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs} ZS_INPUTS=${ZS_INPUTS:-/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs}
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=~/.conda/envs/eclare_env/bin/python
LOG=$OUTPATH/student_regime/blockA.log
PAIRED="DLPFC_Anderson Midbrain_Adams DLPFC_Ma PFC_Zhu"
E_CFG="p0+mmd10+mid+otfused+fraw+wloso+ep100 clean+mmd10+mid+otfused+fraw+wloso+ep100"
B_CFG="clean+mmd10+mid+otfused+fraw clean+mmd10+mid+otfused+fraw+wloso"
SW="$PY -u $HERE/regime_sweep.py --max_cpu 4 --skip_drop_score"
EMDD()  { $SW --methods eclare --configs $E_CFG --targets MDD --reps 0 1 2 --gpus "$@"; }
EPAIR() { $SW --methods eclare --configs $E_CFG --targets $PAIRED --reps 0 1 --gpus "$@"; }
BB()    { $SW --methods eclaredeg eclarectswap --configs $B_CFG --targets $PAIRED --reps 1 2 --gpus "$@"; }
echo "$(date '+%F %T') blockA start" >> $LOG
( EMDD 1 2 3;  echo "$(date '+%F %T') group 1 2 3: EMDD done" >> $LOG;  EPAIR 1 2 3;  BB 1 2 3;  EMDD 1 2 3 ) &
( EPAIR 4 5;   echo "$(date '+%F %T') group 4 5: EPAIR done" >> $LOG;   EMDD 4 5;     BB 4 5;    EPAIR 4 5 ) &
( BB 7 8;      echo "$(date '+%F %T') group 7 8: BB done" >> $LOG;      EPAIR 7 8;    EMDD 7 8 ) &
wait
echo "$(date '+%F %T') blockA finished" >> $LOG
