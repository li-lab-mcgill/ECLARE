#!/bin/bash
## Validation-loss curves (user request 2026-11-30): ECLARE, LOSO consensus OT, both families, 100 epochs, '+val' = --val_every 1 and embedding snapshots at
## epochs 5 10 15 20 30 50 100 (scored by score_epoch_snapshots.py). MDD reps 0-2 (6 GPUs), paired DLPFC_Anderson + Midbrain_Adams rep 0 (2 GPUs, then the
## freed GPUs). Log: $OUTPATH/student_regime/valcurves.log
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs} ZS_INPUTS=${ZS_INPUTS:-/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs}
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=~/.conda/envs/eclare_env/bin/python; LOG=$OUTPATH/student_regime/valcurves.log
C="p0+mmd10+mid+otfused+fraw+wloso+ep100+val clean+mmd10+mid+otfused+fraw+wloso+ep100+val"
SW="$PY -u $HERE/regime_sweep.py --max_cpu 4 --skip_drop_score --methods eclare --configs $C"
echo "$(date '+%F %T') start" >> $LOG
( $SW --gpus 1 2 3 4 5 7 --targets MDD --reps 0 1 2; echo "$(date '+%F %T') MDD done" >> $LOG
  $SW --gpus 1 2 3 4 5 7 --targets DLPFC_Anderson Midbrain_Adams --reps 0 ) &
( $SW --gpus 8 9 --targets DLPFC_Anderson Midbrain_Adams --reps 0 ) &
wait
echo "$(date '+%F %T') training done; scoring snapshots" >> $LOG
$PY -u $HERE/score_epoch_snapshots.py >> $LOG 2>&1
echo "$(date '+%F %T') valcurves finished" >> $LOG
