#!/bin/bash
## 30-epoch check of the clean-pass family (and p0 on MDD), added 2026-11-29 after the 100-epoch interim: the monitor of the 100-epoch runs
## cannot give NMI / ARI at epoch 30 (no intermediate embeddings). GPU 9 starts now; the other GPUs join when run_variant_blockA.sh is done.
## Leaves are claimed exclusively, so the instances share the queue.   Log: $OUTPATH/student_regime/blockA.log
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs} ZS_INPUTS=${ZS_INPUTS:-/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs}
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=~/.conda/envs/eclare_env/bin/python
LOG=$OUTPATH/student_regime/blockA.log
PAIRED="DLPFC_Anderson Midbrain_Adams DLPFC_Ma PFC_Zhu"
C=clean+mmd10+mid+otfused+fraw+wloso+ep30; P=p0+mmd10+mid+otfused+fraw+wloso+ep30
SW="$PY -u $HERE/regime_sweep.py --max_cpu 4 --skip_drop_score --methods eclare"
run() { $SW --configs $C --targets MDD --reps 0 1 2 --gpus "$@"; $SW --configs $C --targets $PAIRED --reps 0 1 --gpus "$@"; $SW --configs $P --targets MDD --reps 0 1 2 --gpus "$@"; }
echo "$(date '+%F %T') ep30 start (gpu 9)" >> $LOG
( run 9 ) &
( until grep -q "blockA finished" $LOG; do sleep 60; done; echo "$(date '+%F %T') ep30 helper joins on gpus 1-5 7 8" >> $LOG; run 1 2 3 4 5 7 8 ) &
wait
echo "$(date '+%F %T') ep30 finished" >> $LOG
export CUDA_VISIBLE_DEVICES=
$PY -u $HERE/epoch_gate.py > $OUTPATH/student_regime/epoch_gate.log 2>&1
echo "$(date '+%F %T') ep30 post finished (epoch_gate exit $?)" >> $LOG
