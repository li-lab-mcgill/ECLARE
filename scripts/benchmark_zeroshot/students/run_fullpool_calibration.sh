#!/bin/bash
## Full-pool epoch calibration for the Fig. 3 students (user request 2026-11-30; plan: FIG3_HANDOFF.md step 1).
## The Fig. 3 harness student (P0lA: no dropout, MMD 10, LOSO consensus OT, rep-0 split and teachers, trained on every non-evaluation MDD nucleus,
## 144,316 RNA / 186,634 ATAC) is retrained for 20 epochs with --val_every 1 and embedding snapshots of the 5,000 + 5,000 evaluation nuclei, student seeds 0-2
## (seed 0 is the P0lA seed-0 student: its epoch-10 snapshot must reproduce the stored latents). An epoch has 180 steps here vs 47 on the 40k benchmark pool.
## Leaves: $OUTPATH/student_regime/eclare_p0+mmd10+mid+otfused+fraw+wloso+poolall+ep20+val/MDD/s<seed>/0   (path component 's<seed>' keeps rep = 0 for evaluate_latents)
## Then: score_epoch_snapshots.py (iLISI, NMI, ARI per snapshot) and fullpool_calibration.py (figure + summary in blockA_report/).
## usage: bash run_fullpool_calibration.sh [gpu gpu gpu]     log: $OUTPATH/student_regime/fullpool_cal.log
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs} ZS_INPUTS=${ZS_INPUTS:-/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs}
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=$HOME/.conda/envs/eclare_env/bin/python
LOG=$OUTPATH/student_regime/fullpool_cal.log
NAME=eclare_p0+mmd10+mid+otfused+fraw+wloso+poolall+ep20+val
if [ $# -ge 3 ]; then GPUS=("$@"); else GPUS=(1 2 3); fi
SEEDS=(0 1 2)
echo "$(date '+%F %T') start (gpus ${GPUS[*]})" >> $LOG
for i in 0 1 2; do
  s=${SEEDS[$i]}; g=${GPUS[$i]}; d=$OUTPATH/student_regime/$NAME/MDD/s$s/0
  mkdir -p $d
  ( CUDA_VISIBLE_DEVICES=$g $PY -u $HERE/student_native.py --target MDD --rep 0 --teacher_dir $OUTPATH/clip_teacher_nat08111004 --dropout_p 0 \
      --mmd_weight 10 --mmd_sigmas 0.02 0.05 0.1 0.2 0.35 --ot_ensemble fused --fuse_raw --monitor --teacher_weights loso --mdd_pool all \
      --student_seed $s --epochs 20 --val_every 1 --save_epochs 1 2 3 4 5 6 8 10 12 15 20 --outdir $d > $d/log_run.txt 2>&1
    echo "$(date '+%F %T') seed $s finished (exit $?)" >> $LOG ) &
done
wait
echo "$(date '+%F %T') training done; scoring snapshots" >> $LOG
$PY -u $HERE/score_epoch_snapshots.py >> $LOG 2>&1
$PY $HERE/fullpool_calibration.py >> $LOG 2>&1
echo "$(date '+%F %T') fullpool_cal finished" >> $LOG
