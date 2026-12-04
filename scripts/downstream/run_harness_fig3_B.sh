#!/bin/bash
## Fig. 3 with the option-B students (user 2026-11-30: full-pool harness students at 4 epochs; plan FIG3_HANDOFF.md, calibration blockA_report/fullpool_calibration_summary.md).
## Students P0lB (no dropout, MMD 10, LOSO consensus OT, rep-0 split and harness teachers, every non-evaluation MDD nucleus, 4 epochs = 720 steps), seeds 0-4,
## saved with --save_model, every MDD nucleus embedded (harness_student.py). Then
##   H4B<s>    female ExN GRN arms (mdd_grn.py --stages pair, defaults = published analysis settings), as H4L<s> of run_harness_fig3.sh (3e + R2.7 inputs)
##   H4B0pub   ONE full arm for seed 0, all 14 sex x cell-type groups and all stages, published analysis settings, dropout off: the Fig. 3b-3d rebase test
##             (compare with the published outputs and the 2026-11-10 arms by compare_grn.py; not run here)
## Seed 0-2 GRN arms first. Seed-0..2 latents are checked against the calibration run's epoch-4 snapshots (constant learning rate => identical).
## usage: bash run_harness_fig3_B.sh <gpu> x5 [rebase_gpu]     default GPUs 1 2 3 4 5 and 7        log: $OUTPATH/downstream/harness_students/run_fig3_B.log
HERE=$(cd "$(dirname "$0")" && pwd); BENCH=$(dirname $HERE)/benchmark_zeroshot
export OUTPATH=/home/mcb/users/dmannk/scMultiCLIP/outputs ZS_INPUTS=/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=$HOME/.conda/envs/eclare_env/bin/python
HS=$OUTPATH/downstream/harness_students; LOG=$HS/run_fig3_B.log; GRN=$OUTPATH/downstream/mdd_grn
TAG=P0lB
if [ $# -ge 6 ]; then GPUS=("${@:1:5}"); RGPU=$6; else GPUS=(1 2 3 4 5); RGPU=7; fi
COMMON="--target MDD --rep 0 --teacher_dir $OUTPATH/clip_teacher_nat08111004 --dropout_p 0 --mmd_weight 10 --mmd_sigmas 0.02 0.05 0.1 0.2 0.35
        --ot_ensemble fused --fuse_raw --monitor --save_dropout_latents --save_model --teacher_weights loso --mdd_pool all --epochs 4"
mkdir -p $HS/$TAG/MDD
echo "$(date '+%F %T') chain start (gpus ${GPUS[*]}, rebase gpu $RGPU)" >> $LOG

train() {  # train <seed> <gpu>
  local d=$HS/$TAG/MDD/$1
  [ -f $d/latents_all_nuclei.npz ] && return
  mkdir -p $d
  if [ ! -f $d/student.pt ]; then
    echo "$(date '+%F %T') train $TAG seed $1 (gpu $2)" >> $LOG
    CUDA_VISIBLE_DEVICES=$2 $PY $BENCH/students/student_native.py $COMMON --student_seed $1 --outdir $d > $d/log_run.txt 2>&1 \
      || { echo "$(date '+%F %T') FAILED train $TAG $1" >> $LOG; return 1; }
  fi
  CUDA_VISIBLE_DEVICES=$2 $PY $HERE/harness_student.py $d --device cuda >> $d/log_run.txt 2>&1 && echo "$(date '+%F %T') embedded $TAG seed $1" >> $LOG
  # reproduction check against the calibration snapshot (seeds 0-2 only)
  local snap=$OUTPATH/student_regime/eclare_p0+mmd10+mid+otfused+fraw+wloso+poolall+ep20+val/MDD/s$1/0/latents_target_eval_ep4.npz
  if [ -f $snap ]; then
    $PY - <<EOF >> $LOG 2>&1
import numpy as np
a, b = np.load("$d/latents_target_eval.npz", allow_pickle=True), np.load("$snap", allow_pickle=True)
print("$(date '+%F %T') reproduction check seed $1 vs epoch-4 snapshot: max |diff| RNA %.2e ATAC %.2e" % (np.abs(a['rna'] - b['rna']).max(), np.abs(a['atac'] - b['atac']).max()))
EOF
  fi
}

grn() {  # grn <seed>   female ExN arm, as H4L
  local arm=H4B$1
  if [ -f "$GRN/$arm/units/female_ExN_Case/scompreg.pkl" ] && [ -f "$GRN/$arm/units/female_ExN_Control/scompreg.pkl" ]; then return; fi
  echo "$(date '+%F %T') grn $arm" >> $LOG
  (cd $HERE && PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES= python -u mdd_grn.py --name $arm --model harness:downstream/harness_students/$TAG/MDD/$1 \
    --dropout off --groups female_ExN --stages pair --n_jobs 2 > $GRN/${arm}_fExN.log 2>&1)
  echo "$(date '+%F %T') grn $arm finished (exit $?)" >> $LOG
}

rebase() {  # all 14 groups, all stages, seed 0
  local arm=H4B0pub
  until [ -f $HS/$TAG/MDD/0/latents_all_nuclei.npz ]; do grep -q "FAILED train $TAG 0" $LOG && return; sleep 60; done
  echo "$(date '+%F %T') grn $arm (all groups, gpu $RGPU)" >> $LOG
  (cd $HERE && PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES=$RGPU python -u mdd_grn.py --name $arm --model harness:downstream/harness_students/$TAG/MDD/0 \
    --dropout off --n_jobs 3 > $GRN/$arm.log 2>&1)
  echo "$(date '+%F %T') grn $arm finished (exit $?)" >> $LOG
}

grn_lane() {
  for s in "$@"; do
    until [ -f $HS/$TAG/MDD/$s/latents_all_nuclei.npz ]; do
      grep -q "FAILED train $TAG $s" $LOG 2>/dev/null && continue 2
      sleep 60
    done
    grn $s
  done
}

for i in 0 1 2 3 4; do train $i ${GPUS[$i]} & done
grn_lane 0 3 &
grn_lane 1 4 &
grn_lane 2 &
rebase &
wait
echo "$(date '+%F %T') chain finished" >> $LOG
