#!/bin/bash
## One harness Fig. 4 student (Cortex_Velmeshev target, teachers PFC_Zhu + PFC_V1_Wang from clip_teacher_nat08111004, LOSO-weighted consensus
## OT = otfused+fraw+wloso, MMD weight 10, kernel widths 0.02-0.35, lambda 0.1), every non-evaluation nucleus as training nucleus, then
## all-nuclei embeddings (downstream/harness_student.py). Exclusive claim of the leaf (log_run.txt).
##   run_velmeshev_student.sh <tag> <gpu> <rep> <epochs> [student_native.py arguments, e.g. --mmd_clean | --dropout_p 0]
##   leaf: $OUTPATH/student_regime/velmeshev/eclare_<tag>/Cortex_Velmeshev/all/<rep>
HERE=$(cd "$(dirname "$0")" && pwd); BENCH=$(dirname "$HERE"); DOWN=$(dirname $(dirname "$BENCH"))/scripts/downstream
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs} DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ZS_INPUTS=${ZS_INPUTS:-$OUTPATH/zeroshot_inputs}
PY=~/.conda/envs/eclare_env/bin/python
TAG=$1; GPU=$2; REP=$3; EPOCHS=$4; shift 4
LEAF=$OUTPATH/student_regime/velmeshev/eclare_$TAG/Cortex_Velmeshev/all/$REP
LOG=$OUTPATH/student_regime/velmeshev_harness.log
mkdir -p $LEAF
( set -o noclobber; : > $LEAF/log_run.txt ) 2>/dev/null || { echo "$(date '+%F %T') $TAG rep $REP already claimed" >> $LOG; exit 0; }
echo "$(date '+%F %T') student $TAG rep $REP epochs $EPOCHS (gpu $GPU) args: $*" >> $LOG
CUDA_VISIBLE_DEVICES=$GPU $PY -u $HERE/student_native.py --target Cortex_Velmeshev --rep $REP --teacher_dir $OUTPATH/clip_teacher_nat08111004 --outdir $LEAF \
  --epochs $EPOCHS --mmd_weight 10 --mmd_sigmas 0.02 0.05 0.1 0.2 0.35 --ot_ensemble fused --fuse_raw --teacher_weights loso \
  --weights_dir $OUTPATH/student_regime/ensemble_diag_velmeshev --monitor --save_model --student_seed $REP "$@" >> $LEAF/log_run.txt 2>&1
rc=$?; echo "$(date '+%F %T') student $TAG rep $REP trained (exit $rc)" >> $LOG
if [ $rc -eq 0 ]; then
  CUDA_VISIBLE_DEVICES=$GPU $PY -u $DOWN/harness_student.py $LEAF --target Cortex_Velmeshev --device cuda > $LEAF/log_embed.txt 2>&1
  echo "$(date '+%F %T') student $TAG rep $REP embedded (exit $?)" >> $LOG
fi
