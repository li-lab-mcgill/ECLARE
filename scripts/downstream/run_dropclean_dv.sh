#!/bin/bash
# Fig. 4: consensus-OT ECLARE students trained WITH dropout (0.3) and the modality MMD on a dropout-free forward pass
# (--mmd_clean), otherwise as the new regime (run_consensus_dv.sh). Seed 0 only. Teachers: clip_cortex_velmeshev_25165730.
#   dvcln0   plain (uniform) consensus OT          -> arms K  (eval mode),  K_dropout  (dropout on at embedding, seeded)
#   dvclnl0  consensus OT + LOSO teacher weights   -> arms KL (eval mode),  KL_dropout
# One student at a time (each loads the 709k-nucleus RNA file, ~75 GB). Then dev_velmeshev.py --tag dropclean.
cd "$(dirname "$0")"
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
LOG=$OUTPATH/downstream/consensus/run_dropclean_dv.log
W=$OUTPATH/downstream/consensus/loso_weights_Cortex_Velmeshev_clip_cortex_velmeshev_25165730.json
REG="--num_units 256 --num_layers 2 --distil_lambda 0.1 --dropout_p 0.3 --mmd_weight 10 --mmd_clean --mmd_sigmas 0.02 0.05 0.1 0.2 0.35 --fixed_temperatures --seed 0 --align_teacher_weighting consensus"
GPU=${GPU:-7}
done_student() { [ -f "$OUTPATH/eclare_cortex_velmeshev_$1/Cortex_Velmeshev/0/umap_embeddings.png" ]; }
train() {  # job extra-args
  local job=$1; shift
  done_student $job && return
  echo "$(date '+%F %T') train $job (gpu $GPU)" >> $LOG
  ./train_student.sh $job $GPU Cortex_Velmeshev 25165730 9584_by_66620 10 $REG "$@" > $OUTPATH/downstream/consensus/train_$job.log 2>&1
  if done_student $job; then echo "$(date '+%F %T') trained $job" >> $LOG; else echo "$(date '+%F %T') FAILED $job" >> $LOG; fi
}
train dvcln0
train dvclnl0 --teacher_weights_json $W
S=""; D=""
for j in dvcln0:K dvclnl0:KL; do
  IFS=: read job name <<< "$j"
  done_student $job && { S="$S $name:eclare_cortex_velmeshev_$job:Cortex_Velmeshev:0"; D="$D $name:eclare_cortex_velmeshev_$job:Cortex_Velmeshev:0"; }
done
echo "$(date '+%F %T') fig4 evaluation:$S (eval mode and dropout on)" >> $LOG
PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES= python -u dev_velmeshev.py --students $S --dropout_students $D --skip_stored --tag dropclean \
  > $OUTPATH/downstream/dev_velmeshev/run_dropclean.log 2>&1
echo "$(date '+%F %T') run_dropclean_dv finished (exit $?)" >> $LOG
