#!/bin/bash
# Fig. 4 under consensus OT (2026-11-12). Cortex_Velmeshev students with the teachers of the published Fig. 4 model
# (clip_cortex_velmeshev_25165730: PFC_Zhu, PFC_V1_Wang), new regime (as dvnew0-2), 3 seeds per rule:
#   dvcon<s>  consensus OT, KD mixture unchanged;  dvlos<s>  consensus OT and KD mixture with LOSO teacher weights
# One lane (each student loads the 709k-nucleus RNA file, ~75 GB), then the Fig. 4 evaluation (dev_velmeshev.py: embeddings of the
# 6,643 published nuclei, DPT metrics at the published settings) for the new students and the third new-regime seed (dvnew2).
cd "$(dirname "$0")"
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
LOG=$OUTPATH/downstream/consensus/run_dv.log
W=$OUTPATH/downstream/consensus/loso_weights_Cortex_Velmeshev_clip_cortex_velmeshev_25165730.json
NEW="--num_units 256 --num_layers 2 --distil_lambda 0.1 --dropout_p 0 --mmd_weight 10 --mmd_sigmas 0.02 0.05 0.1 0.2 0.35 --fixed_temperatures"
done_student() { [ -f "$OUTPATH/eclare_cortex_velmeshev_$1/Cortex_Velmeshev/0/umap_embeddings.png" ]; }

train() {  # job seed gpu rule
  local job=$1 seed=$2 gpu=$3 rule=$4 extra="--align_teacher_weighting consensus"
  done_student $job && return
  if [ "$rule" = los ]; then
    until [ -f "$W" ]; do sleep 60; done
    extra="$extra --teacher_weights_json $W"
  fi
  echo "$(date '+%F %T') train $job (gpu $gpu)" >> $LOG
  ./train_student.sh $job $gpu Cortex_Velmeshev 25165730 9584_by_66620 10 $NEW --seed $seed $extra > /dev/null 2>&1
  if done_student $job; then echo "$(date '+%F %T') trained $job" >> $LOG; else echo "$(date '+%F %T') FAILED $job" >> $LOG; fi
}
lane() { local gpu=$1; shift; for spec in "$@"; do IFS=: read job seed rule <<< "$spec"; train $job $seed $gpu $rule; done; }

lane 7 dvcon0:0:con dvlos0:0:los dvcon1:1:con dvlos1:1:los dvcon2:2:con dvlos2:2:los

S=""
for j in dvnew2:N2 dvcon0:C0 dvcon1:C1 dvcon2:C2 dvlos0:L0 dvlos1:L1 dvlos2:L2; do
  IFS=: read job name <<< "$j"; done_student $job && S="$S $name:eclare_cortex_velmeshev_$job:Cortex_Velmeshev:0"
done
echo "$(date '+%F %T') fig4 evaluation:$S" >> $LOG
PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES= python -u dev_velmeshev.py --students $S --skip_stored --tag consensus \
  > $OUTPATH/downstream/dev_velmeshev/run_consensus.log 2>&1
echo "$(date '+%F %T') run_consensus_dv finished (exit $?)" >> $LOG
