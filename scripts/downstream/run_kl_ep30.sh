#!/bin/bash
# PREPARED, NOT LAUNCHED (2026-11-29). Fig. 4 KL student trained 30 epochs instead of 10 (everything else as run_kl_seeds.sh: LOSO consensus OT,
# dropout 0.3 + MMD on a dropout-free pass, eval-mode embedding), seeds 0-2 in parallel on three GPUs (~36 min per 10 epochs -> ~1.8 h);
# then embeddings (dev_velmeshev.py, arms KL30_0-2) and trajectory metrics (fig4_consensus.py, arm group 'same, 30 training epochs').
# Compare with the 10-epoch KL arms (KL, KL1, KL2): DPT-vs-ordinal 0.563 (SD 0.041), iLISI 0.457 (0.053), within-type ordinal 0.409 (0.026).
#   GPUS="1 2 3" bash run_kl_ep30.sh
cd "$(dirname "$0")"
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs} MKL_THREADING_LAYER=GNU
LOG=$OUTPATH/downstream/consensus/run_kl_ep30.log
W=$OUTPATH/downstream/consensus/loso_weights_Cortex_Velmeshev_clip_cortex_velmeshev_25165730.json
REG="--num_units 256 --num_layers 2 --distil_lambda 0.1 --dropout_p 0.3 --mmd_weight 10 --mmd_clean --mmd_sigmas 0.02 0.05 0.1 0.2 0.35 --fixed_temperatures --align_teacher_weighting consensus --teacher_weights_json $W"
read -r G0 G1 G2 <<< "${GPUS:-1 2 3}"
done_student() { [ -f "$OUTPATH/eclare_cortex_velmeshev_$1/Cortex_Velmeshev/0/umap_embeddings.png" ]; }
train() {  # seed gpu
  local job=dvclnl30_$1
  done_student $job && return
  echo "$(date '+%F %T') train $job (gpu $2)" >> $LOG
  ./train_student.sh $job $2 Cortex_Velmeshev 25165730 9584_by_66620 30 $REG --seed $1 > $OUTPATH/downstream/consensus/train_$job.log 2>&1
  done_student $job && echo "$(date '+%F %T') trained $job" >> $LOG || echo "$(date '+%F %T') FAILED $job" >> $LOG
}
train 0 $G0 & train 1 $G1 & train 2 $G2 & wait
echo "$(date '+%F %T') embeddings" >> $LOG
PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES= python -u dev_velmeshev.py \
  --students KL30_0:eclare_cortex_velmeshev_dvclnl30_0:Cortex_Velmeshev:0 KL30_1:eclare_cortex_velmeshev_dvclnl30_1:Cortex_Velmeshev:0 \
  KL30_2:eclare_cortex_velmeshev_dvclnl30_2:Cortex_Velmeshev:0 --skip_stored --tag ep30 > $OUTPATH/downstream/dev_velmeshev/run_kl_ep30.log 2>&1
echo "$(date '+%F %T') fig4 metrics" >> $LOG
PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES= python -u fig4_consensus.py >> $OUTPATH/downstream/consensus/fig4_consensus_klep30.log 2>&1
echo "$(date '+%F %T') run_kl_ep30 finished (exit $?)" >> $LOG
