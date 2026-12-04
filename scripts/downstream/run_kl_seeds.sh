#!/bin/bash
# Fig. 4c: KL student (LOSO consensus OT, dropout 0.3 + modality MMD on a dropout-free pass, eval-mode embedding), seeds 1-2 (seed 0 =
# dvclnl0, run_dropclean_dv.sh); then embeddings (dev_velmeshev.py, arms KL1, KL2) and the trajectory metrics (fig4_consensus.py, resumable).
cd "$(dirname "$0")"
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs} MKL_THREADING_LAYER=GNU
LOG=$OUTPATH/downstream/consensus/run_kl_seeds.log
W=$OUTPATH/downstream/consensus/loso_weights_Cortex_Velmeshev_clip_cortex_velmeshev_25165730.json
REG="--num_units 256 --num_layers 2 --distil_lambda 0.1 --dropout_p 0.3 --mmd_weight 10 --mmd_clean --mmd_sigmas 0.02 0.05 0.1 0.2 0.35 --fixed_temperatures --align_teacher_weighting consensus --teacher_weights_json $W"
GPU=${GPU:-7}
done_student() { [ -f "$OUTPATH/eclare_cortex_velmeshev_$1/Cortex_Velmeshev/0/umap_embeddings.png" ]; }
for s in 1 2; do
  job=dvclnl$s; done_student $job && continue
  echo "$(date '+%F %T') train $job (gpu $GPU)" >> $LOG
  ./train_student.sh $job $GPU Cortex_Velmeshev 25165730 9584_by_66620 10 $REG --seed $s > $OUTPATH/downstream/consensus/train_$job.log 2>&1
  done_student $job && echo "$(date '+%F %T') trained $job" >> $LOG || { echo "$(date '+%F %T') FAILED $job" >> $LOG; exit 1; }
done
echo "$(date '+%F %T') embeddings" >> $LOG
PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES= python -u dev_velmeshev.py --students KL1:eclare_cortex_velmeshev_dvclnl1:Cortex_Velmeshev:0 \
  KL2:eclare_cortex_velmeshev_dvclnl2:Cortex_Velmeshev:0 --skip_stored --tag dropclean_seeds > $OUTPATH/downstream/dev_velmeshev/run_kl_seeds.log 2>&1
echo "$(date '+%F %T') fig4 metrics" >> $LOG
PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES= python -u fig4_consensus.py >> $OUTPATH/downstream/dev_velmeshev/consensus/fig4_consensus_klseeds.log 2>&1
echo "$(date '+%F %T') run_kl_seeds finished (exit $?)" >> $LOG
