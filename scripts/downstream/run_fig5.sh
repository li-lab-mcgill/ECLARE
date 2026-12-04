#!/bin/bash
# Fig. 5 re-evaluation: published KD-CLIP (07185908), published-regime retrain (dmpub0) and new-regime retrain (dmnew0)
cd "$(dirname "$0")"
PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES= python -u dev_mdd.py \
    --students P:kd_clip_mdd_07185908:MDD/PFC_Zhu:0 R:kd_clip_mdd_dmpub0:MDD/PFC_Zhu:0 N:kd_clip_mdd_dmnew0:MDD/PFC_Zhu:0 \
    --dropout_students P:kd_clip_mdd_07185908:MDD/PFC_Zhu:0 R:kd_clip_mdd_dmpub0:MDD/PFC_Zhu:0 --seeds 0 1 \
    > ${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}/downstream/dev_mdd/run.log 2>&1
