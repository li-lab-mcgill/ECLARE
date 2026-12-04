#!/bin/bash
# Fig. 4 re-evaluation: published ECLARE (04164533), published-regime retrain (dvpub0) and new-regime retrain (dvnew0)
cd "$(dirname "$0")"
PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES= python -u dev_velmeshev.py \
    --students P:eclare_cortex_velmeshev_04164533:Cortex_Velmeshev:0 R:eclare_cortex_velmeshev_dvpub0:Cortex_Velmeshev:0 N:eclare_cortex_velmeshev_dvnew0:Cortex_Velmeshev:0 \
    --dropout_students P:eclare_cortex_velmeshev_04164533:Cortex_Velmeshev:0 R:eclare_cortex_velmeshev_dvpub0:Cortex_Velmeshev:0 \
    > ${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}/downstream/dev_velmeshev/run.log 2>&1
