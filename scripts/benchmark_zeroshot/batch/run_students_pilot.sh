#!/bin/bash
# Theme H (2026-11-12) student pilot: ECLARE (new regime, consensus OT) with an explicit batch-correction term at 3 weights each,
# replicate 0, the 4 paired targets (batch = donor) and MDD (batch = sequencing batch). Leaves: $OUTPATH/student_regime/eclare_<cfg>.
cd "$(dirname "$0")/../students"
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs} ZS_INPUTS=${ZS_INPUTS:-/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs}
B=p0+mmd10+mid+otfused+fraw
$HOME/.conda/envs/eclare_env/bin/python -u regime_sweep.py --configs $B+badv0.3 $B+bmmd10 $B+badv1 $B+bmmd30 $B+badv0.1 $B+bmmd3 \
  --methods eclare --targets DLPFC_Anderson Midbrain_Adams DLPFC_Ma PFC_Zhu MDD --reps 0 --gpus "$@" --max_cpu 3
