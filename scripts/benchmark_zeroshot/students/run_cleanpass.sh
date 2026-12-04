#!/bin/bash
## Fig. 2 model comparison (user decision 2026-11-16): the clean-pass student family (dropout 0.3 in training, modality MMD 10 on a
## dropout-free forward pass, eval-mode inference; P2 = clean+mmd10+mid) run on the same grid as the no-dropout family (P0 = p0+mmd10+mid),
## plus the ECLARE / KD-CLIP lambda sweep in both families (R1.3 / R3.4) and the scaling sweep (R1.8 / R2.5 / R3.5).
## Chains share one queue through regime_sweep.py leaf claims; finished leaves are skipped (resumable).
##   bash run_cleanpass.sh A "3 4 5 7"   comparison grid (paired + MDD), 2-teacher subsets (R3.2), batch MMD (R2.6), then lambda
##   bash run_cleanpass.sh B "8 9"       R2.7 part B students, scaling sweep (MDD), synthetic batches L3-L1, then lambda (reverse)
##   bash run_cleanpass.sh C "1 2 6"     waits for the Fig. 3 students (run_cleanpass_mdd4.sh), then lambda (reverse)
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs} ZS_INPUTS=${ZS_INPUTS:-/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs}
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=~/.conda/envs/eclare_env/bin/python
CHAIN=$1; G=$2
P0='p0+mmd10+mid'; P2='clean+mmd10+mid'
SW="$PY -u $HERE/regime_sweep.py --max_cpu 3 --gpus $G"
LAM="lam0 lam0.25 lam0.5 lam1"
lambda_sweep() {  # $1 = '' or --reverse
  local E="" K=""
  for F in $P2 $P0; do for l in $LAM; do E="$E $F+otfused+fraw+wloso+$l"; K="$K $F+$l"; done; done
  $SW $1 --methods eclare --reps 0 1 2 --configs $E
  $SW $1 --methods kdclip --reps 0 --configs $K
}
echo "$(date '+%F %T') chain $CHAIN start (gpus $G)"
case $CHAIN in
A)
  $SW --methods eclare --reps 0 1 2 --configs $P2+otfused+fraw+wloso $P2+otfused+fraw $P2
  $SW --methods kdclip --reps 1 2 --configs $P2
  echo "$(date '+%F %T') chain A: paired comparison done"
  $SW --targets MDD --methods eclare --reps 0 1 2 --configs $P2+otfused+fraw+wloso $P2+otfused+fraw $P2
  $SW --targets MDD --methods kdclip --reps 0 1 2 --configs $P2
  echo "$(date '+%F %T') chain A: MDD done"
  $SW --methods eclare2 --reps 0 1 2 --configs $P2+otfused+fraw
  echo "$(date '+%F %T') chain A: 2-teacher subsets done"
  T="MDD DLPFC_Anderson Midbrain_Adams DLPFC_Ma PFC_Zhu"
  $SW --targets $T --methods eclare --reps 0 1 2 --configs $P2+otfused+fraw+bmmd3
  $SW --targets $T --methods kdclip --reps 0 --configs $P2+bmmd3
  echo "$(date '+%F %T') chain A: batch MMD done"
  lambda_sweep ""
  ;;
B)
  REGIMES="cl nl" bash $HERE/../../downstream/run_paired_students.sh "$G" >> $OUTPATH/downstream/paired_grn/students.log 2>&1
  echo "$(date '+%F %T') chain B: R2.7 part B students done"
  S=$P2+otfused+fraw+wloso
  $SW --targets MDD --methods eclare --reps 0 --configs $S+n2500 $S+n5000 $S+n10000 $S+n20000
  $SW --targets MDD --methods eclarescale --reps 0 --configs $S
  echo "$(date '+%F %T') chain B: scaling sweep done"
  for L in 3 2 1; do
    ROOT=$OUTPATH/batch_benchmark/synb$L
    OUTPATH=$ROOT ZS_INPUTS=/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs_synb$L $PY -u $HERE/regime_sweep.py --max_cpu 2 --gpus $G --methods eclare \
      --targets DLPFC_Anderson Midbrain_Adams --reps 0 --configs $P2+otfused+fraw $P2+otfused+fraw+bmmd3
    OUTPATH=$ROOT ZS_INPUTS=/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs_synb$L $PY -u $HERE/regime_sweep.py --max_cpu 2 --gpus $G --methods kdclip \
      --targets DLPFC_Anderson Midbrain_Adams --reps 0 --configs $P2
    echo "$(date '+%F %T') chain B: synthetic L$L done"
  done
  lambda_sweep --reverse
  ;;
C)
  until grep -q "students finished" $OUTPATH/downstream/consensus/run_cleanpass_mdd4.log 2>/dev/null; do sleep 120; done
  lambda_sweep --reverse
  ;;
esac
echo "$(date '+%F %T') chain $CHAIN finished"
