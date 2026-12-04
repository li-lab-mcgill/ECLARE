#!/bin/bash
## MDD lambda grid (canvas notes 2026-11-23: lambda figure with absolute values and KD-CLIP on MDD), both student families, reps 0-2.
## Resumable: regime_sweep.py skips finished leaves.   bash run_lam_mdd.sh "1 2 3 4 5 7 8"
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs} ZS_INPUTS=${ZS_INPUTS:-/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs}
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=~/.conda/envs/eclare_env/bin/python
G=$1
P0='p0+mmd10+mid'; P2='clean+mmd10+mid'
SW="$PY -u $HERE/regime_sweep.py --max_cpu 3 --gpus $G --targets MDD --reps 0 1 2"
LAM="lam0 lam0.25 lam0.5 lam1"
E=""; K0=""; K2=""
for l in $LAM; do E="$E $P0+otfused+fraw+wloso+$l $P2+otfused+fraw+wloso+$l"; K0="$K0 $P0+$l"; K2="$K2 $P2+$l"; done
echo "$(date '+%F %T') start (gpus $G)"
$SW --methods eclare --configs $E
echo "$(date '+%F %T') eclare done"
$SW --methods kdclip --configs $K0
echo "$(date '+%F %T') kdclip no-dropout done"
$SW --methods kdclip --configs $K2
echo "$(date '+%F %T') run_lam_mdd finished"
