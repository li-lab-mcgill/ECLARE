#!/bin/bash
## Teacher-number / diversity SI figure (plot_teachers.py) with LOSO weights and on MDD (user request 2026-11-23).
## Resumable: regime_sweep.py skips finished leaves.   bash run_teachers_si.sh "1 2 3 4 5 7 8 9"
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs} ZS_INPUTS=${ZS_INPUTS:-/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs}
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=~/.conda/envs/eclare_env/bin/python
G=$1
C='p0+mmd10+mid+otfused+fraw'; L="$C+wloso"
SW="$PY -u $HERE/regime_sweep.py --max_cpu 4 --gpus $G --reps 0 1 2"
echo "$(date '+%F %T') start (gpus $G)"
$SW --targets MDD --methods eclare2 eclare3 eclareseed --configs $C $L
echo "$(date '+%F %T') MDD done"
$SW --methods eclare2 eclareseed --configs $L
echo "$(date '+%F %T') paired LOSO done; run_teachers_si finished"
