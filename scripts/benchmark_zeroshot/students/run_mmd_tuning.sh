#!/bin/bash
## MMD weight tuning (user request 2026-11-26): ECLARE (LOSO consensus OT, 4 human brain teachers), families p0 (no dropout, MMD on the
## main pass) and clean (dropout 0.3, MMD on a dropout-free pass), lambda in {0, 0.1} x MMD weight in {0, 1, 3, 30, 100} (w = 10 exists).
## Order: MDD reps 0-2 (8 GPUs), paired targets rep 0, then reps 1-2 (6 GPUs: ~31 GB RSS per paired student).
## Resumable: regime_sweep.py skips finished / claimed leaves.   bash run_mmd_tuning.sh
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs} ZS_INPUTS=${ZS_INPUTS:-/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs}
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=~/.conda/envs/eclare_env/bin/python
C=""
for lam in "+lam0" ""; do for fam in p0 clean; do for w in 0 1 3 30 100; do C="$C $fam+mmd$w+mid+otfused+fraw+wloso$lam"; done; done; done
SW="$PY -u $HERE/regime_sweep.py --max_cpu 4 --skip_drop_score --methods eclare --configs $C"
echo "$(date '+%F %T') start"
$SW --gpus 1 2 3 4 5 7 8 9 --targets MDD --reps 0 1 2
echo "$(date '+%F %T') MDD done"
$SW --gpus 1 2 3 4 5 7 --reps 0
echo "$(date '+%F %T') paired rep 0 done"
$SW --gpus 1 2 3 4 5 7 --reps 1 2
echo "$(date '+%F %T') run_mmd_tuning finished"
