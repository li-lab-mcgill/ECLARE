#!/bin/bash
## 2026-11-28: ECLARE selection grids with averaged-oracle teacher weights (wavg), paired targets reps 0-2, + MDD base config.
##   bash run_avg_oracle.sh "2 3 4 5 7 8 9"
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=/home/mcb/users/dmannk/scMultiCLIP/outputs ZS_INPUTS=/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=$HOME/.conda/envs/eclare_env/bin/python
SW="$PY -u $HERE/regime_sweep.py --max_cpu 3 --gpus $1 --methods eclare --skip_drop_score"
A='+mid+otfused+fraw+wavg'
echo "$(date '+%F %T') lambda grid at w10"
$SW --reps 0 1 2 --configs "p0+mmd10$A" "p0+mmd10$A+lam0" "p0+mmd10$A+lam0.25" "p0+mmd10$A+lam0.5" "p0+mmd10$A+lam1"
echo "$(date '+%F %T') MMD weight grid"
E=""; for w in 0 1 3 30 100; do E="$E p0+mmd$w$A p0+mmd$w$A+lam0"; done
$SW --reps 0 1 2 --configs $E
echo "$(date '+%F %T') MDD base"
$SW --targets MDD --reps 0 1 2 --configs "p0+mmd10$A"
echo "$(date '+%F %T') run_avg_oracle finished"
