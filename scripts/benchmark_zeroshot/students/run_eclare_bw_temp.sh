#!/bin/bash
## 2026-11-28 (user): ECLARE checks of settings chosen on KD-CLIP: wide MMD bandwidths and temperature 0.5 / 2 on the Fig. 2 model
## (no dropout, MMD 10, LOSO consensus), 4 paired targets x reps 0-2. Waits for run_avg_oracle.sh to finish.
##   bash run_eclare_bw_temp.sh "2 3 4 5 7 8 9"
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=/home/mcb/users/dmannk/scMultiCLIP/outputs ZS_INPUTS=/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=$HOME/.conda/envs/eclare_env/bin/python
until grep -q "run_avg_oracle finished" $OUTPATH/student_regime/avg_oracle.log; do sleep 120; done
echo "$(date '+%F %T') start"
$PY -u $HERE/regime_sweep.py --max_cpu 3 --gpus $1 --methods eclare --skip_drop_score --reps 0 1 2 \
  --configs 'p0+mmd10+wide+otfused+fraw+wloso' 'p0+mmd10+mid+otfused+fraw+wloso+T0.5' 'p0+mmd10+mid+otfused+fraw+wloso+T2'
echo "$(date '+%F %T') run_eclare_bw_temp finished"
