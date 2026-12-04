#!/bin/bash
## Variants figure (user note 2026-11-22): the submission's softmax-weighted OT rule (otsoft) in the clean-pass family, to pair with the
## existing no-dropout otsoft arm (eclare_p0+mmd10+mid+otsoft). Paired targets reps 0-2 on 3 GPUs, then MDD reps 0-2 on 2 GPUs (RAM).
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=/home/mcb/users/dmannk/scMultiCLIP/outputs ZS_INPUTS=/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=~/.conda/envs/eclare_env/bin/python
$PY -u $HERE/regime_sweep.py --max_cpu 3 --gpus 7 8 9 --methods eclare --reps 0 1 2 --configs clean+mmd10+mid+otsoft
$PY -u $HERE/regime_sweep.py --max_cpu 3 --gpus 8 9 --targets MDD --methods eclare --reps 0 1 2 --configs clean+mmd10+mid+otsoft
echo "$(date '+%F %T') otsoft clean done"
