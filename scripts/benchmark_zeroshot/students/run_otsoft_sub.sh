#!/bin/bash
## Variants figure (user note 2026-11-22): ECLARE with the submission's settings (dropout 0.3, no MMD, lambda 0.1) and the submission's
## softmax-weighted OT rule, paired targets reps 0-2; scored with dropout on (as submitted; eclare_otsoft__drop) and off (eclare_otsoft).
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=/home/mcb/users/dmannk/scMultiCLIP/outputs ZS_INPUTS=/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
~/.conda/envs/eclare_env/bin/python -u $HERE/regime_sweep.py --max_cpu 3 --gpus 4 5 --methods eclare --reps 0 1 2 --configs otsoft
echo "$(date '+%F %T') otsoft submitted-settings done"
