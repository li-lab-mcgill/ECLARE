#!/bin/bash
## Confidently wrong teacher test (2026-11-13): teachers with coarse cell classes paired to the wrong class (ctswap: all classes, ctswap2: the two
## most abundant), matrix-level diagnostics (LOSO weights, Level 1/2 with one teacher replaced), then ECLARE students (rep 0) with one teacher
## replaced, under argmax / confidence-softmax / consensus / LOSO consensus OT
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs} ZS_INPUTS=${ZS_INPUTS:-/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs}
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=~/.conda/envs/eclare_env/bin/python
echo "$(date +%T) teachers"
$PY $HERE/train_teacher_variants.py --mode ctswap --reps 0 --gpus 1 2 3 4 &
$PY $HERE/train_teacher_variants.py --mode ctswap2 --reps 0 --gpus 5 7 8 9 &
wait
echo "$(date +%T) diagnostics"
bash $HERE/run_deg_diagnostics.sh ctswap 1 2 3 4 &
bash $HERE/run_deg_diagnostics.sh ctswap2 5 7 8 9 &
wait
echo "$(date +%T) students"
$PY $HERE/regime_sweep.py --methods eclarectswap eclarectswap2 --reps 0 --gpus 1 2 3 4 5 7 8 9 --max_cpu 8 \
  --configs p0+mmd10+mid p0+mmd10+mid+otsoft p0+mmd10+mid+otfused+fraw p0+mmd10+mid+otfused+fraw+wloso
echo "$(date +%T) all done"
