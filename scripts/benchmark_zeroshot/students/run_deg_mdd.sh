#!/bin/bash
## Broken-teacher experiment on MDD (2026-11-24, PI brief): one of the 4 human brain teachers replaced by a teacher trained on
## shuffled pairs (S -> MDD, rep 0); LOSO weights with the broken teacher (ensemble_diagnostics.py --deg); ECLARE no-dropout students
## under argmax / plain consensus / LOSO consensus OT (regime_sweep.py --methods eclaredeg --targets MDD).
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=/home/mcb/users/dmannk/scMultiCLIP/outputs ZS_INPUTS=/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=$HOME/.conda/envs/eclare_env/bin/python; OUT=$OUTPATH/student_regime/ensemble_diag_shuf
echo "$(date +%T) teachers"; $PY $HERE/train_teacher_variants.py --mode shuf --targets MDD --reps 0 --gpus 1 2 3 4 || exit 1
echo "$(date +%T) LOSO weights"
g=(1 2 3 4); i=0
for s in DLPFC_Anderson Midbrain_Adams DLPFC_Ma PFC_Zhu; do
  [ -f $OUT/weights_MDD_0_deg_$s.json ] && continue
  CUDA_VISIBLE_DEVICES=${g[$i]} $PY $HERE/ensemble_diagnostics.py --target MDD --rep 0 --deg $s --deg_mode shuf --outdir $OUT > $OUT/log_MDD_$s.txt 2>&1 &
  i=$((i+1))
done; wait
ls $OUT/weights_MDD_0_deg_*.json || exit 1
echo "$(date +%T) students"
$PY $HERE/regime_sweep.py --methods eclaredeg --targets MDD --reps 0 --gpus 1 2 3 4 \
  --configs p0+mmd10+mid p0+mmd10+mid+otfused+fraw p0+mmd10+mid+otfused+fraw+wloso
echo "$(date +%T) ALLDONE"
