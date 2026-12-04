#!/bin/bash
# Theme H synthetic batches: students per level (L3, L2, L1), DLPFC_Anderson + Midbrain_Adams, replicate 0, in $OUTPATH/batch_benchmark/synb<L>:
# ECLARE new regime consensus OT (+ batch MMD 3, + adversary 0.3; batch = synthetic batch), KD-CLIP new regime (3 sources).
#   bash run_synthetic_students.sh GPU [GPU ...]
cd "$(dirname "$0")/../students"
OUT=/home/mcb/users/dmannk/scMultiCLIP/outputs; PY=$HOME/.conda/envs/eclare_env/bin/python; NEW=p0+mmd10+mid; CONS=$NEW+otfused+fraw
for L in ${LEVELS:-3 2 1}; do
  ROOT=$OUT/batch_benchmark/synb$L; mkdir -p $ROOT; ln -sfn $OUT/clip_teacher_nat08111004 $ROOT/clip_teacher_nat08111004
  OUTPATH=$ROOT ZS_INPUTS=$OUT/zeroshot_inputs_synb$L $PY -u regime_sweep.py --configs $CONS $CONS+bmmd3 $CONS+badv0.3 --methods eclare \
    --targets DLPFC_Anderson Midbrain_Adams --reps 0 --gpus "$@" --max_cpu 2
  OUTPATH=$ROOT ZS_INPUTS=$OUT/zeroshot_inputs_synb$L $PY -u regime_sweep.py --configs $NEW --methods kdclip \
    --targets DLPFC_Anderson Midbrain_Adams --reps 0 --gpus "$@" --max_cpu 2
  echo "$(date '+%F %T') synthetic students L$L finished"
done
