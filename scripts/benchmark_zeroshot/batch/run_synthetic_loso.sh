#!/bin/bash
## Theme H synthetic batches with the Fig. 2 weighting (canvas note batch-synth, 2026-12-02): ECLARE no dropout, LOSO-weighted consensus OT,
## with and without batch MMD 3 (batch = synthetic batch), levels L1-L3, DLPFC_Anderson + Midbrain_Adams, replicate 0; L0 rows exist (synb0).
## LOSO weights are fitted on the other paired datasets only (ensemble_diagnostics.py, source domain), so the clean-data weights apply
## unchanged to the batch-corrupted targets: the synthetic roots link student_regime/ensemble_diag to the main one.
##   bash run_synthetic_loso.sh "1 2 3 4 5 7 8"
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=/home/mcb/users/dmannk/scMultiCLIP/outputs; PY=$HOME/.conda/envs/eclare_env/bin/python
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
LOSO=p0+mmd10+mid+otfused+fraw+wloso
G=$1
for L in 3 2 1; do
  ROOT=$OUT/batch_benchmark/synb$L; mkdir -p $ROOT/student_regime
  ln -sfn $OUT/student_regime/ensemble_diag $ROOT/student_regime/ensemble_diag
  echo "$(date '+%F %T') students L$L"
  OUTPATH=$ROOT ZS_INPUTS=$OUT/zeroshot_inputs_synb$L $PY -u $HERE/../students/regime_sweep.py --configs $LOSO $LOSO+bmmd3 --methods eclare \
    --targets DLPFC_Anderson Midbrain_Adams --reps 0 --gpus $G --max_cpu 2
done
for L in 3 2 1; do
  ROOT=$OUT/batch_benchmark/synb$L
  echo "$(date '+%F %T') scib synb$L (new rows only)"
  cd $HERE && REPS=0 P=2 bash run_scib_eval.sh synb$L $OUT/zeroshot_inputs_synb$L $ROOT $ROOT/student_regime DLPFC_Anderson Midbrain_Adams
done
echo "$(date '+%F %T') summaries"; cd $HERE && $PY summarize_batch.py
echo "$(date '+%F %T') run_synthetic_loso finished"
