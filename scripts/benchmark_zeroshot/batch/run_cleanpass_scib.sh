#!/bin/bash
# Theme H scib evaluation of the clean-pass rows (2026-11-16 runs; resumable: only missing rows are computed), then summaries and figures.
#   bash run_cleanpass_scib.sh
cd "$(dirname "$0")"
OUT=/home/mcb/users/dmannk/scMultiCLIP/outputs; PY=$HOME/.conda/envs/eclare_env/bin/python
echo "$(date '+%F %T') native"; P=4 bash run_scib_eval.sh native
echo "$(date '+%F %T') synb0"; REPS=0 P=2 EXTRA=--base_only bash run_scib_eval.sh synb0 $OUT/zeroshot_inputs_synb0 $OUT $OUT/student_regime DLPFC_Anderson Midbrain_Adams
for L in 3 2 1; do
  echo "$(date '+%F %T') synb$L"; ROOT=$OUT/batch_benchmark/synb$L
  REPS=0 P=2 bash run_scib_eval.sh synb$L $OUT/zeroshot_inputs_synb$L $ROOT $ROOT/student_regime DLPFC_Anderson Midbrain_Adams
done
echo "$(date '+%F %T') summaries"; MKL_THREADING_LAYER=GNU $PY summarize_batch.py && MKL_THREADING_LAYER=GNU $PY plot_batch.py
echo "$(date '+%F %T') run_cleanpass_scib finished"
