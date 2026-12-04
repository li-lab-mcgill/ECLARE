#!/bin/bash
# Post-hoc Harmony rows for the Fig. 2 candidates of both families (2026-11-17; scib_eval only adds the missing rows), then summaries
cd "$(dirname "$0")"
OUT=/home/mcb/users/dmannk/scMultiCLIP/outputs; PY=$HOME/.conda/envs/eclare_env/bin/python
P=3 bash run_scib_eval.sh native $OUT/zeroshot_inputs $OUT $OUT/student_regime
REPS=0 P=2 EXTRA=--base_only bash run_scib_eval.sh synb0 $OUT/zeroshot_inputs_synb0 $OUT $OUT/student_regime DLPFC_Anderson Midbrain_Adams
for L in 3 2 1; do ROOT=$OUT/batch_benchmark/synb$L; REPS=0 P=2 bash run_scib_eval.sh synb$L $OUT/zeroshot_inputs_synb$L $ROOT $ROOT/student_regime DLPFC_Anderson Midbrain_Adams; done
MKL_THREADING_LAYER=GNU $PY summarize_batch.py > /dev/null && MKL_THREADING_LAYER=GNU $PY plot_batch.py
echo "$(date '+%F %T') run_harmony_rows finished"
