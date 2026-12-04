#!/bin/bash
# Theme H: scib evaluation of each synthetic level once its driver ("driver finished") and its students ("synthetic students L<k>
# finished") are done; levels in the given order.   bash run_synthetic_eval.sh 3 2 1
OUT=/home/mcb/users/dmannk/scMultiCLIP/outputs; cd "$(dirname "$0")"
for L in "$@"; do
  ROOT=$OUT/batch_benchmark/synb$L
  until grep -q "driver finished" $ROOT/driver.log 2>/dev/null && grep -q "synthetic students L$L finished" $OUT/batch_benchmark_synthetic_students.log 2>/dev/null; do sleep 120; done
  echo "$(date '+%F %T') scib eval synb$L"
  REPS=0 P=2 bash run_scib_eval.sh synb$L $OUT/zeroshot_inputs_synb$L $ROOT $ROOT/student_regime DLPFC_Anderson Midbrain_Adams
done
echo "$(date '+%F %T') synthetic evaluations finished"
