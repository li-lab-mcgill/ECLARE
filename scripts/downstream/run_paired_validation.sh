#!/bin/bash
## R2.7 part B: paired_grn_validation.py, one process per target x replicate, once the students of run_paired_students.sh exist.
##   bash run_paired_validation.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../config/export_env_variables.sh" "$HERE/../../config/config.yaml" > /dev/null 2>&1
export ZS_INPUTS=$OUTPATH/zeroshot_inputs
PY=$HOME/.conda/envs/eclare_env/bin/python
OUT=$OUTPATH/downstream/paired_grn
SUB=$OUTPATH/downstream/mdd_grn/fig3e_substitute
for T in DLPFC_Anderson DLPFC_Ma; do
  for rep in 0 1 2; do
    ( until [ -f "$OUT/students/pub/$T/$rep/latents_target_all_nodropout.npz" ] && [ -f "$OUT/students/new/$T/$rep/latents_target_all.npz" ]; do sleep 30; done
      $PY "$HERE/paired_grn_validation.py" --targets "$T" --reps "$rep" --classes ExN InN Oli Ast \
        --substitute_edges "$SUB/substitute_de_tfs.csv" "$SUB/substitute_draft.csv" > "$OUT/validation_${T}_${rep}.log" 2>&1
      echo "$(date '+%F %T') $T $rep exit $?" ) &
  done
done
wait
echo "$(date '+%F %T') all done"
