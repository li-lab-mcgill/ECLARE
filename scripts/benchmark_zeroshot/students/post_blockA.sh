#!/bin/bash
## After run_variant_blockA.sh: epoch-gate summary and the rule reappraisal tables with the clean-pass bad-teacher cells of reps 1-2.
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=/home/mcb/users/dmannk/scMultiCLIP/outputs ZS_INPUTS=/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 MKL_THREADING_LAYER=GNU CUDA_VISIBLE_DEVICES=
PY=~/.conda/envs/eclare_env/bin/python
LOG=$OUTPATH/student_regime/blockA.log
until grep -q "blockA finished" $LOG; do sleep 120; done
cp -r $OUTPATH/student_regime/rule_reappraisal $OUTPATH/student_regime/rule_reappraisal_before_blockA
echo "$(date '+%F %T') post: epoch_gate" >> $LOG
$PY -u $HERE/epoch_gate.py > $OUTPATH/student_regime/epoch_gate.log 2>&1
echo "$(date '+%F %T') post: rule_reappraisal (exit $?)" >> $LOG
$PY -u $HERE/rule_reappraisal.py > $OUTPATH/student_regime/rule_reappraisal_blockA.log 2>&1
echo "$(date '+%F %T') post finished (exit $?)" >> $LOG
