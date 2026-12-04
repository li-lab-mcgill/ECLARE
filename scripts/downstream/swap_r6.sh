#!/bin/bash
# one-off: use the published-regime GRN student with the April 2025 weighting (ds6pubw) for the R6 arm, if R6 has not started yet
O=/home/mcb/users/dmannk/scMultiCLIP/outputs
until [ -f $O/eclare_mdd_ds6pubw/MDD/0/model_uri.txt ]; do sleep 30; done
if [ ! -d $O/downstream/mdd_grn/R6 ]; then
  mv $O/eclare_mdd_ds6pub0 $O/eclare_mdd_ds6pub0_currentdefaults && cp -r $O/eclare_mdd_ds6pubw $O/eclare_mdd_ds6pub0
  echo "$(date '+%F %T') R6 uses ds6pubw (copied to eclare_mdd_ds6pub0); previous ds6pub0 -> eclare_mdd_ds6pub0_currentdefaults" >> $O/downstream/notes.txt
else
  echo "$(date '+%F %T') R6 had already started with ds6pub0 (current defaults)" >> $O/downstream/notes.txt
fi
