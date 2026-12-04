#!/bin/bash
## Waits for prepare_velmeshev.py, then trains the harness teachers (run_velmeshev_teachers.sh).
HERE=$(cd "$(dirname "$0")" && pwd)
OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
PLOG=$OUTPATH/zeroshot_inputs/prepare_velmeshev.log; LOG=$OUTPATH/student_regime/velmeshev_harness.log
until grep -q "prepare_velmeshev: done" $PLOG || ! tmux has-session -t =vel_prep 2>/dev/null; do sleep 30; done
if ! grep -q "prepare_velmeshev: done" $PLOG; then echo "$(date '+%F %T') prepare_velmeshev FAILED; chain stops" >> $LOG; exit 1; fi
echo "$(date '+%F %T') inputs ready; teachers start" >> $LOG
bash $HERE/run_velmeshev_teachers.sh
