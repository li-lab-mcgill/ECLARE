#!/bin/bash
## Seeds 1-2 of the no-dropout harness Fig. 4 student at 10 epochs (arms H10p0_1, H10p0_2; seed 0 = H10p0), staggered, then
## dev_velmeshev.py + fig4_consensus.py on them. Log: $OUTPATH/student_regime/velmeshev_harness.log
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
LOG=$OUTPATH/student_regime/velmeshev_harness.log
DOWN=/home/mcb/users/dmannk/scMultiCLIP/ECLARE/scripts/downstream
S=$HERE/run_velmeshev_student.sh
( bash $S p0_ep10 1 1 10 --dropout_p 0 > $OUTPATH/student_regime/vel_p01.stdout 2>&1 ) &
( sleep 150; bash $S p0_ep10 2 2 10 --dropout_p 0 > $OUTPATH/student_regime/vel_p02.stdout 2>&1 ) &
wait
export PATH=$HOME/.conda/envs/eclare_env/bin:$PATH DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data MKL_THREADING_LAYER=GNU PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=
cd $DOWN
STUD=(); for spec in H10p0_1:1 H10p0_2:2; do IFS=: read arm rep <<< "$spec"
  grep -q "student p0_ep10 rep $rep embedded (exit 0)" $LOG && STUD+=("$arm:harness:student_regime/velmeshev/eclare_p0_ep10/Cortex_Velmeshev/all/$rep"); done
echo "$(date '+%F %T') p0 seeds eval: ${STUD[*]}" >> $LOG
python -u dev_velmeshev.py --students "${STUD[@]}" --skip_stored --tag harness_p0seeds > $OUTPATH/downstream/dev_velmeshev/run_harness_p0seeds.log 2>&1
echo "$(date '+%F %T') p0 seeds eval: dev_velmeshev exit $?" >> $LOG
python -u fig4_consensus.py > $OUTPATH/downstream/consensus/fig4_consensus_harness_p0seeds.log 2>&1
echo "$(date '+%F %T') p0 seeds eval: finished (exit $?)" >> $LOG
