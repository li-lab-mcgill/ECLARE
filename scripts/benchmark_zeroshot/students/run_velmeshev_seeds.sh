#!/bin/bash
## Seeds 1-2 of the clean-pass harness Fig. 4 students at 10 and 30 epochs (arms H10_1, H10_2, H30_1, H30_2), staggered to avoid simultaneous
## load peaks (48 GB each), then dev_velmeshev.py + fig4_consensus.py on them. Log: $OUTPATH/student_regime/velmeshev_harness.log
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
LOG=$OUTPATH/student_regime/velmeshev_harness.log
DOWN=/home/mcb/users/dmannk/scMultiCLIP/ECLARE/scripts/downstream
S=$HERE/run_velmeshev_student.sh
( bash $S clean_ep10 4 1 10 --mmd_clean > $OUTPATH/student_regime/vel_s1.stdout 2>&1 ) &
( sleep 150; bash $S clean_ep10 5 2 10 --mmd_clean > $OUTPATH/student_regime/vel_s2.stdout 2>&1 ) &
( sleep 300; bash $S clean_ep30 7 1 30 --mmd_clean > $OUTPATH/student_regime/vel_s3.stdout 2>&1 ) &
( sleep 450; bash $S clean_ep30 8 2 30 --mmd_clean > $OUTPATH/student_regime/vel_s4.stdout 2>&1 ) &
wait
export PATH=$HOME/.conda/envs/eclare_env/bin:$PATH DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data MKL_THREADING_LAYER=GNU PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=
cd $DOWN
STUD=(); for spec in H10_1:clean_ep10:1 H10_2:clean_ep10:2 H30_1:clean_ep30:1 H30_2:clean_ep30:2; do IFS=: read arm tag rep <<< "$spec"
  grep -q "student $tag rep $rep embedded (exit 0)" $LOG && STUD+=("$arm:harness:student_regime/velmeshev/eclare_$tag/Cortex_Velmeshev/all/$rep"); done
echo "$(date '+%F %T') seeds eval: ${STUD[*]}" >> $LOG
python -u dev_velmeshev.py --students "${STUD[@]}" --skip_stored --tag harness_seeds > $OUTPATH/downstream/dev_velmeshev/run_harness_seeds.log 2>&1
echo "$(date '+%F %T') seeds eval: dev_velmeshev exit $?" >> $LOG
python -u fig4_consensus.py > $OUTPATH/downstream/consensus/fig4_consensus_harness_seeds.log 2>&1
echo "$(date '+%F %T') seeds eval: finished (exit $?)" >> $LOG
