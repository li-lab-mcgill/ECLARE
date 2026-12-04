#!/bin/bash
## Fig. 4 evaluation of the harness pilot students (seed 0): arms H10 / H30 (dropout 0.3 + clean-pass MMD, 10 / 30 epochs), H10p0 / H30p0
## (no dropout, 10 / 30 epochs). Waits for the all-nuclei embeddings, then dev_velmeshev.py (embedding on the published nuclei, trajectory
## metrics), fig4_consensus.py (the five settings of Fig. 4c, cached rows kept) and the Fig. 4a/4d layouts with the original recipe
## (pca50_k15_faw_r1_s0, junction root) for fig4a_resemblance.py --final.   Log: $OUTPATH/student_regime/velmeshev_harness.log
HERE=$(cd "$(dirname "$0")" && pwd); DOWN=$(dirname $(dirname "$(dirname "$HERE")"))/ECLARE/scripts/downstream
DOWN=/home/mcb/users/dmannk/scMultiCLIP/ECLARE/scripts/downstream
export PATH=$HOME/.conda/envs/eclare_env/bin:$PATH OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs} DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data MKL_THREADING_LAYER=GNU PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=
LOG=$OUTPATH/student_regime/velmeshev_harness.log
declare -A TAGS=( [H10]=clean_ep10 [H30]=clean_ep30 [H30p0]=p0_ep30 [H10p0]=p0_ep10 )
STUD=(); ARMS=()
for arm in H10 H30 H30p0 H10p0; do
  tag=${TAGS[$arm]}
  until grep -q "student $tag rep 0 embedded" $LOG 2>/dev/null || grep -q "student $tag rep 0 trained (exit [1-9]" $LOG 2>/dev/null; do sleep 60; done
  if grep -q "student $tag rep 0 embedded (exit 0)" $LOG; then STUD+=("$arm:harness:student_regime/velmeshev/eclare_$tag/Cortex_Velmeshev/all/0"); ARMS+=($arm); fi
done
echo "$(date '+%F %T') eval: arms ${ARMS[*]}" >> $LOG
cd $DOWN
python -u dev_velmeshev.py --students "${STUD[@]}" --skip_stored --tag harness_pilots > $OUTPATH/downstream/dev_velmeshev/run_harness_pilots.log 2>&1
echo "$(date '+%F %T') eval: dev_velmeshev exit $?" >> $LOG
python -u fig4_consensus.py > $OUTPATH/downstream/consensus/fig4_consensus_harness_pilots.log 2>&1
echo "$(date '+%F %T') eval: fig4_consensus exit $?" >> $LOG
python -u fig4a_resemblance.py --stage 2 --recipes pca50_k15_faw_r1_s0 --arms "${ARMS[@]}" --workers 8 > $OUTPATH/downstream/dev_velmeshev/run_harness_layouts.log 2>&1
echo "$(date '+%F %T') eval: layouts exit $?" >> $LOG
for arm in "${ARMS[@]}"; do python -u fig4a_resemblance.py --final $arm:pca50_k15_faw_r1_s0:harness --root_rule junction >> $OUTPATH/downstream/dev_velmeshev/run_harness_layouts.log 2>&1; done
echo "$(date '+%F %T') eval: finished (exit $?)" >> $LOG
