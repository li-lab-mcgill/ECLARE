#!/bin/bash
# Fig. 3 under consensus OT, human brain teachers only (2026-11-12; user: no mouse brain / PBMC teachers by default). MDD students with the
# 4 brain teachers of clip_mdd_15093733 (--ignore_sources mouse_brain_10x pbmc_10x), new regime (as eclare_mdd_ds4new0), 5 seeds per rule:
#   ds4con<s>  consensus OT (one OT plan on the mean of the teachers' cosine similarities), KD mixture unchanged
#   ds4los<s>  consensus OT and KD mixture with LOSO teacher weights (loso_teacher_weights.py)
#   ds4new<s>  argmax OT (current code), seeds 1-4 (seed 0 = existing ds4new0, GRN arm N4)
# then, per student, the female ExN pairing / SEACells / sc-compReg units of mdd_grn.py (arms N4c<s>, N4l<s>, N4s<s>).
# LOSO weights first (proxy estimator, 4 teachers), then three training lanes and a GRN queue of 3 (CPU; each waits for its student).
cd "$(dirname "$0")"
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
OUT=$OUTPATH/downstream/mdd_grn
LOG=$OUTPATH/downstream/consensus/run_mdd4.log
W=$OUTPATH/downstream/consensus/loso_weights_MDD4_clip_mdd_15093733.json
NEW="--ignore_sources mouse_brain_10x pbmc_10x --num_units 256 --num_layers 2 --fixed_temperatures --distil_lambda 0.1 --dropout_p 0 --mmd_weight 10 --mmd_sigmas 0.02 0.05 0.1 0.2 0.35"
export OUT LOG
done_student() { [ -f "$OUTPATH/eclare_mdd_$1/MDD/0/umap_embeddings.png" ]; }
export -f done_student

train() {  # job seed gpu rule
  local job=$1 seed=$2 gpu=$3 rule=$4 extra=""
  done_student $job && return
  if [ "$rule" = con ]; then extra="--align_teacher_weighting consensus"; fi
  if [ "$rule" = los ]; then
    until [ -f "$W" ]; do sleep 60; done
    extra="--align_teacher_weighting consensus --teacher_weights_json $W"
  fi
  echo "$(date '+%F %T') train $job (gpu $gpu)" >> $LOG
  ./train_student.sh $job $gpu MDD 15093733 17563_by_100000 10 $NEW --seed $seed $extra > /dev/null 2>&1
  if done_student $job; then echo "$(date '+%F %T') trained $job" >> $LOG; else echo "$(date '+%F %T') FAILED $job" >> $LOG; touch "$OUTPATH/eclare_mdd_$job/FAILED"; fi
}
lane() {  # gpu job:seed:rule ...
  local gpu=$1; shift
  for spec in "$@"; do IFS=: read job seed rule <<< "$spec"; train $job $seed $gpu $rule; done
}
grn_arm() {  # arm job
  local arm=$1 job=$2
  until done_student $job || [ -f "$OUTPATH/eclare_mdd_$job/FAILED" ]; do sleep 60; done
  done_student $job || return
  if [ -f "$OUT/$arm/units/female_ExN_Case/scompreg.pkl" ] && [ -f "$OUT/$arm/units/female_ExN_Control/scompreg.pkl" ]; then return; fi
  echo "$(date '+%F %T') grn $arm" >> $LOG
  PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES= python -u mdd_grn.py --name $arm --model eclare_mdd_$job:0 --dropout off \
    --groups female_ExN --stages pair --n_jobs 2 > "$OUT/${arm}_fExN.log" 2>&1
  echo "$(date '+%F %T') grn $arm finished (exit $?)" >> $LOG
}
export -f grn_arm

if [ ! -f "$W" ]; then
  echo "$(date '+%F %T') LOSO weights (4 brain teachers)" >> $LOG
  CUDA_VISIBLE_DEVICES=1 $HOME/.conda/envs/eclare_env/bin/python loso_teacher_weights.py --clip_job clip_mdd_15093733 --target MDD \
    --proxy_job clip_10161404 --ignore_sources mouse_brain_10x pbmc_10x --out "$W.tmp" > $OUTPATH/downstream/consensus/loso_MDD4.log 2>&1 && mv "$W.tmp" "$W"
fi
lane 1 ds4con0:0:con ds4los0:0:los ds4con3:3:con ds4los3:3:los ds4new1:1:new &
lane 2 ds4con1:1:con ds4los1:1:los ds4con4:4:con ds4los4:4:los ds4new2:2:new &
lane 3 ds4con2:2:con ds4los2:2:los ds4new3:3:new ds4new4:4:new &
printf '%s\n' "N4c0 ds4con0" "N4c1 ds4con1" "N4c2 ds4con2" "N4l0 ds4los0" "N4l1 ds4los1" "N4l2 ds4los2" "N4c3 ds4con3" "N4c4 ds4con4" \
  "N4l3 ds4los3" "N4l4 ds4los4" "N4s1 ds4new1" "N4s2 ds4new2" "N4s3 ds4new3" "N4s4 ds4new4" \
  | xargs -P 3 -L 1 bash -c 'grn_arm "$0" "$1"' &
wait
echo "$(date '+%F %T') run_consensus_mdd4 finished" >> $LOG
