#!/bin/bash
# Fig. 3 under consensus OT (2026-11-12). MDD students with the 6 teachers of the published Fig. 3 model (clip_mdd_15093733), new regime
# (as eclare_mdd_ds6new0), 5 seeds per OT rule:
#   ds6con<s>  consensus OT (one OT plan on the mean of the teachers' cosine similarities), KD mixture unchanged
#   ds6los<s>  consensus OT and KD mixture with LOSO teacher weights (loso_teacher_weights.py)
#   ds6new<s>  argmax OT (current code), seeds 1-4 (seed 0 = existing ds6new0)
# then, per student, the female ExN pairing / SEACells / sc-compReg units of mdd_grn.py (arms N6c<s>, N6l<s>, N6s<s>).
# Two training lanes (one GPU each, ~45 min per student, ~75 GB RAM: every teacher's copy of the MDD data is loaded) and a GRN queue
# of 3 (CPU; each waits for its student).
cd "$(dirname "$0")"
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
OUT=$OUTPATH/downstream/mdd_grn
LOG=$OUTPATH/downstream/consensus/run_mdd.log
W=$OUTPATH/downstream/consensus/loso_weights_MDD_clip_mdd_15093733.json
NEW="--num_units 256 --num_layers 2 --fixed_temperatures --distil_lambda 0.1 --dropout_p 0 --mmd_weight 10 --mmd_sigmas 0.02 0.05 0.1 0.2 0.35"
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

lane 1 ds6con0:0:con ds6los0:0:los ds6con2:2:con ds6los2:2:los ds6con4:4:con ds6new1:1:new ds6new3:3:new &
lane 2 ds6con1:1:con ds6los1:1:los ds6con3:3:con ds6los3:3:los ds6los4:4:los ds6new2:2:new ds6new4:4:new &
printf '%s\n' "N6c0 ds6con0" "N6c1 ds6con1" "N6l0 ds6los0" "N6l1 ds6los1" "N6c2 ds6con2" "N6c3 ds6con3" "N6l2 ds6los2" "N6l3 ds6los3" \
  "N6c4 ds6con4" "N6l4 ds6los4" "N6s1 ds6new1" "N6s2 ds6new2" "N6s3 ds6new3" "N6s4 ds6new4" \
  | xargs -P 3 -L 1 bash -c 'grn_arm "$0" "$1"' &
wait
echo "$(date '+%F %T') run_consensus_mdd finished" >> $LOG
