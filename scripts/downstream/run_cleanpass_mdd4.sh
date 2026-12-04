#!/bin/bash
# Fig. 3 with the clean-pass student family (2026-11-16; user: Fig. 2 candidates in both families, Fig. 3 follows the Fig. 2 choice).
# MDD students with the 4 human brain teachers of clip_mdd_15093733 (--ignore_sources mouse_brain_10x pbmc_10x), trained with dropout 0.3
# and the modality MMD on a dropout-free forward pass (--mmd_clean), as the Fig. 4 KL student; eval-mode embedding; 5 seeds per rule:
#   ds4kc<s>  consensus OT (uniform weights)                     -> GRN arm K4c<s>
#   ds4kl<s>  consensus OT and KD mixture with LOSO weights       -> GRN arm K4l<s>
# then, per student, the female ExN pairing / SEACells / sc-compReg units of mdd_grn.py (dropout off).
# Two training lanes (each MDD student ~75 GB RAM) and a GRN queue of 2 (CPU).   GPUS="1 2" bash run_cleanpass_mdd4.sh
cd "$(dirname "$0")"
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs} MKL_THREADING_LAYER=GNU
OUT=$OUTPATH/downstream/mdd_grn
LOG=$OUTPATH/downstream/consensus/run_cleanpass_mdd4.log
W=$OUTPATH/downstream/consensus/loso_weights_MDD4_clip_mdd_15093733.json
REG="--ignore_sources mouse_brain_10x pbmc_10x --num_units 256 --num_layers 2 --fixed_temperatures --distil_lambda 0.1 --dropout_p 0.3 --mmd_weight 10 --mmd_clean --mmd_sigmas 0.02 0.05 0.1 0.2 0.35 --align_teacher_weighting consensus"
read -r G1 G2 <<< "${GPUS:-1 2}"
export OUT LOG
done_student() { [ -f "$OUTPATH/eclare_mdd_$1/MDD/0/umap_embeddings.png" ]; }
export -f done_student

train() {  # job seed gpu rule
  local job=$1 seed=$2 gpu=$3 rule=$4 extra=""
  done_student $job && return
  if [ "$rule" = kl ]; then extra="--teacher_weights_json $W"; fi
  echo "$(date '+%F %T') train $job (gpu $gpu)" >> $LOG
  ./train_student.sh $job $gpu MDD 15093733 17563_by_100000 10 $REG --seed $seed $extra > $OUTPATH/downstream/consensus/train_$job.log 2>&1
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
  PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u mdd_grn.py \
    --name $arm --model eclare_mdd_$job:0 --dropout off --groups female_ExN --stages pair --n_jobs 2 > "$OUT/${arm}_fExN.log" 2>&1
  echo "$(date '+%F %T') grn $arm finished (exit $?)" >> $LOG
}
export -f grn_arm

echo "$(date '+%F %T') run_cleanpass_mdd4 start (gpus $G1 $G2)" >> $LOG
( lane $G1 ds4kl0:0:kl ds4kc0:0:kc ds4kl2:2:kl ds4kc2:2:kc ds4kl4:4:kl &
  lane $G2 ds4kl1:1:kl ds4kc1:1:kc ds4kl3:3:kl ds4kc3:3:kc ds4kc4:4:kc &
  wait; echo "$(date '+%F %T') students finished" >> $LOG ) &
printf '%s\n' "K4l0 ds4kl0" "K4l1 ds4kl1" "K4c0 ds4kc0" "K4c1 ds4kc1" "K4l2 ds4kl2" "K4l3 ds4kl3" "K4c2 ds4kc2" "K4c3 ds4kc3" \
  "K4l4 ds4kl4" "K4c4 ds4kc4" | xargs -P 2 -L 1 bash -c 'grn_arm "$0" "$1"' &
wait
echo "$(date '+%F %T') run_cleanpass_mdd4 finished" >> $LOG
