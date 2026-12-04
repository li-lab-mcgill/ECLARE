#!/bin/bash
# Re-run of ds4los1 (seed 1, LOSO-weighted consensus OT, 4 brain teachers), which run_consensus_mdd4.sh lost at 22:40 on 2026-11-12
# (killed while the server ran out of memory: LOSO students use ~73 GB each and swap was full), and its GRN arm N4l1.
# Waits for run_consensus_mdd4.sh to finish (so no two LOSO students overlap more than in the original lanes), then trains on the
# first GPU among 1-3 and runs the female ExN pairing / SEACells / sc-compReg units, exactly as run_consensus_mdd4.sh.
cd "$(dirname "$0")"
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
OUT=$OUTPATH/downstream/mdd_grn
LOG=$OUTPATH/downstream/consensus/run_mdd4.log
W=$OUTPATH/downstream/consensus/loso_weights_MDD4_clip_mdd_15093733.json
NEW="--ignore_sources mouse_brain_10x pbmc_10x --num_units 256 --num_layers 2 --fixed_temperatures --distil_lambda 0.1 --dropout_p 0 --mmd_weight 10 --mmd_sigmas 0.02 0.05 0.1 0.2 0.35"
done_student() { [ -f "$OUTPATH/eclare_mdd_$1/MDD/0/umap_embeddings.png" ]; }

until grep -q "run_consensus_mdd4 finished" $LOG; do sleep 120; done
GPU=${GPU:-1}
if ! done_student ds4los1; then
  rm -f "$OUTPATH/eclare_mdd_ds4los1/FAILED"
  echo "$(date '+%F %T') train ds4los1 (gpu $GPU; re-run)" >> $LOG
  ./train_student.sh ds4los1 $GPU MDD 15093733 17563_by_100000 10 $NEW --seed 1 --align_teacher_weighting consensus --teacher_weights_json $W \
    > "$OUTPATH/eclare_mdd_ds4los1/train.log" 2>&1
  if done_student ds4los1; then echo "$(date '+%F %T') trained ds4los1" >> $LOG; else echo "$(date '+%F %T') FAILED ds4los1 (re-run; see eclare_mdd_ds4los1/train.log)" >> $LOG; touch "$OUTPATH/eclare_mdd_ds4los1/FAILED"; exit 1; fi
fi
if [ ! -f "$OUT/N4l1/units/female_ExN_Case/scompreg.pkl" ] || [ ! -f "$OUT/N4l1/units/female_ExN_Control/scompreg.pkl" ]; then
  echo "$(date '+%F %T') grn N4l1" >> $LOG
  PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES= python -u mdd_grn.py --name N4l1 --model eclare_mdd_ds4los1:0 --dropout off \
    --groups female_ExN --stages pair --n_jobs 2 > "$OUT/N4l1_fExN.log" 2>&1
  echo "$(date '+%F %T') grn N4l1 finished (exit $?)" >> $LOG
fi
echo "$(date '+%F %T') run_consensus_mdd4_fix finished" >> $LOG
