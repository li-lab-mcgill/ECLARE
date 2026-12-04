#!/bin/bash
# Theme H (R2.6) synthetic technical batches, one level L (1-3): every method re-run on the perturbed targets (make_synthetic_batches.py;
# DLPFC_Anderson, Midbrain_Adams), replicate 0, in its own output root $OUTPATH/batch_benchmark/synb<L> (CLIP teachers: the existing
# source-trained teachers of clip_teacher_nat08111004, symlinked; they re-embed the perturbed target nuclei):
#   driver (native_driver.py): clip_reembed, glue, glue_batch (use_batch = synthetic batch), harmony_ga (modality + batch), harmony_ga_mod
#   students (regime_sweep.py): KD-CLIP new regime (3 sources) [+ STUDENT_KD extra configs], ECLARE new regime with consensus OT
#                               [+ STUDENT_EC extra configs, e.g. +badv0.3 +bmmd10; batch key = synthetic batch]
# then scib_eval.py --tag synb<L>.
#   bash run_synthetic.sh L DRIVER_GPUS(comma list) STUDENT_GPUS(comma list)
L=$1; DGPUS=$2; SGPUS=${3//,/ }
OUT=/home/mcb/users/dmannk/scMultiCLIP/outputs
ROOT=$OUT/batch_benchmark/synb$L; IN=$OUT/zeroshot_inputs_synb$L
BENCH=/home/mcb/users/dmannk/scMultiCLIP/ECLARE/scripts/benchmark_zeroshot
PY=$HOME/.conda/envs/eclare_env/bin/python
NEW=p0+mmd10+mid; CONS=$NEW+otfused+fraw
STUDENT_KD=${STUDENT_KD:-}; STUDENT_EC=${STUDENT_EC:-+badv0.3 +bmmd10}
mkdir -p $ROOT; ln -sfn $OUT/clip_teacher_nat08111004 $ROOT/clip_teacher_nat08111004
LOG=$ROOT/run.log
echo "$(date '+%F %T') level $L: driver gpus $DGPUS, student gpus $SGPUS" >> $LOG
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data
(cd /home/mcb/users/dmannk/scMultiCLIP/ECLARE && OUTPATH=$ROOT ZS_INPUTS=$IN TEACHER_ROOT=$OUT $PY -u $BENCH/native_driver.py --id 08111004 \
   --benchmarks native_paired --targets DLPFC_Anderson,Midbrain_Adams --reps 0 --methods clip_reembed,glue,glue_batch,harmony_ga,harmony_ga_mod \
   --gpus $DGPUS --gate 0 --cpu_slots 2 --eval_slots 2 --min_free_gb 60 --busy_mb 6000 > $ROOT/driver.log 2>&1) &
KDC="$NEW"; for c in $STUDENT_KD; do KDC="$KDC $NEW$c"; done
ECC="$CONS"; for c in $STUDENT_EC; do ECC="$ECC $CONS$c"; done
(cd $BENCH/students && OUTPATH=$ROOT ZS_INPUTS=$IN $PY -u regime_sweep.py --configs $ECC --methods eclare --targets DLPFC_Anderson Midbrain_Adams \
   --reps 0 --gpus $SGPUS --max_cpu 2 > $ROOT/students_eclare.log 2>&1
 OUTPATH=$ROOT ZS_INPUTS=$IN $PY -u regime_sweep.py --configs $KDC --methods kdclip --targets DLPFC_Anderson Midbrain_Adams \
   --reps 0 --gpus $SGPUS --max_cpu 2 > $ROOT/students_kdclip.log 2>&1) &
wait
echo "$(date '+%F %T') level $L: runs finished; scib_eval" >> $LOG
REPS=0 P=2 bash $BENCH/batch/run_scib_eval.sh synb$L $IN $ROOT $ROOT/student_regime DLPFC_Anderson Midbrain_Adams >> $LOG 2>&1
echo "$(date '+%F %T') level $L: done" >> $LOG
