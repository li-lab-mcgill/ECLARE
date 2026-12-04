#!/bin/bash
# Theme H synthetic level L: the driver part of run_synthetic.sh only (clip_reembed, glue, glue_batch, harmony_ga, harmony_ga_mod on the
# perturbed DLPFC_Anderson / Midbrain_Adams, replicate 0), in $OUTPATH/batch_benchmark/synb<L>.   bash run_synthetic_driver.sh L GPU_SLOTS
L=$1; DGPUS=$2
OUT=/home/mcb/users/dmannk/scMultiCLIP/outputs
ROOT=$OUT/batch_benchmark/synb$L; IN=$OUT/zeroshot_inputs_synb$L
mkdir -p $ROOT/native_benchmark_08111004; ln -sfn $OUT/clip_teacher_nat08111004 $ROOT/clip_teacher_nat08111004
## evaluator self-test: passed in the main benchmark (same evaluator; the test reads a published CLIP leaf under the main $OUTPATH)
cp -n $OUT/native_benchmark_08111004/selftest.json $ROOT/native_benchmark_08111004/selftest.json
cd /home/mcb/users/dmannk/scMultiCLIP/ECLARE && OUTPATH=$ROOT ZS_INPUTS=$IN TEACHER_ROOT=$OUT DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data \
  $HOME/.conda/envs/eclare_env/bin/python -u scripts/benchmark_zeroshot/native_driver.py --id 08111004 --benchmarks native_paired \
  --targets DLPFC_Anderson,Midbrain_Adams --reps 0 --methods clip_reembed,harmony_ga,harmony_ga_mod,glue,glue_batch \
  --gpus $DGPUS --gate 0 --cpu_slots 1 --eval_slots 1 --min_free_gb ${MIN_FREE:-150} --busy_mb 6000 > $ROOT/driver.log 2>&1
echo "$(date '+%F %T') driver finished" >> $ROOT/driver.log
