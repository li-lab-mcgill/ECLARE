#!/bin/bash
## VIP / CGE bulge pilots (user question 2026-11-30: how can the harness 10-epoch Fig. 4 students acquire the published VIP-dense bulge?).
## Seed-0 variants of the clean-pass harness student (dropout 0.3 + clean-pass MMD 10, 10 epochs), one lever each, plus clean-pass student
## seeds 1-2 distilled from the replicate-0 teachers (--rep 0 --student_seed s: teachers and splits of replicate 0).
##   arm      tag                  args
##   HVd01    clean_p01_ep10       --mmd_clean --dropout_p 0.1
##   HVm3     clean_mmd3_ep10      --mmd_clean --mmd_weight 3
##   HVnm     p03_nommd_ep10       --mmd_weight 0            (published regime: dropout 0.3, no MMD)
##   HVl03    clean_lam03_ep10     --mmd_clean --distil_lambda 0.3
##   HVt1     clean_t0s1_ep10      --mmd_clean --student_seed 1   (teachers replicate 0)
##   HVt2     clean_t0s2_ep10      --mmd_clean --student_seed 2   (teachers replicate 0)
## then dev_velmeshev.py on the arms (latents on the published nuclei). Log: $OUTPATH/student_regime/velmeshev_harness.log
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
LOG=$OUTPATH/student_regime/velmeshev_harness.log
DOWN=/home/mcb/users/dmannk/scMultiCLIP/ECLARE/scripts/downstream
S=$HERE/run_velmeshev_student.sh
SPECS=("HVd01 clean_p01_ep10 4 --mmd_clean --dropout_p 0.1"
       "HVm3 clean_mmd3_ep10 5 --mmd_clean --mmd_weight 3"
       "HVnm p03_nommd_ep10 6 --mmd_weight 0"
       "HVl03 clean_lam03_ep10 7 --mmd_clean --distil_lambda 0.3"
       "HVt1 clean_t0s1_ep10 8 --mmd_clean --student_seed 1"
       "HVt2 clean_t0s2_ep10 9 --mmd_clean --student_seed 2")
i=0
for spec in "${SPECS[@]}"; do
  read arm tag gpu args <<< "$spec"
  ( sleep $((i * 150)); bash $S $tag $gpu 0 10 $args > $OUTPATH/student_regime/vel_vb_$arm.stdout 2>&1 ) &
  i=$((i + 1))
done
wait
export PATH=$HOME/.conda/envs/eclare_env/bin:$PATH DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data MKL_THREADING_LAYER=GNU PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=
cd $DOWN
STUD=(); for spec in "${SPECS[@]}"; do read arm tag gpu args <<< "$spec"
  grep -q "student $tag rep 0 embedded (exit 0)" $LOG && STUD+=("$arm:harness:student_regime/velmeshev/eclare_$tag/Cortex_Velmeshev/all/0"); done
echo "$(date '+%F %T') vipbulge eval: ${STUD[*]}" >> $LOG
python -u dev_velmeshev.py --students "${STUD[@]}" --skip_stored --tag harness_vipbulge > $OUTPATH/downstream/dev_velmeshev/run_harness_vipbulge.log 2>&1
echo "$(date '+%F %T') vipbulge eval: dev_velmeshev exit $?" >> $LOG
