#!/bin/bash
## Harness Fig. 4 students on the PACKAGE teachers and input features (user request 2026-11-30): student_native.py --package_inputs
## clip_cortex_velmeshev_25165730 (package CLIP teachers PFC_Zhu / PFC_V1_Wang, one replicate each, on the package files aligned to their
## source) + the package student feature files (9,584 genes x 66,620 peaks), used as stored. Harness nuclei / splits of replicate 0,
## student seeds 0-2. Only the two settings whose package students formed the VIP / CGE bulge:
##   HPc<s>  pkgclean_s<s>_ep10   Fig. 4 setting: dropout 0.3 + clean-pass MMD 10   (package KL seeds 1-2: inner bulge)
##   HPn<s>  pkgp0_s<s>_ep10      Figs 2-3 setting: no dropout + MMD 10              (package L0-L2: separate VIP / CGE branch)
## then dev_velmeshev.py on the arms. Log: $OUTPATH/student_regime/velmeshev_harness.log
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
LOG=$OUTPATH/student_regime/velmeshev_harness.log
DOWN=/home/mcb/users/dmannk/scMultiCLIP/ECLARE/scripts/downstream
S=$HERE/run_velmeshev_student.sh
PKG="--package_inputs clip_cortex_velmeshev_25165730"
SPECS=("HPc0 pkgclean_s0_ep10 4 $PKG --mmd_clean --student_seed 0"
       "HPn0 pkgp0_s0_ep10 5 $PKG --dropout_p 0 --student_seed 0"
       "HPc1 pkgclean_s1_ep10 6 $PKG --mmd_clean --student_seed 1"
       "HPn1 pkgp0_s1_ep10 7 $PKG --dropout_p 0 --student_seed 1"
       "HPc2 pkgclean_s2_ep10 8 $PKG --mmd_clean --student_seed 2"
       "HPn2 pkgp0_s2_ep10 9 $PKG --dropout_p 0 --student_seed 2")
i=0
for spec in "${SPECS[@]}"; do
  read arm tag gpu args <<< "$spec"
  ( sleep $((i * 120)); bash $S $tag $gpu 0 10 $args > $OUTPATH/student_regime/vel_pk_$arm.stdout 2>&1 ) &
  i=$((i + 1))
done
wait
export PATH=$HOME/.conda/envs/eclare_env/bin:$PATH DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data MKL_THREADING_LAYER=GNU PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=
cd $DOWN
STUD=(); for spec in "${SPECS[@]}"; do read arm tag gpu args <<< "$spec"
  grep -q "student $tag rep 0 embedded (exit 0)" $LOG && STUD+=("$arm:harness:student_regime/velmeshev/eclare_$tag/Cortex_Velmeshev/all/0"); done
echo "$(date '+%F %T') pkginputs eval: ${STUD[*]}" >> $LOG
python -u dev_velmeshev.py --students "${STUD[@]}" --skip_stored --tag harness_pkginputs > $OUTPATH/downstream/dev_velmeshev/run_harness_pkginputs.log 2>&1
echo "$(date '+%F %T') pkginputs eval: dev_velmeshev exit $?" >> $LOG
