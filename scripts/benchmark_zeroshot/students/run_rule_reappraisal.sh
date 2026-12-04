#!/bin/bash
## Plain vs LOSO consensus OT reappraisal (user request 2026-11-24): fill the gaps of the rule comparison.
##  1. degraded teachers: shuffled pairs (shuf) reps 1-2 on the 4 paired targets and MDD; confidently wrong (ctswap) reps 1-2 on the
##     paired targets, reps 0-2 on MDD
##  2. LOSO weights with the degraded teacher (ensemble_diagnostics.py --deg) for every (target, rep, degraded source)
##  3. P0 students (no dropout + MMD): one teacher degraded, argmax / plain consensus / LOSO consensus, reps 0-2 (rep 0 paired exists);
##     MDD 2- and 3-teacher subsets under argmax (plain and LOSO exist)
##  4. P2 students (dropout + clean-pass MMD): same rules; k = 2 subsets (paired, MDD), k = 3 subsets (MDD), degraded teachers rep 0
## Resumable: every stage skips finished leaves. Log: $OUTPATH/student_regime/rule_reappraisal.log
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=/home/mcb/users/dmannk/scMultiCLIP/outputs ZS_INPUTS=/home/mcb/users/dmannk/scMultiCLIP/outputs/zeroshot_inputs
export DATAPATH=/home/mcb/users/dmannk/scMultiCLIP/data PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export MKL_THREADING_LAYER=GNU CUDA_DEVICE_ORDER=PCI_BUS_ID
PY=$HOME/.conda/envs/eclare_env/bin/python
GA=(1 2 3 4); GB=(5 7 8 9); GALL="1 2 3 4 5 7 8 9"
PAIRED="DLPFC_Anderson Midbrain_Adams DLPFC_Ma PFC_Zhu"
P0=p0+mmd10+mid; P2=clean+mmd10+mid
R0="$P0 $P0+otfused+fraw $P0+otfused+fraw+wloso"; R2="$P2 $P2+otfused+fraw $P2+otfused+fraw+wloso"

echo "$(date '+%F %T') stage 1: degraded teachers"
$PY $HERE/train_teacher_variants.py --mode shuf --targets $PAIRED MDD --reps 1 2 --gpus ${GA[@]} &
$PY $HERE/train_teacher_variants.py --mode ctswap --targets $PAIRED --reps 1 2 --gpus ${GB[@]} &
wait
$PY $HERE/train_teacher_variants.py --mode ctswap --targets MDD --reps 0 1 2 --gpus $GALL || exit 1

echo "$(date '+%F %T') stage 2: LOSO weights with one degraded teacher"
G=($GALL); i=0
for mode in shuf ctswap; do
  OUT=$OUTPATH/student_regime/ensemble_diag_$mode; mkdir -p $OUT
  for r in 0 1 2; do for t in $PAIRED MDD; do for s in $PAIRED; do
    [ $s == $t ] && continue
    [ -f $OUT/weights_${t}_${r}_deg_$s.json ] && continue
    g=${G[$((i % ${#G[@]}))]}
    ( CUDA_VISIBLE_DEVICES=$g $PY $HERE/ensemble_diagnostics.py --target $t --rep $r --deg $s --deg_mode $mode --outdir $OUT \
        > $OUT/log_${t}_${r}_$s.txt 2>&1; echo "$(date +%T) weights $mode $t rep $r deg $s (exit $?)" ) &
    i=$((i+1)); if (( i % ${#G[@]} == 0 )); then wait; fi
  done; done; done
done; wait
n=$(ls $OUTPATH/student_regime/ensemble_diag_{shuf,ctswap}/weights_*_deg_*.json | wc -l); echo "weights files: $n (expect 96)"

echo "$(date '+%F %T') stage 3: P0 students"
$PY $HERE/regime_sweep.py --methods eclaredeg eclarectswap --targets $PAIRED MDD --reps 0 1 2 --gpus $GALL --configs $R0
$PY $HERE/regime_sweep.py --methods eclare2 eclare3 --targets MDD --reps 0 1 2 --gpus $GALL --configs $P0

echo "$(date '+%F %T') stage 4: P2 students"
$PY $HERE/regime_sweep.py --methods eclare2 --targets $PAIRED MDD --reps 0 1 2 --gpus $GALL --configs $R2
$PY $HERE/regime_sweep.py --methods eclare3 --targets MDD --reps 0 1 2 --gpus $GALL --configs $R2
$PY $HERE/regime_sweep.py --methods eclaredeg eclarectswap --targets $PAIRED MDD --reps 0 --gpus $GALL --configs $R2  # reps 1-2 later if needed
echo "$(date '+%F %T') ALLDONE"
