#!/bin/bash
## Teacher-ensemble experiments, helper chain (2026-11-11): joins the main ensemble queue (cooperative claims with tmux ens_sweep /
## ens_sweep2), then degraded teachers, teacher subsets / seeds, MDD (new regime), withheld microglia, early-stopped teachers.
## usage: bash run_ensemble_extras.sh <gpu> [<gpu> ...]
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
PY=~/.conda/envs/eclare_env/bin/python; P='p0+mmd10+mid'; G="$@"
SW="$PY $HERE/regime_sweep.py --max_cpu 4 --gpus $G"
MAIN=$(cat $OUTPATH/student_regime/ens_sweep_configs.txt)
echo "$(date +%T) main ensemble queue"; $SW --methods eclare --reps 0 1 2 --configs $P+otpub otpub $P+otfused+fraw $MAIN
echo "$(date +%T) degraded teachers"; $SW --methods eclaredeg --reps 0 --configs $P $P+otfused+kdfused $P+otfused+kdfused+fraw $P+otfused+kdfused+wloso
echo "$(date +%T) subsets and seeds"; $SW --methods eclare2 eclareseed --reps 0 1 2 --configs $P
echo "$(date +%T) MDD"; $SW --targets MDD --methods eclare --reps 0 1 2 --configs $P $P+otfused+kdfused $P+otfused+kdfused+wloso $P+otpub
$SW --targets MDD --methods kdclip --reps 0 1 2 --configs $P
echo "$(date +%T) withheld microglia"; $SW --methods eclarenomic eclarenomic1 kdclipnomic --reps 0 --configs $P
$SW --methods eclare --reps 0 1 2 --configs $P+noMicATAC noMicATAC
echo "$(date +%T) early-stopped teachers"; $PY $HERE/train_teacher_variants.py --mode ep20 --reps 0 --gpus $G
$SW --methods eclareep20 kdclipep20 --reps 0 --configs $P
echo "$(date +%T) extras chain finished"
