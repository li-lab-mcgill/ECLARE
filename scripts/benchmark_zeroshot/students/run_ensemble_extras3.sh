#!/bin/bash
## Helper chain for the teacher-ensemble extras (2026-11-12): MDD students in the new regime (current rule, consensus OT on the raw mean
## of the teacher similarities; KD-CLIP), then teacher subsets / seed ensembles with both rules (R2.4, R3.2), then the remaining MDD
## rules. Cooperative with tmux ens_extras / ens_extras2: leaves already claimed by another instance are skipped.
## usage: bash run_ensemble_extras3.sh <gpu> [<gpu> ...]
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
PY=~/.conda/envs/eclare_env/bin/python; P='p0+mmd10+mid'; G="$@"
SW="$PY $HERE/regime_sweep.py --max_cpu 4 --gpus $G"
echo "$(date +%T) MDD"; $SW --targets MDD --methods eclare --reps 0 1 2 --configs $P $P+otfused+fraw
$SW --targets MDD --methods kdclip --reps 0 1 2 --configs $P
echo "$(date +%T) subsets and seeds"; $SW --methods eclare2 eclareseed --reps 0 1 2 --configs $P $P+otfused+fraw
echo "$(date +%T) MDD, other rules"; $SW --targets MDD --methods eclare --reps 0 1 2 --configs $P+otpub $P+otfused+kdfused $P+otfused+kdfused+wloso
echo "$(date +%T) extras3 chain finished"
