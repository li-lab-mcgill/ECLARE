#!/bin/bash
## Helper chain (2026-11-12 04:30): the robust variant of the winning rule, consensus OT on the LOSO-weighted raw mean of the
## teacher similarities with LOSO-weighted mixture KD (config +otfused+fraw+wloso), with one broken teacher (shuffled pairs) and with
## the clean teachers; then the clean counterpart of the broken-teacher arm "consensus raw + log-linear KD". Cooperative with the
## other ens_extras chains (leaves claimed by another instance are skipped).
## usage: bash run_ensemble_extras7.sh <gpu> [<gpu> ...]
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
PY=~/.conda/envs/eclare_env/bin/python; P='p0+mmd10+mid'; G="$@"
SW="$PY $HERE/regime_sweep.py --max_cpu 2 --gpus $G"
echo "$(date +%T) broken teacher, LOSO-weighted consensus"; $SW --methods eclaredeg --reps 0 --configs $P+otfused+fraw+wloso
echo "$(date +%T) clean teachers, LOSO-weighted consensus"; $SW --methods eclare --reps 0 1 2 --configs $P+otfused+fraw+wloso
echo "$(date +%T) clean teachers, consensus raw + log-linear KD"; $SW --methods eclare --reps 0 1 2 --configs $P+otfused+kdfused+fraw
echo "$(date +%T) extras7 chain finished"
