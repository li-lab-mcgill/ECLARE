#!/bin/bash
## Helper chain (2026-11-12): brings Theme D (teachers without microglia; ATAC training without microglia) and the early-stopped
## teachers forward; starts when tmux session ens_extras5 (exact name) has exited. Cooperative with tmux ens_extras / ens_extras2 /
## ens_extras3 (leaves and teachers claimed by another instance are skipped; claimed teachers are waited for).
## usage: bash run_ensemble_extras6.sh <gpu> [<gpu> ...]
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
PY=~/.conda/envs/eclare_env/bin/python; P='p0+mmd10+mid'; G="$@"
SW="$PY $HERE/regime_sweep.py --max_cpu 2 --gpus $G"
while tmux has-session -t =ens_extras5 2>/dev/null; do sleep 60; done
echo "$(date +%T) withheld microglia"; $SW --methods eclarenomic eclarenomic1 kdclipnomic --reps 0 --configs $P $P+otfused+fraw
$SW --methods eclare --reps 0 1 2 --configs $P+noMicATAC noMicATAC
echo "$(date +%T) early-stopped teachers"; $PY $HERE/train_teacher_variants.py --mode ep20 --reps 0 --gpus $G
$SW --methods eclareep20 kdclipep20 --reps 0 --configs $P $P+otfused+fraw
echo "$(date +%T) extras6 chain finished"
