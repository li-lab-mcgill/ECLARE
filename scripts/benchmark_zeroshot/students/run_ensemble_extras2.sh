#!/bin/bash
## Winning ensembling rule (consensus OT on the raw mean of the teacher similarities, KD mixture unchanged: config otfused+fraw) in the
## other experiments; starts when tmux session ens_sweep (exact name) has exited. usage: bash run_ensemble_extras2.sh <gpu> [<gpu> ...]
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
PY=~/.conda/envs/eclare_env/bin/python; P='p0+mmd10+mid'; G="$@"
SW="$PY $HERE/regime_sweep.py --max_cpu 4 --gpus $G"
while tmux has-session -t =ens_sweep 2>/dev/null; do sleep 60; done
echo "$(date +%T) published regime + MDD + degraded"; $SW --methods eclare --reps 0 1 2 --configs otfused+fraw
$SW --targets MDD --methods eclare --reps 0 1 2 --configs $P+otfused+fraw
$SW --methods eclaredeg --reps 0 --configs $P+otfused+fraw
echo "$(date +%T) withheld microglia"; $SW --methods eclarenomic eclarenomic1 --reps 0 --configs $P+otfused+fraw
echo "$(date +%T) subsets"; $SW --methods eclare2 eclareseed --reps 0 1 2 --configs $P+otfused+fraw
echo "$(date +%T) extras2 chain finished"
