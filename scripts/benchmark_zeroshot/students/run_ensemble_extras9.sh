#!/bin/bash
## Helper chain (2026-11-12 07:35): second job slot on lightly used GPUs for the last arms of ens_extras8 (MMD weight 3 with / without
## the ATAC-only microglia removal; consensus OT with it) and of ens_extras2 / ens_extras3 (seed ensembles with consensus OT).
## Cooperative (leaves claimed by another instance are skipped).
## usage: bash run_ensemble_extras9.sh <gpu> [<gpu> ...]
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
PY=~/.conda/envs/eclare_env/bin/python; P='p0+mmd10+mid'; G="$@"
SW="$PY $HERE/regime_sweep.py --max_cpu 2 --gpus $G"
$SW --methods eclare --reps 0 1 2 --configs p0+mmd3+mid p0+mmd3+mid+noMicATAC $P+otfused+fraw+noMicATAC
$SW --methods eclareseed --reps 0 1 2 --configs $P+otfused+fraw
echo "$(date +%T) extras9 chain finished"
