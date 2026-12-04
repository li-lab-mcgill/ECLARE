#!/bin/bash
## Helper chain (2026-11-12 07:30): composition mismatch (microglia removed from the target's ATAC training nuclei only, noMicATAC)
## cost the new regime 0.30 of microglia identity vs 0.06 in the published regime. Is it the MMD term, and does consensus OT change
## it? (1) consensus OT with the mismatch; (2) MMD weight 3 instead of 10, without and with the mismatch (dose-response).
## Cooperative with the other ens_extras chains (leaves claimed by another instance are skipped).
## usage: bash run_ensemble_extras8.sh <gpu> [<gpu> ...]
HERE=$(cd "$(dirname "$0")" && pwd)
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
PY=~/.conda/envs/eclare_env/bin/python; P='p0+mmd10+mid'; G="$@"
SW="$PY $HERE/regime_sweep.py --max_cpu 2 --gpus $G"
echo "$(date +%T) consensus OT, ATAC training without microglia"; $SW --methods eclare --reps 0 1 2 --configs $P+otfused+fraw+noMicATAC
echo "$(date +%T) MMD weight 3, with and without the mismatch"; $SW --methods eclare --reps 0 1 2 --configs p0+mmd3+mid p0+mmd3+mid+noMicATAC
echo "$(date +%T) extras8 chain finished"
