#!/bin/bash
# early group stage for female ExN (units already paired) in the first four GRN arms
cd "$(dirname "$0")"
OUT=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}/downstream/mdd_grn
for spec in "P1s0 --model eclare_mdd_16103846:0 --dropout on --seed 0" "P2 --model eclare_mdd_16103846:0 --dropout off" "N6 --model eclare_mdd_ds6new0:0 --dropout off" "C0 --pairing random --seed 0"; do
  set -- $spec; name=$1; shift
  PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES= python -u mdd_grn.py --name $name "$@" --groups female_ExN --stages group summary --n_jobs 1 > "$OUT/${name}_fExN.log" 2>&1 &
done
wait
