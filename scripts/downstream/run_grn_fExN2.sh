#!/bin/bash
# early group stage for female ExN in further GRN arms (units already paired)
cd "$(dirname "$0")"
OUT=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}/downstream/mdd_grn
FIX="--sex_match exact --peak_gene_corr spearman"
for spec in "P1s1 --model eclare_mdd_16103846:0 --dropout on --seed 1" "N6x --model eclare_mdd_ds6new0:0 --dropout off $FIX"; do
  set -- $spec; name=$1; shift
  PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES= python -u mdd_grn.py --name $name "$@" --groups female_ExN --stages group summary --n_jobs 1 > "$OUT/${name}_fExN.log" 2>&1 &
done
wait
