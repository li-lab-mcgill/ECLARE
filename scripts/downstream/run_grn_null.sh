#!/bin/bash
## Random-pairing replicates of the female ExN pseudobulks (null for the recurrence of TF-TG statistics across pairings;
## see scompreg_recompute.py). Pair stage only: scompreg_recompute.py reads the saved SEACells pseudobulks.
## C0 already exists (run_grn_arms.sh); C1 shares its name and settings with the C1 arm of run_grn_arms2.sh, which reuses the units.
cd "$(dirname "$0")"
OUT=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}/downstream/mdd_grn
run_null() {
  local seed=$1 gpu=$2
  PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES=$gpu python -u mdd_grn.py --name "C$seed" --pairing random --seed "$seed" \
    --groups female_ExN --stages pair --n_jobs 2 > "$OUT/C${seed}_fExN.log" 2>&1
  echo "$(date '+%F %T') null C$seed female_ExN finished (exit $?)" >> "$OUT/arms.log"
}
run_null 1 1 & run_null 2 2 & run_null 3 3 & run_null 4 5 &
wait
