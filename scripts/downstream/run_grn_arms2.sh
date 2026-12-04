#!/bin/bash
# remaining GRN arms (see run_grn_arms.sh), three at a time
cd "$(dirname "$0")"
OUT=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}/downstream/mdd_grn
FIX="--sex_match exact --peak_gene_corr spearman"
ARMS=(
  "P1s1 --model eclare_mdd_16103846:0 --dropout on --seed 1"
  "P2x --model eclare_mdd_16103846:0 --dropout off $FIX"
  "N6x --model eclare_mdd_ds6new0:0 --dropout off $FIX"
  "R6 --model eclare_mdd_ds6pub0:0 --dropout on --seed 0"
  "C0x --pairing random --seed 0 $FIX"
  "N4 --model eclare_mdd_ds4new0:0 --dropout off"
  "C1 --pairing random --seed 1"
)
run_arm() {
  local name=$1; shift
  local gpu=$(( $(echo -n "$name" | cksum | cut -d' ' -f1) % 10 ))
  PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES=$gpu python -u mdd_grn.py --name "$name" "$@" --n_jobs 3 > "$OUT/$name.log" 2>&1
  echo "$(date '+%F %T') arm $name finished (exit $?)" >> "$OUT/arms.log"
}
export -f run_arm; export OUT
printf '%s\n' "${ARMS[@]}" | xargs -P 3 -I{} bash -c 'run_arm {}'
echo "$(date '+%F %T') all arms finished" >> "$OUT/arms.log"
