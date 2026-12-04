#!/bin/bash
# Fig. 3 GRN analysis re-run for each arm (see README.md). Four arms at a time; each arm processes 3 groups in parallel.
#   P1s<k>  published student (eclare_mdd_16103846), dropout on at inference (as published), seed k
#   P2      published student, dropout off
#   R6      published-regime student retrained with the current package (eclare_mdd_ds6pub0), dropout on
#   N6 / N4 new-regime student, 6 teachers as published / 4 brain teachers (eclare_mdd_ds6new0 / ds4new0), dropout off
#   C<k>    random pairing within each group (negative control), seed k
#   *x      the same with corrected analysis settings: exact sex matching, Spearman peak-gene correlation
cd "$(dirname "$0")"
OUT=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}/downstream/mdd_grn
mkdir -p "$OUT"
FIX="--sex_match exact --peak_gene_corr spearman"
ARMS=(
  "P1s0 --model eclare_mdd_16103846:0 --dropout on --seed 0"
  "P2 --model eclare_mdd_16103846:0 --dropout off"
  "N6 --model eclare_mdd_ds6new0:0 --dropout off"
  "C0 --pairing random --seed 0"
  "P1s1 --model eclare_mdd_16103846:0 --dropout on --seed 1"
  "R6 --model eclare_mdd_ds6pub0:0 --dropout on --seed 0"
  "P2x --model eclare_mdd_16103846:0 --dropout off $FIX"
  "N6x --model eclare_mdd_ds6new0:0 --dropout off $FIX"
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
printf '%s\n' "${ARMS[@]}" | xargs -P 4 -I{} bash -c 'run_arm {}'
echo "$(date '+%F %T') all arms finished" >> "$OUT/arms.log"
