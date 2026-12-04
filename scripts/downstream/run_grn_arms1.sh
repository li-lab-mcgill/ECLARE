#!/bin/bash
# first GRN arms (resume), four at a time
cd "$(dirname "$0")"
OUT=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}/downstream/mdd_grn
ARMS=(
  "P1s0 --model eclare_mdd_16103846:0 --dropout on --seed 0"
  "P2 --model eclare_mdd_16103846:0 --dropout off"
  "N6 --model eclare_mdd_ds6new0:0 --dropout off"
  "C0 --pairing random --seed 0"
)
run_arm() {
  local name=$1; shift
  local gpu=$(( $(echo -n "$name" | cksum | cut -d' ' -f1) % 10 ))
  PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES=$gpu python -u mdd_grn.py --name "$name" "$@" --n_jobs 3 >> "$OUT/$name.log" 2>&1
  echo "$(date '+%F %T') arm $name finished (exit $?)" >> "$OUT/arms.log"
}
export -f run_arm; export OUT
printf '%s\n' "${ARMS[@]}" | xargs -P 4 -I{} bash -c 'run_arm {}'
