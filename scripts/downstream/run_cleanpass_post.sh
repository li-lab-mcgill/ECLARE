#!/bin/bash
# Post-processing of the clean-pass runs (2026-11-16), CPU only; each part waits for its inputs.
#  part A  Fig. 3e substitute networks of the clean-pass GRN arms (K4c*, K4l*; run_cleanpass_mdd4.sh) next to the no-dropout 4-teacher sets
#          (compare_4t_clean/), their figures, and R2.7 part A (links vs genuinely paired DLPFC; paired_grn/consensus_*.csv, all sets)
#  part B  R2.7 part B (paired_grn_validation.py) with the LOSO consensus students of both families added (regimes cl, nl;
#          run_paired_students.sh REGIMES="cl nl"), 3 processes at a time
#   bash run_cleanpass_post.sh
HERE=$(cd "$(dirname "$0")" && pwd)
export PATH=$HOME/.conda/envs/eclare_env/bin:$PATH
source "$HERE/../../config/export_env_variables.sh" "$HERE/../../config/config.yaml" > /dev/null 2>&1
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
export ZS_INPUTS=$OUTPATH/zeroshot_inputs PYTHONNOUSERSITE=1 MKL_THREADING_LAYER=GNU OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
PY=$HOME/.conda/envs/eclare_env/bin/python
cd "$HERE"
SUB=$OUTPATH/downstream/mdd_grn/fig3e_substitute
PG=$OUTPATH/downstream/paired_grn
seq_arms() { local p=$1; echo ${p}0,${p}1,${p}2,${p}3,${p}4; }
SETS="original=P1s0,P1s1,P2,N6,R6 argmax=N4,N4s1,N4s2,N4s3,N4s4 consensus=$(seq_arms N4c) loso=$(seq_arms N4l) cleancons=$(seq_arms K4c) cleanloso=$(seq_arms K4l)"

part_a() {
  until grep -q "run_cleanpass_mdd4 finished" $OUTPATH/downstream/consensus/run_cleanpass_mdd4.log 2>/dev/null; do sleep 300; done
  echo "$(date '+%F %T') part A: fig3e_substitute"
  $PY fig3e_substitute.py --sets $SETS --outdir $SUB/compare_4t_clean > $SUB/compare_4t_clean.log 2>&1
  $PY fig3e_networks.py --compare_dir $SUB/compare_4t_clean --sets original argmax consensus loso cleancons cleanloso \
    --note '4 human brain teachers' --core_as_main '' >> $SUB/compare_4t_clean.log 2>&1
  echo "$(date '+%F %T') part A: links vs paired"
  $PY consensus_links_vs_paired.py --sets $SETS > $PG/consensus_links_clean.log 2>&1
  echo "$(date '+%F %T') part A finished (exit $?)"
}
part_b() {
  for T in DLPFC_Anderson DLPFC_Ma; do for rep in 0 1 2; do for R in cl nl; do
    until [ -f "$PG/students/$R/$T/$rep/latents_target_all.npz" ]; do sleep 120; done
  done; done; done
  echo "$(date '+%F %T') part B: validation"
  for T in DLPFC_Anderson DLPFC_Ma; do for rep in 0 1 2; do echo "$T $rep"; done; done | xargs -P 3 -L 1 bash -c \
    '$0 paired_grn_validation.py --targets "$1" --reps "$2" --regimes pub new cl nl --classes ExN InN Oli Ast --substitute_edges '"$SUB/substitute_de_tfs.csv $SUB/substitute_draft.csv"' > '"$PG"'/validation_$1_$2.log 2>&1; echo "$(date "+%F %T") $1 $2 exit $?"' $PY
  echo "$(date '+%F %T') part B finished"
}
part_a &
part_b &
wait
echo "$(date '+%F %T') run_cleanpass_post finished"
