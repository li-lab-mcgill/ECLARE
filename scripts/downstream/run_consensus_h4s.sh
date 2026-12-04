#!/bin/bash
## Spearman peak-gene correlation (corrected setting) for the Fig. 3-student runs, re-using their pairings and SEACells (mdd_grn_rescore.py).
##   <run>s    from the h4 runs (all 14 groups; male groups pool all donors)      after run_consensus_h4.sh
##   <run>xs   from the h4x runs (male groups, exact sex)                           after run_consensus_h4x.sh
## Fully corrected set = female groups of <run>s + male groups of <run>xs. Log: $OUTPATH/downstream/mdd_grn/consensus_h4s.log
cd "$(dirname "$0")"
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
OUT=$OUTPATH/downstream/mdd_grn
LOG=$OUT/consensus_h4s.log
PAR=${PAR:-5}
H4=(); for s in 0 1 2 3 4; do H4+=("H4B${s}pub"); done; for k in 1 2; do for s in 0 1 2 3 4; do H4+=("H4B${s}pub_r${k}"); done; done
rescore() {  # rescore <src> <name> [groups...]
  local src=$1 name=$2; shift 2
  echo "$(date '+%F %T') rescore $name start" >> $LOG
  local G=(); if [ $# -gt 0 ]; then G=(--groups "$@"); fi
  PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES= MKL_THREADING_LAYER=GNU TMPDIR=$OUTPATH/downstream/mdd_grn \
    python -u mdd_grn_rescore.py --src $src --name $name --peak_gene_corr spearman --n_jobs 2 "${G[@]}" > $OUT/$name.log 2>&1
  echo "$(date '+%F %T') rescore $name finished (exit $?)" >> $LOG
}
batch() {  # batch <suffix_in> <suffix_out> [groups...]: PAR at a time
  local sin=$1 sout=$2; shift 2
  local i=0
  for r in "${H4[@]}"; do
    rescore ${r}${sin} ${r}${sout} "$@" &
    i=$((i + 1)); if [ $((i % PAR)) -eq 0 ]; then wait; fi
  done
  wait
}
echo "$(date '+%F %T') waiting for consensus_h4" >> $LOG
until grep -q 'chain finished' $OUT/consensus_h4.log 2>/dev/null; do sleep 120; done
batch "" "s"
echo "$(date '+%F %T') h4s done; waiting for consensus_h4x" >> $LOG
until grep -q 'chain finished' $OUT/consensus_h4x.log 2>/dev/null; do sleep 120; done
batch "x" "xs" male_Ast male_End male_ExN male_InN male_Mic male_OPC male_Oli
echo "$(date '+%F %T') chain finished" >> $LOG
