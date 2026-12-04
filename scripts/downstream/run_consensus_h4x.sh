#!/bin/bash
## Male groups with exact sex matching for the 15 Fig. 3-student runs (2026-12-02). The analysis settings of the manuscript match 'male'
## as a substring of the sex label, so its 'male' groups pool all donors (36 cases / 31 controls instead of 17 / 16). Same students,
## SEACell seeds and other settings as run_consensus_h4.sh; only --sex_match exact, male groups only, pair + group stages.
##   H4B<s>pub[_r<k>]x   (female groups are identical under both settings and are taken from the h4 runs)
## Waits for run_consensus_h4.sh ("chain finished"), then launches every run as memory allows. Log: $OUTPATH/downstream/mdd_grn/consensus_h4x.log
cd "$(dirname "$0")"
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
OUT=$OUTPATH/downstream/mdd_grn
LOG=$OUT/consensus_h4x.log
MIN_FREE_GB=${MIN_FREE_GB:-60}; PER_RUN_GB=${PER_RUN_GB:-15}; STAGGER=${STAGGER:-60}; NJOBS=${NJOBS:-2}
MALE="male_Ast male_End male_ExN male_InN male_Mic male_OPC male_Oli"
until grep -q 'chain finished' $OUT/consensus_h4.log 2>/dev/null; do sleep 120; done
RUNS=()
for k in 0 1 2; do for s in 0 1 2 3 4; do
  if [ $k -eq 0 ]; then RUNS+=("H4B${s}pubx $s 0"); else RUNS+=("H4B${s}pub_r${k}x $s $k"); fi
done; done
run_one() {
  local arm=$1 s=$2 k=$3
  if [ -f "$OUT/$arm/groups/male_Oli/results.pkl" ] && [ -f "$OUT/$arm/groups/male_ExN/results.pkl" ]; then echo "$(date '+%F %T') run $arm already done" >> $LOG; return; fi
  echo "$(date '+%F %T') run $arm start (student $s, seed $k)" >> $LOG
  PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES= MKL_THREADING_LAYER=GNU \
    python -u mdd_grn.py --name $arm --model harness:downstream/harness_students/P0lB/MDD/$s --dropout off --seed $k \
    --sex_match exact --groups $MALE --stages pair group --n_jobs $NJOBS > $OUT/$arm.log 2>&1
  echo "$(date '+%F %T') run $arm finished (exit $?)" >> $LOG
}
echo "$(date '+%F %T') chain start: ${#RUNS[@]} runs, n_jobs $NJOBS" >> $LOG
for spec in "${RUNS[@]}"; do
  read arm s k <<< "$spec"
  while true; do
    avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
    diskfree=$(df -BG --output=avail $OUTPATH | tail -1 | tr -dc '0-9')
    if [ "$avail" -ge $((MIN_FREE_GB + PER_RUN_GB)) ] && [ "$diskfree" -ge 3 ]; then break; fi
    sleep 60
  done
  run_one $arm $s $k &
  sleep $STAGGER
done
echo "$(date '+%F %T') all launched" >> $LOG
wait
echo "$(date '+%F %T') chain finished" >> $LOG
