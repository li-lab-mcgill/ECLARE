#!/bin/bash
## Fig. 3b-3d consensus with a consistent teacher set (user 2026-12-02): sc-compReg runs (all 14 groups, all stages, published analysis
## settings, dropout off) for the five Fig. 3 students P0lB seeds 0-4 (four human brain teachers, harness, 4 epochs) x three SEACell seeds
## (mdd_grn.py --seed 0/1/2; with dropout off the pairing is deterministic, the seed changes the SEACell construction).
##   H4B<s>pub      --seed 0   (H4B0pub exists, 2026-11-30)
##   H4B<s>pub_r<k> --seed k
## Launches every run as soon as memory allows (MemAvailable above MIN_FREE_GB + PER_RUN_GB), STAGGER seconds apart, CPU only.
## Log: $OUTPATH/downstream/mdd_grn/consensus_h4.log ("run <arm> finished (exit N)", "all launched", "chain finished").
cd "$(dirname "$0")"
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
OUT=$OUTPATH/downstream/mdd_grn
LOG=$OUT/consensus_h4.log
MIN_FREE_GB=${MIN_FREE_GB:-60}
PER_RUN_GB=${PER_RUN_GB:-15}
STAGGER=${STAGGER:-120}
NJOBS=${NJOBS:-2}
RUNS=()
for s in 1 2 3 4; do RUNS+=("H4B${s}pub $s 0"); done
for k in 1 2; do for s in 0 1 2 3 4; do RUNS+=("H4B${s}pub_r${k} $s $k"); done; done

run_one() {  # run_one <arm> <student seed> <analysis seed>
  local arm=$1 s=$2 k=$3
  if [ -f "$OUT/$arm/summary_groups.csv" ]; then echo "$(date '+%F %T') run $arm already done" >> $LOG; return; fi
  echo "$(date '+%F %T') run $arm start (student $s, seed $k)" >> $LOG
  PATH=$HOME/.conda/envs/eclare_env/bin:$PATH CUDA_VISIBLE_DEVICES= MKL_THREADING_LAYER=GNU \
    python -u mdd_grn.py --name $arm --model harness:downstream/harness_students/P0lB/MDD/$s --dropout off --seed $k --n_jobs $NJOBS \
    > $OUT/$arm.log 2>&1
  echo "$(date '+%F %T') run $arm finished (exit $?)" >> $LOG
}

echo "$(date '+%F %T') chain start: ${#RUNS[@]} runs, n_jobs $NJOBS" >> $LOG
for spec in "${RUNS[@]}"; do
  read arm s k <<< "$spec"
  while true; do
    avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
    diskfree=$(df -BG --output=avail $OUTPATH | tail -1 | tr -dc '0-9')
    if [ "$avail" -ge $((MIN_FREE_GB + PER_RUN_GB)) ] && [ "$diskfree" -ge 4 ]; then break; fi
    sleep 60
  done
  run_one $arm $s $k &
  sleep $STAGGER
done
echo "$(date '+%F %T') all launched" >> $LOG
wait
echo "$(date '+%F %T') chain finished" >> $LOG
