#!/bin/bash
# Queue of Fig. 5 KD-CLIP MDD students (2026-11-30, branch search; see fig5_branch.py). Each lane (one per entry of GPUS) repeatedly
# takes the first unclaimed line of $QUEUE and trains it; lines can be appended while the queue runs. Line format:
#   <job> <seed> <clip teacher id> <epochs> [eclare_run.py arguments]      ('#' = comment)
# e.g. dmLw003e30s0 0 04163347 30 --mmd_weight 0.03 --mmd_clean --mmd_sigmas 0.02 0.05 0.1 0.2 0.35
# All students: KD-CLIP with the PFC_Zhu teacher (--source_dataset PFC_Zhu), MDD ExN only, features 6816_by_55284.
# Claimed = $OUTPATH/kd_clip_mdd_<job>/.claim; done = .../MDD/PFC_Zhu/0/model_uri.txt. Lanes exit when nothing is left.
#   GPUS="1 2 3" QUEUE=... bash run_fig5_queue.sh   (in tmux) ; log $LOG
cd "$(dirname "$0")"
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
QUEUE=${QUEUE:-$OUTPATH/downstream/dev_mdd/branch/queue.txt}
LOG=${LOG:-$OUTPATH/downstream/dev_mdd/branch/train.log}; mkdir -p "$(dirname "$LOG")"
GPUS=(${GPUS:-1 2 3 4 5 6 7 8 9})

next_job() {  # prints the claimed line, or nothing
    local l job
    while read -r l; do
        [ -z "$l" ] && continue; [[ "$l" == \#* ]] && continue
        job=${l%% *}
        [ -f "$OUTPATH/kd_clip_mdd_$job/MDD/PFC_Zhu/0/model_uri.txt" ] && continue
        mkdir -p "$OUTPATH/kd_clip_mdd_$job"
        if mkdir "$OUTPATH/kd_clip_mdd_$job/.claim" 2>/dev/null; then echo "$l"; return; fi
    done < "$QUEUE"
}

lane() {
    local g=$1 line job seed teacher epochs args
    while true; do
        line=$(next_job)
        [ -z "$line" ] && break
        read -r job seed teacher epochs args <<< "$line"
        echo "$(date '+%F %T') start $job gpu $g: teacher $teacher, $epochs epochs, $args --seed $seed" >> "$LOG"
        ./train_student.sh "$job" "$g" MDD "$teacher" 6816_by_55284 "$epochs" --source_dataset PFC_Zhu --mdd_exn_only $args --seed "$seed" > /dev/null 2>&1
        if [ -f "$OUTPATH/kd_clip_mdd_$job/MDD/PFC_Zhu/0/model_uri.txt" ]; then r=ok; else r=FAILED; fi
        echo "$(date '+%F %T') end $job $r" >> "$LOG"
    done
}
echo "$(date '+%F %T') queue start: lanes on GPUs ${GPUS[*]}" >> "$LOG"
for i in "${!GPUS[@]}"; do lane "${GPUS[$i]}" & sleep 20; done
wait
echo "$(date '+%F %T') queue empty, all lanes done" >> "$LOG"
