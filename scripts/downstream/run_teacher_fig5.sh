#!/bin/bash
# Fig. 5 KD-CLIP with updated-regime teachers (2026-11-27). Goal: a published-looking Fig. 5b (students embedded with one dropout draw)
# where the update sits in the teacher. The PFC_Zhu CLIP teacher (published: clip_mdd_04163347, 256 x 1, dropout 0.3, no MMD, 100 epochs)
# is retrained (seed 0), then KD-CLIP students (dropout 0.3 in training, MDD ExN only, 100 epochs) are distilled from each teacher; the
# teacher is used in eval mode during distillation (package behaviour).
# Phase 1, teachers (job clip_mdd_<id>):
#   f5Tpub     published teacher regime, retrained (control for retraining noise)
#   f5Tp0m10   dropout 0   + MMD 10 (sigmas 0.02-0.35)
#   f5Tcm10    dropout 0.3 + MMD 10 on a dropout-free pass (clean pass)
#   f5Tp0m100, f5Tcm100   as above with MMD weight 100 (the CLIP loss of a teacher is ~10x a student's loss)
# Phase 2, students (job kd_clip_mdd_<teacher><student><seed>, seeds 0-2):
#   Spub   published student regime (learned temperatures, no MMD)
#   Sc003  + clean-pass MMD 0.03 (as dmLw003s)
#   Sp3c   fixed temperatures + clean-pass MMD 10 (as dmp3c)
# Lanes over GPUS; finished jobs (model_uri.txt) are skipped. Log $OUTPATH/downstream/dev_mdd/teacher/run.log
#   bash run_teacher_fig5.sh   (in tmux)
cd "$(dirname "$0")"
OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
LOG=${LOG:-$OUTPATH/downstream/dev_mdd/teacher/run.log}; mkdir -p "$(dirname "$LOG")"
GPUS=(${GPUS:-1 2 3 4 5 6 7 8 9 1 2 3 4 5 6 7 8 9})
MID="--mmd_sigmas 0.02 0.05 0.1 0.2 0.35"
declare -A TCFG SCFG
TCFG[f5Tpub]=""
TCFG[f5Tp0m10]="--dropout_p 0 --mmd_weight 10 $MID"
TCFG[f5Tcm10]="--mmd_weight 10 --mmd_clean $MID"
TCFG[f5Tp0m100]="--dropout_p 0 --mmd_weight 100 $MID"
TCFG[f5Tcm100]="--mmd_weight 100 --mmd_clean $MID"
TEACHERS=(${TEACHERS:-f5Tpub f5Tp0m10 f5Tcm10 f5Tp0m100 f5Tcm100})
SCFG[Spub]=""
SCFG[Sc003]="--mmd_weight 0.03 --mmd_clean $MID"
SCFG[Sp3c]="--mmd_weight 10 --mmd_clean $MID --fixed_temperatures"
STUDENTS=(${STUDENTS:-Spub Sc003 Sp3c}); SEEDS=(${SEEDS:-0 1 2})

run_lanes() {  # jobs array name; each job "kind|job|args"
    local -n jobs=$1
    lane() {
        local i=$1 g=$2 k=0
        for j in "${jobs[@]}"; do
            if [ $((k % ${#GPUS[@]})) -eq "$i" ]; then
                IFS='|' read -r kind job args <<< "$j"
                if [ "$kind" = T ]; then out="$OUTPATH/clip_mdd_$job/MDD/PFC_Zhu/0/model_uri.txt"; else out="$OUTPATH/kd_clip_mdd_$job/MDD/PFC_Zhu/0/model_uri.txt"; fi
                if [ -f "$out" ]; then
                    echo "$(date '+%F %T') skip $job (done)" >> "$LOG"
                else
                    echo "$(date '+%F %T') start $job gpu $g: $args" >> "$LOG"
                    if [ "$kind" = T ]; then
                        ./train_teacher.sh "$job" "$g" MDD PFC_Zhu 6816_by_55284 100 $args --seed 0 > /dev/null 2>&1
                    else
                        ./train_student.sh "$job" "$g" MDD ${job%%S*} 6816_by_55284 100 --source_dataset PFC_Zhu --mdd_exn_only $args > /dev/null 2>&1
                    fi
                    if [ -f "$out" ]; then r=ok; else r=FAILED; fi
                    echo "$(date '+%F %T') end $job $r" >> "$LOG"
                fi
            fi
            k=$((k + 1))
        done
    }
    local n=$(( ${#jobs[@]} < ${#GPUS[@]} ? ${#jobs[@]} : ${#GPUS[@]} ))
    for ((i = 0; i < n; i++)); do lane "$i" "${GPUS[$i]}" & sleep 20; done
    wait
}

TJOBS=(); for t in "${TEACHERS[@]}"; do TJOBS+=("T|$t|${TCFG[$t]}"); done
echo "$(date '+%F %T') phase 1: ${#TJOBS[@]} teachers" >> "$LOG"
run_lanes TJOBS
SJOBS=()
for s in "${SEEDS[@]}"; do for t in "${TEACHERS[@]}"; do for c in "${STUDENTS[@]}"; do
    SJOBS+=("S|${t}${c}${s}|${SCFG[$c]} --seed $s")
done; done; done
echo "$(date '+%F %T') phase 2: ${#SJOBS[@]} students" >> "$LOG"
run_lanes SJOBS
echo "$(date '+%F %T') all done" >> "$LOG"
