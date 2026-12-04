#!/bin/bash
# Latent-collapse fixes for the Fig. 5 KD-CLIP student (PFC_Zhu teacher clip_mdd_04163347, MDD ExN only, 100 epochs; 2026-11-13).
# The new-regime students (dmnew0-2: dropout 0 + MMD 10) collapse to sparse one-hot latents (final ReLU + L2). Candidates, seeds 0-2:
#   dmlin     dropout 0   + MMD 10              + linear final layer
#   dmp1c     dropout 0.1 + MMD 10 (clean pass)               (eval-mode inference)
#   dmp1clin  dropout 0.1 + MMD 10 (clean pass) + linear
#   dmp3c     dropout 0.3 + MMD 10 (clean pass)               (published dropout, eval-mode inference)
#   dmp3clin  dropout 0.3 + MMD 10 (clean pass) + linear
#   dmlinnm   dropout 0   (no MMD)              + linear      (does the linear head alone keep modalities mixed?)
#   dmpublin  published regime (dropout 0.3, learned temperatures) + linear
# Jobs run in LANES parallel lanes (GPU list below); seed 0 of every config first. Skips jobs whose model_uri.txt exists.
#   bash run_collapse_fig5.sh   (in tmux) ; log $OUTPATH/downstream/dev_mdd/collapse/run_fig5.log
cd "$(dirname "$0")"
OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
LOG=$OUTPATH/downstream/dev_mdd/collapse/run_fig5.log; mkdir -p "$(dirname "$LOG")"
GPUS=(${GPUS:-1 2 3 4 1 2})
MID="--mmd_sigmas 0.02 0.05 0.1 0.2 0.35"
declare -A CFG
CFG[dmlin]="--dropout_p 0 --mmd_weight 10 $MID --fixed_temperatures --final_activation none"
CFG[dmp1c]="--dropout_p 0.1 --mmd_weight 10 --mmd_clean $MID --fixed_temperatures"
CFG[dmp1clin]="--dropout_p 0.1 --mmd_weight 10 --mmd_clean $MID --fixed_temperatures --final_activation none"
CFG[dmp3c]="--mmd_weight 10 --mmd_clean $MID --fixed_temperatures"
CFG[dmp3clin]="--mmd_weight 10 --mmd_clean $MID --fixed_temperatures --final_activation none"
CFG[dmlinnm]="--dropout_p 0 --fixed_temperatures --final_activation none"
CFG[dmpublin]="--final_activation none"
ORDER=(dmlin dmp1c dmp1clin dmp3c dmp3clin dmlinnm dmpublin)

JOBS=()
for s in 0 1 2; do for c in "${ORDER[@]}"; do JOBS+=("$c$s|$s|${CFG[$c]}"); done; done

lane() {  # lane index, gpu
    local i=$1 g=$2 k=0
    for j in "${JOBS[@]}"; do
        if [ $((k % ${#GPUS[@]})) -eq "$i" ]; then
            IFS='|' read -r job seed args <<< "$j"
            if [ -f "$OUTPATH/kd_clip_mdd_$job/MDD/PFC_Zhu/0/model_uri.txt" ]; then
                echo "$(date '+%F %T') skip $job (done)" >> "$LOG"
            else
                echo "$(date '+%F %T') start $job gpu $g: $args --seed $seed" >> "$LOG"
                ./train_student.sh "$job" "$g" MDD 04163347 6816_by_55284 100 --source_dataset PFC_Zhu --mdd_exn_only $args --seed "$seed" > /dev/null 2>&1
                if [ -f "$OUTPATH/kd_clip_mdd_$job/MDD/PFC_Zhu/0/model_uri.txt" ]; then r=ok; else r=FAILED; fi
                echo "$(date '+%F %T') end $job $r" >> "$LOG"
            fi
        fi
        k=$((k + 1))
    done
}
echo "$(date '+%F %T') start: ${#JOBS[@]} jobs, lanes on GPUs ${GPUS[*]}" >> "$LOG"
for i in "${!GPUS[@]}"; do lane "$i" "${GPUS[$i]}" & sleep 20; done
wait
echo "$(date '+%F %T') all done" >> "$LOG"
