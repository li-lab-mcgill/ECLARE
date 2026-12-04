#!/bin/bash
# Latent-collapse fixes for the Fig. 5 KD-CLIP student, second batch (2026-11-13). The linear final layer removes the collapse but, with the
# MMD kernels of the new regime (sigmas 0.02-0.35), modalities separate: dense unit vectors are ~1.4 apart, where those kernels vanish.
# Wide kernels (sigmas 0.1-2):
#   dmlinx     dropout 0   + MMD 10 (wide) + linear
#   dmlinx30   dropout 0   + MMD 30 (wide) + linear
#   dmp3clinx  dropout 0.3 + MMD 10 (wide, clean pass) + linear   (eval and MC-dropout inference)
# Same conventions as run_collapse_fig5.sh; log $OUTPATH/downstream/dev_mdd/collapse/run_fig5b.log
cd "$(dirname "$0")"
OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
LOG=$OUTPATH/downstream/dev_mdd/collapse/run_fig5b.log; mkdir -p "$(dirname "$LOG")"
GPUS=(${GPUS:-5 6 7})
XW="--mmd_sigmas 0.1 0.2 0.5 1 2"
declare -A CFG
CFG[dmlinx]="--dropout_p 0 --mmd_weight 10 $XW --fixed_temperatures --final_activation none"
CFG[dmlinx30]="--dropout_p 0 --mmd_weight 30 $XW --fixed_temperatures --final_activation none"
CFG[dmp3clinx]="--mmd_weight 10 --mmd_clean $XW --fixed_temperatures --final_activation none"
ORDER=(dmlinx dmlinx30 dmp3clinx)
JOBS=()
for s in 0 1 2; do for c in "${ORDER[@]}"; do JOBS+=("$c$s|$s|${CFG[$c]}"); done; done
lane() {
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
