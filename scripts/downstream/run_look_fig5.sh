#!/bin/bash
# Fig. 5 KD-CLIP students for a published-looking co-embedding under the updated regime (2026-11-15).
# Published look = dropout in training and one dropout draw at inference. A published-regime retrain with few dead first-layer nuclei
# (dmpub0, arm R0_on) keeps the two-branch layout (layout rho 0.78); dropout 0.3 + clean-pass MMD 10 + fixed temperatures (dmp3c) loses
# it (0.65). This grid separates the two changes. All: dropout 0.3 (default), ReLU final layer, MMD on a dropout-free pass, sigmas
# 0.02-0.35; PFC_Zhu teacher clip_mdd_04163347, MDD ExN only, 100 epochs, seeds 0-2. Job = <config><seed>:
#   dmLw1s / dmLw3s / dmLw10s   learned temperatures (published) + clean-pass MMD weight 1 / 3 / 10
#   dmFw1s / dmFw3s             fixed temperatures + clean-pass MMD weight 1 / 3      (weight 10 = dmp3c of run_collapse_fig5.sh)
#   dmFw0s                      fixed temperatures, no MMD                            (learned temperatures, no MMD = dmpub)
# Round 1 = the default ORDER; later rounds: ORDER="..." bash run_look_fig5.sh (configs below).
#   bash run_look_fig5.sh   (in tmux) ; log $OUTPATH/downstream/dev_mdd/look/run.log
cd "$(dirname "$0")"
OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
LOG=${LOG:-$OUTPATH/downstream/dev_mdd/look/run.log}; mkdir -p "$(dirname "$LOG")"
GPUS=(${GPUS:-1 2 3 4 5 6 7 8 9 1 2 3 4 5 6 7 8 9})
SEEDS=(${SEEDS:-0 1 2})
MID="--mmd_sigmas 0.02 0.05 0.1 0.2 0.35"
declare -A CFG
CFG[dmLw1s]="--mmd_weight 1 --mmd_clean $MID"
CFG[dmLw3s]="--mmd_weight 3 --mmd_clean $MID"
CFG[dmLw10s]="--mmd_weight 10 --mmd_clean $MID"
CFG[dmFw1s]="--mmd_weight 1 --mmd_clean $MID --fixed_temperatures"
CFG[dmFw3s]="--mmd_weight 3 --mmd_clean $MID --fixed_temperatures"
CFG[dmFw0s]="--fixed_temperatures"
# round 2 (ORDER="dmLw003s dmLw01s dmLw03s dmLx1s dmLx10s dmFx10s"): weights below 1; wide kernels (sigmas 0.1-2)
XW="--mmd_sigmas 0.1 0.2 0.5 1 2"
CFG[dmLw003s]="--mmd_weight 0.03 --mmd_clean $MID"
CFG[dmLw01s]="--mmd_weight 0.1 --mmd_clean $MID"
CFG[dmLw03s]="--mmd_weight 0.3 --mmd_clean $MID"
CFG[dmLx1s]="--mmd_weight 1 --mmd_clean $XW"
CFG[dmLx10s]="--mmd_weight 10 --mmd_clean $XW"
CFG[dmFx10s]="--mmd_weight 10 --mmd_clean $XW --fixed_temperatures"
# round 3 (2026-11-28; ORDER="dmA256s dmA256c003s dmA256c1s dmA128l3s dmA128l3c003s"): wider students, for dropout-off (eval) embeddings
# like the 256 x 2 students of Figs. 3-4; learned temperatures, dropout 0.3, published teacher
A256="--num_units 256 --num_layers 2"; A128="--num_units 128 --num_layers 3"
CFG[dmA256s]="$A256"
CFG[dmA256c003s]="$A256 --mmd_weight 0.03 --mmd_clean $MID"
CFG[dmA256c1s]="$A256 --mmd_weight 1 --mmd_clean $MID"
CFG[dmA128l3s]="$A128"
CFG[dmA128l3c003s]="$A128 --mmd_weight 0.03 --mmd_clean $MID"
# round 4 (2026-11-28; ORDER="dmA128l1s dmA128l2s dmA64l1s dmA64l2s dmA256l1s"): shallower students, same regime (no MMD)
CFG[dmA128l1s]="--num_units 128 --num_layers 1"
CFG[dmA128l2s]="--num_units 128 --num_layers 2"
CFG[dmA64l1s]="--num_units 64 --num_layers 1"
CFG[dmA64l2s]="--num_units 64 --num_layers 2"
CFG[dmA256l1s]="--num_units 256 --num_layers 1"
# round 5 (2026-11-28; ORDER="dmA96l3s dmA192l3s dmA128l4s dmA128l3c0003s dmA128l3c001s"): around 128 x 3, and very weak clean-pass MMD
CFG[dmA96l3s]="--num_units 96 --num_layers 3"
CFG[dmA192l3s]="--num_units 192 --num_layers 3"
CFG[dmA128l4s]="--num_units 128 --num_layers 4"
CFG[dmA128l3c0003s]="$A128 --mmd_weight 0.003 --mmd_clean $MID"
CFG[dmA128l3c001s]="$A128 --mmd_weight 0.01 --mmd_clean $MID"
# round 6 (2026-11-30; around dmLw003s, the closest two-branch look; ORDER="dmLw001s dmLp01w003s dmLp02w003s dmLp04w003s dmA80c003s
# dmA96c003s dmLl01w003s"): weaker clean-pass MMD; training dropout 0.1 / 0.2 / 0.4; widths 80 / 96; distillation weight 0.1 (published 0.006)
CFG[dmLw001s]="--mmd_weight 0.01 --mmd_clean $MID"
CFG[dmLp01w003s]="--dropout_p 0.1 --mmd_weight 0.03 --mmd_clean $MID"
CFG[dmLp02w003s]="--dropout_p 0.2 --mmd_weight 0.03 --mmd_clean $MID"
CFG[dmLp04w003s]="--dropout_p 0.4 --mmd_weight 0.03 --mmd_clean $MID"
CFG[dmA80c003s]="--num_units 80 --num_layers 3 --mmd_weight 0.03 --mmd_clean $MID"
CFG[dmA96c003s]="--num_units 96 --num_layers 3 --mmd_weight 0.03 --mmd_clean $MID"
CFG[dmLl01w003s]="--distil_lambda 0.1 --mmd_weight 0.03 --mmd_clean $MID"
ORDER=(${ORDER:-dmLw1s dmLw3s dmLw10s dmFw1s dmFw3s dmFw0s})

JOBS=()
for s in "${SEEDS[@]}"; do for c in "${ORDER[@]}"; do JOBS+=("$c$s|$s|${CFG[$c]}"); done; done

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
