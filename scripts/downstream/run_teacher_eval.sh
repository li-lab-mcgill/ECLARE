#!/bin/bash
# Evaluate run_teacher_fig5.sh once tmux session $WAIT (default fig5_teacher) has ended: Fig. 5b candidate metrics / panels for the
# retrained teachers (eval mode, arms T_<id>) and their students (one dropout draw <job>_on, eval <job>), dead units, summary.
#   bash run_teacher_eval.sh   (in tmux) ; log $OUTPATH/downstream/dev_mdd/teacher/eval.log
cd "$(dirname "$0")"
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
PY=${PY:-$HOME/.conda/envs/eclare_env/bin/python}
LOG=${LOG:-$OUTPATH/downstream/dev_mdd/teacher/eval.log}; mkdir -p "$(dirname "$LOG")"
WAIT=${WAIT:-fig5_teacher}
TEACHERS=(${TEACHERS:-f5Tpub f5Tp0m10 f5Tcm10 f5Tp0m100 f5Tcm100}); STUDENTS=(${STUDENTS:-Spub Sc003 Sp3c}); SEEDS=(${SEEDS:-0 1 2})
while tmux has-session -t "=$WAIT" 2>/dev/null; do sleep 60; done
ARMS=(); CFGS=()
for t in "${TEACHERS[@]}"; do
    ARMS+=("T_$t")
    for c in "${STUDENTS[@]}"; do CFGS+=("$t$c"); for s in "${SEEDS[@]}"; do ARMS+=("$t$c${s}_on" "$t$c$s"); done; done
done
export MKL_THREADING_LAYER=GNU CUDA_VISIBLE_DEVICES="" TEACHER_EXTRA="${TEACHERS[*]}" LOOK_EXTRA="${CFGS[*]}"
echo "$(date '+%F %T') candidates: ${#ARMS[@]} arms" >> "$LOG"
$PY fig5_candidates.py --arms "${ARMS[@]}" --workers ${WORKERS:-12} >> "$LOG" 2>&1
echo "$(date '+%F %T') dead units" >> "$LOG"
$PY fig5_dead_units.py >> "$LOG" 2>&1
$PY summarize_fig5_candidates.py > /dev/null 2>> "$LOG"
echo "$(date '+%F %T') eval done" >> "$LOG"
