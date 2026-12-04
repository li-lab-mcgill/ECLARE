#!/bin/bash
# Evaluate the students of run_look_fig5.sh once tmux session $WAIT (default fig5_look) has ended: dead first-layer nuclei, then the
# Fig. 5b candidates table / panels (one dropout draw and eval mode per student), then the summary.
#   bash run_look_eval.sh   (in tmux) ; log $OUTPATH/downstream/dev_mdd/look/eval.log
cd "$(dirname "$0")"
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
PY=${PY:-$HOME/.conda/envs/eclare_env/bin/python}
LOG=${LOG:-$OUTPATH/downstream/dev_mdd/look/eval.log}; mkdir -p "$(dirname "$LOG")"
WAIT=${WAIT:-fig5_look}
CONFIGS=(${CONFIGS:-dmLw1s dmLw3s dmLw10s dmFw1s dmFw3s dmFw0s}); SEEDS=(${SEEDS:-0 1 2})
while tmux has-session -t "=$WAIT" 2>/dev/null; do sleep 60; done
ARMS=()
for c in "${CONFIGS[@]}"; do for s in "${SEEDS[@]}"; do ARMS+=("${c}${s}_on" "${c}${s}"); done; done
export MKL_THREADING_LAYER=GNU CUDA_VISIBLE_DEVICES=""
echo "$(date '+%F %T') candidates: ${ARMS[*]}" >> "$LOG"
$PY fig5_candidates.py --arms "${ARMS[@]}" --workers ${WORKERS:-9} >> "$LOG" 2>&1
echo "$(date '+%F %T') dead units" >> "$LOG"
$PY fig5_dead_units.py >> "$LOG" 2>&1
$PY summarize_fig5_candidates.py > /dev/null 2>> "$LOG"
echo "$(date '+%F %T') eval done" >> "$LOG"
