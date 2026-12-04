#!/bin/bash
# Auto-evaluation for the Fig. 5 branch search (2026-11-30): every minute, finished students listed in $WATCH (one job name per line,
# e.g. dmLw003e6s0; '#' = comment; lines can be appended while it runs) that have no fig5_branch.py result yet are evaluated in one batch,
# arms <job without 'dm'>_off (eval mode) and _on (one dropout draw, seed 0) [+ MODES, e.g. MODES="mc8"]. Exits after IDLE minutes without
# new work once no tmux session fig5_q* is left.
#   bash run_fig5_branch_auto.sh   (in tmux) ; logs $OUTPATH/downstream/dev_mdd/branch/auto_<n>.log
cd "$(dirname "$0")"
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
B=$OUTPATH/downstream/dev_mdd/branch
WATCH=${WATCH:-$B/watch.txt}
MODES=(off on ${MODES:-})
IDLE=${IDLE:-30}
n=0; idle=0
while true; do
    A=()
    while read -r j; do
        [ -z "$j" ] && continue; [[ "$j" == \#* ]] && continue
        [ -f "$OUTPATH/kd_clip_mdd_$j/MDD/PFC_Zhu/0/model_uri.txt" ] || continue
        for m in "${MODES[@]}"; do
            [ -f "$B/arms/${j#dm}_$m.json" ] || [ -f "$B/arms/${j#dm}_$m.lock" ] || A+=("${j#dm}_$m=kd_clip_mdd_$j:$m")
        done
    done < <(tac "$WATCH")
    A=("${A[@]:0:${BATCH:-12}}")
    if [ ${#A[@]} -gt 0 ]; then
        n=$((n + 1)); idle=0
        echo "$(date '+%F %T') batch $n: ${A[*]}" >> "$B/auto2.log"
        WORKERS=${WORKERS:-6} bash run_fig5_branch_eval.sh "auto2_$n" "${A[@]}"
        echo "$(date '+%F %T') batch $n done" >> "$B/auto2.log"
    else
        idle=$((idle + 1))
        if [ $idle -ge "$IDLE" ] && ! tmux ls 2>/dev/null | grep -q '^fig5_q\|^fig5_r'; then break; fi
        sleep 60
    fi
done
echo "$(date '+%F %T') auto-evaluation finished" >> "$B/auto2.log"
