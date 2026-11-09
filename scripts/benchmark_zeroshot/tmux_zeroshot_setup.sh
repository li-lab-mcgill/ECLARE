#!/bin/bash
## Launch Stage 0 of the zero-shot benchmark (environment creation, needs internet) in a detached tmux session, see setup_envs.sh
##   bash scripts/benchmark_zeroshot/tmux_zeroshot_setup.sh
## Attach with: tmux attach -t zs_setup   (detach: Ctrl-b d). The script can be relaunched after a network failure; finished steps are skipped.

SESSION=zs_setup
ECLARE_ROOT=/home/mcb/users/dmannk/scMultiCLIP/ECLARE
STATE_DIR=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}/zeroshot_setup
mkdir -p $STATE_DIR
LOG=$STATE_DIR/setup_$(date +%d%H%M%S).log

if tmux has-session -t $SESSION 2>/dev/null; then
    echo "tmux session $SESSION already exists, attach with: tmux attach -t $SESSION (or close it with: tmux kill-session -t $SESSION)"
    exit 1
fi

tmux new-session -d -s $SESSION "cd $ECLARE_ROOT && bash -l scripts/benchmark_zeroshot/setup_envs.sh $STATE_DIR 2>&1 | tee $LOG; echo; echo 'Setup finished, press Enter to close'; read"
echo "Started tmux session $SESSION, log: $LOG"
echo "Attach with: tmux attach -t $SESSION"
