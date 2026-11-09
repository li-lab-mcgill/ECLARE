#!/bin/bash
## Launch the zero-shot benchmark driver in a detached tmux session (survives network disconnections), see run_zeroshot_benchmark.sh
##   bash scripts/benchmark_zeroshot/tmux_zeroshot_benchmark.sh [GPU_IDS] [driver options, e.g. --methods glue,multivi --id <ID>]
## Progress: cat $OUTPATH/zeroshot_benchmark_<ID>/status.md   (ID in $OUTPATH/zeroshot_benchmark_current.txt)
## Attach with: tmux attach -t zeroshot   (detach: Ctrl-b d). Relaunching resumes where it stopped.

GPU_IDS=${1:-1,2,3,4,5,7}
shift
SESSION=${ZS_SESSION:-zeroshot}
ECLARE_ROOT=/home/mcb/users/dmannk/scMultiCLIP/ECLARE
OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
LOG=$OUTPATH/zeroshot_driver_$(date +%d%H%M%S).log

if tmux has-session -t $SESSION 2>/dev/null; then
    echo "tmux session $SESSION already exists, attach with: tmux attach -t $SESSION (or close it with: tmux kill-session -t $SESSION)"
    exit 1
fi

tmux new-session -d -s $SESSION "cd $ECLARE_ROOT && bash scripts/benchmark_zeroshot/run_zeroshot_benchmark.sh --gpus $GPU_IDS $* 2>&1 | tee $LOG; echo; echo 'Driver finished, press Enter to close'; read"
echo "Started tmux session $SESSION on GPUs $GPU_IDS, log: $LOG"
echo "Attach with: tmux attach -t $SESSION"
