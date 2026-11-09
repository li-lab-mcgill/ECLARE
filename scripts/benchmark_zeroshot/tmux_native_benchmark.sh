#!/bin/bash
## Launch the native-protocol benchmark driver (native_driver.py: Exp 1 paired targets, then Exp 2 MDD) in a detached tmux session
## (survives network disconnections). Relaunching with the same --id resumes where it stopped and adopts jobs still running.
##   bash scripts/benchmark_zeroshot/tmux_native_benchmark.sh [GPU_IDS] [driver options, e.g. --smoke_only --methods glue,multivi --id <ID>]
## Progress: cat $OUTPATH/native_benchmark_<ID>/status.md   (ID in $OUTPATH/native_benchmark_current.txt)
## Attach with: tmux attach -t native   (detach: Ctrl-b d)

GPU_IDS=${1:-1,2,3,4,5,7,8,9}
shift
SESSION=${NAT_SESSION:-native}
ECLARE_ROOT=/home/mcb/users/dmannk/scMultiCLIP/ECLARE
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
export DATAPATH=${DATAPATH:-/home/mcb/users/dmannk/scMultiCLIP/data}
export ZS_INPUTS=${OUTPATH}/zeroshot_inputs
LOG=$OUTPATH/native_driver_$(date +%d%H%M%S).log

if tmux has-session -t $SESSION 2>/dev/null; then
    echo "tmux session $SESSION already exists, attach with: tmux attach -t $SESSION (or close it with: tmux kill-session -t $SESSION)"
    exit 1
fi

tmux new-session -d -s $SESSION "cd $ECLARE_ROOT && OUTPATH=$OUTPATH DATAPATH=$DATAPATH ZS_INPUTS=$ZS_INPUTS $HOME/.conda/envs/eclare_env/bin/python -u scripts/benchmark_zeroshot/native_driver.py --gpus $GPU_IDS $* 2>&1 | tee $LOG; echo; echo 'Driver finished, press Enter to close'; read"
echo "Started tmux session $SESSION on GPUs $GPU_IDS, log: $LOG"
echo "Attach with: tmux attach -t $SESSION"
