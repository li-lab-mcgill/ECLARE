#!/bin/bash
# Evaluate Fig. 5 branch-search arms (fig5_branch.py) in the background: bash run_fig5_branch_eval.sh <log name> NAME=JOB:MODE ...
cd "$(dirname "$0")"
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs} DATAPATH=${DATAPATH:-/home/mcb/users/dmannk/scMultiCLIP/data}
export ECLARE_ROOT=${ECLARE_ROOT:-/home/mcb/users/dmannk/scMultiCLIP/ECLARE} MKL_THREADING_LAYER=GNU
LOG=$OUTPATH/downstream/dev_mdd/branch/$1.log; shift
$HOME/.conda/envs/eclare_env/bin/python fig5_branch.py --workers ${WORKERS:-6} --arms "$@" > "$LOG" 2>&1
