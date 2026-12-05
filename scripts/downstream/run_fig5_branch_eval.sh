#!/bin/bash
# Evaluate Fig. 5 branch-search arms (fig5_branch.py) in the background: bash run_fig5_branch_eval.sh <log name> NAME=JOB:MODE ...
cd "$(dirname "$0")"
export OUTPATH=${OUTPATH:?set OUTPATH} DATAPATH=${DATAPATH:?set DATAPATH}
export ECLARE_ROOT=${ECLARE_ROOT:?set ECLARE_ROOT} MKL_THREADING_LAYER=GNU
LOG=$OUTPATH/downstream/dev_mdd/branch/$1.log; shift
python fig5_branch.py --workers ${WORKERS:-6} --arms "$@" > "$LOG" 2>&1
