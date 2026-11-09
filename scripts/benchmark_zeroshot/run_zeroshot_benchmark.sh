#!/bin/bash -l
## Zero-shot benchmark of Fig. 2a (reviewer comments R1.1, R1.2, R3.m2): every method is trained on a paired source dataset and embeds the
## RNA and ATAC nuclei of a held-out paired target dataset separately; metrics are computed centrally on identical nuclei.
## Offline (Stage 0, setup_envs.sh, creates the new environments). Resumable: rerun with the same ID to continue.
##   bash scripts/benchmark_zeroshot/run_zeroshot_benchmark.sh [driver options, see zeroshot_driver.py --help]
## Usually launched detached: bash scripts/benchmark_zeroshot/tmux_zeroshot_benchmark.sh [GPU_IDS] [driver options]

export ECLARE_ROOT=/home/mcb/users/dmannk/scMultiCLIP/ECLARE
export OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
export DATAPATH=${DATAPATH:-/home/mcb/users/dmannk/scMultiCLIP/data}
export ZS_INPUTS=${OUTPATH}/zeroshot_inputs
cd $ECLARE_ROOT
exec $HOME/.conda/envs/eclare_env/bin/python -u scripts/benchmark_zeroshot/zeroshot_driver.py "$@"
