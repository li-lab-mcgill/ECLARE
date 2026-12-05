#!/bin/bash -l
## Zero-shot benchmark of Fig. 2a (zero-shot benchmark): every method is trained on a paired source dataset and embeds the
## RNA and ATAC nuclei of a held-out paired target dataset separately; metrics are computed centrally on identical nuclei.
## Offline (Stage 0, setup_envs.sh, creates the new environments). Resumable: rerun with the same ID to continue.
##   bash scripts/benchmark_zeroshot/run_zeroshot_benchmark.sh [driver options, see zeroshot_driver.py --help]
## Usually launched detached: bash scripts/benchmark_zeroshot/tmux_zeroshot_benchmark.sh [GPU_IDS] [driver options]

export ECLARE_ROOT=${ECLARE_ROOT:?set ECLARE_ROOT}
export OUTPATH=${OUTPATH:?set OUTPATH}
export DATAPATH=${DATAPATH:?set DATAPATH}
export ZS_INPUTS=${OUTPATH}/zeroshot_inputs
cd $ECLARE_ROOT
exec python -u scripts/benchmark_zeroshot/zeroshot_driver.py "$@"
