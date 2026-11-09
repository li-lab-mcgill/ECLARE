#!/bin/bash -l
## Stage 0 of the zero-shot benchmark (Fig. 2a): create the conda environments of the new diagonal baselines.
## This is the only stage that needs internet. Every step is retried with exponential backoff, and finished steps are skipped,
## so after a network failure the script can simply be rerun (or relaunched with tmux_zeroshot_setup.sh).
##   seurat5_env      R 4.3, Seurat 5.1.0 (bridge integration), Signac 1.14.0, hdf5r      (fallback: R 4.4 with current Seurat/Signac)
##   scbutterfly_env  python 3.9, torch 1.13.1 (CUDA 11.7), scButterfly 0.0.9
##   sccross_env      python 3.9, torch 1.13.1 (CUDA 11.7), scCross 1.0.7.1, bedtools
## Also fetches BibTeX entries of scCross and Cobolt (manuscript, R1.2) into ${STATE_DIR}/bib_additions.bib.
## Usage: bash scripts/benchmark_zeroshot/setup_envs.sh [STATE_DIR]   (default: ${OUTPATH}/zeroshot_setup)

set -u
OUTPATH=${OUTPATH:-/home/mcb/users/dmannk/scMultiCLIP/outputs}
STATE_DIR=${1:-${OUTPATH}/zeroshot_setup}
mkdir -p ${STATE_DIR}
CONDA_ENVS=$HOME/.conda/envs
TORCH_INDEX=https://download.pytorch.org/whl/cu117
PIP_OPTS="--retries 10 --timeout 120 --no-input"

log() { echo "$(date '+%F %T') $*"; }

## retry CMD...: run CMD until it succeeds, at most 5 times, waiting 1, 2, 4, 8 minutes in between
retry() {
    local n=1 max=5 delay=60
    until "$@"; do
        if (( n >= max )); then log "FAILED after $n attempts: $*"; return 1; fi
        log "attempt $n failed, retrying in ${delay}s: $*"
        sleep $delay; n=$((n+1)); delay=$((delay*2))
    done
}

step_done() { [ -f ${STATE_DIR}/$1.done ]; }
mark_done() { touch ${STATE_DIR}/$1.done; log "done: $1"; }
env_exists() { [ -d ${CONDA_ENVS}/$1/conda-meta ]; }

## (re)create an environment from scratch, so that a half-created environment from an interrupted attempt is not reused
fresh_create() {
    local name=$1; shift
    conda env remove -y -n $name >/dev/null 2>&1
    rm -rf ${CONDA_ENVS}/$name
    conda create -y -n $name "$@"
}

## ---------------------------------------------------------------- seurat5_env
check_seurat5() {
    ${CONDA_ENVS}/seurat5_env/bin/Rscript -e '
        suppressMessages({library(Seurat); library(Signac); library(hdf5r); library(jsonlite)})
        stopifnot(exists("PrepareBridgeReference"), exists("FindBridgeTransferAnchors"), exists("MapQuery"))
        cat("Seurat", as.character(packageVersion("Seurat")), "Signac", as.character(packageVersion("Signac")), "\n")'
}
if ! step_done seurat5_env; then
    log "creating seurat5_env"
    if ! (env_exists seurat5_env && check_seurat5); then
        retry fresh_create seurat5_env --override-channels -c conda-forge -c bioconda \
            r-base=4.3 r-seurat=5.1.0 r-signac=1.14.0 r-hdf5r r-jsonlite r-data.table r-matrix r-irlba \
            bioconductor-genomicranges bioconductor-genomeinfodb bioconductor-iranges \
        || retry fresh_create seurat5_env --override-channels -c conda-forge -c bioconda \
            r-base=4.4 "r-seurat>=5.1" "r-signac>=1.14" r-hdf5r r-jsonlite r-data.table r-matrix r-irlba \
            bioconductor-genomicranges bioconductor-genomeinfodb bioconductor-iranges
    fi
    check_seurat5 && conda env export -n seurat5_env > ${STATE_DIR}/seurat5_env.yml && mark_done seurat5_env
fi

## ---------------------------------------------------------------- scbutterfly_env
check_scbutterfly() {
    ${CONDA_ENVS}/scbutterfly_env/bin/python -c "
import torch, scButterfly
from scButterfly.butterfly import Butterfly
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
}
if ! step_done scbutterfly_env; then
    log "creating scbutterfly_env"
    if ! env_exists scbutterfly_env; then retry fresh_create scbutterfly_env -c conda-forge -c bioconda python=3.9 pip bedtools; fi
    ## scButterfly pins scvi-tools 0.19 -> pytorch-lightning 1.7, whose metadata (torch>=1.9.*) is rejected by pip >= 24.1
    retry ${CONDA_ENVS}/scbutterfly_env/bin/python -m pip install ${PIP_OPTS} "pip<24.1" \
    && retry ${CONDA_ENVS}/scbutterfly_env/bin/pip install ${PIP_OPTS} torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.13.1 --extra-index-url ${TORCH_INDEX} \
    && retry ${CONDA_ENVS}/scbutterfly_env/bin/pip install ${PIP_OPTS} scButterfly==0.0.9 \
    && check_scbutterfly && ${CONDA_ENVS}/scbutterfly_env/bin/pip freeze > ${STATE_DIR}/scbutterfly_env.txt && mark_done scbutterfly_env
fi

## ---------------------------------------------------------------- sccross_env
check_sccross() {
    ${CONDA_ENVS}/sccross_env/bin/python -c "
import torch, sccross, mnnpy
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'sccross', getattr(sccross, '__version__', '?'))"
}
if ! step_done sccross_env; then
    log "creating sccross_env"
    if ! env_exists sccross_env; then retry fresh_create sccross_env -c conda-forge -c bioconda python=3.9 pip bedtools; fi
    retry ${CONDA_ENVS}/sccross_env/bin/python -m pip install ${PIP_OPTS} "pip<24.1" \
    && retry ${CONDA_ENVS}/sccross_env/bin/pip install ${PIP_OPTS} torch==1.13.1+cu117 --extra-index-url ${TORCH_INDEX} \
    && retry ${CONDA_ENVS}/sccross_env/bin/pip install ${PIP_OPTS} sccross==1.0.7.1 \
    && retry conda install -y -n sccross_env --override-channels -c conda-forge -c bioconda "mnnpy=0.1.9.5" --no-update-deps \
    && check_sccross && ${CONDA_ENVS}/sccross_env/bin/pip freeze > ${STATE_DIR}/sccross_env.txt && mark_done sccross_env
fi

## ---------------------------------------------------------------- cobolt_env (native-protocol benchmarks only)
check_cobolt() {
    ${CONDA_ENVS}/cobolt_env/bin/python -c "
import torch, anndata
from cobolt.utils import SingleData, MultiomicDataset
from cobolt.model import Cobolt
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'cobolt ok')"
}
if ! step_done cobolt_env; then
    log "creating cobolt_env"
    if ! env_exists cobolt_env; then retry fresh_create cobolt_env -c conda-forge python=3.9 pip; fi
    retry ${CONDA_ENVS}/cobolt_env/bin/python -m pip install ${PIP_OPTS} "pip<24.1" \
    && retry ${CONDA_ENVS}/cobolt_env/bin/pip install ${PIP_OPTS} torch==1.13.1+cu117 --extra-index-url ${TORCH_INDEX} \
    && retry ${CONDA_ENVS}/cobolt_env/bin/pip install ${PIP_OPTS} "numpy<2" scipy pandas scikit-learn anndata h5py \
    && retry ${CONDA_ENVS}/cobolt_env/bin/pip install ${PIP_OPTS} "git+https://github.com/epurdom/cobolt.git" \
    && check_cobolt && ${CONDA_ENVS}/cobolt_env/bin/pip freeze > ${STATE_DIR}/cobolt_env.txt && mark_done cobolt_env
fi

## ---------------------------------------------------------------- BibTeX entries (R1.2: scCross added, Cobolt excluded)
fetch_bib() {
    local doi=$1
    curl -sfL --max-time 60 -H "Accept: application/x-bibtex" "https://doi.org/${doi}"
}
if ! step_done bib; then
    log "fetching BibTeX entries"
    : > ${STATE_DIR}/bib_additions.bib.tmp
    ## Cobolt (Gong, Zhou & Purdom, Genome Biology 2021)
    retry fetch_bib 10.1186/s13059-021-02556-z >> ${STATE_DIR}/bib_additions.bib.tmp && echo >> ${STATE_DIR}/bib_additions.bib.tmp
    ## scCross (Genome Biology 2024): DOI looked up on Crossref by title
    sccross_doi=$(retry curl -sfL --max-time 60 "https://api.crossref.org/works?rows=1&query.bibliographic=scCross+deep+generative+model+unifying+single-cell+multi-omics+seamless+integration+cross-modal+generation" \
        | ${CONDA_ENVS}/eclare_env/bin/python -c "import sys, json; print(json.load(sys.stdin)['message']['items'][0]['DOI'])")
    [ -n "${sccross_doi}" ] && retry fetch_bib ${sccross_doi} >> ${STATE_DIR}/bib_additions.bib.tmp && echo >> ${STATE_DIR}/bib_additions.bib.tmp
    grep -q "@" ${STATE_DIR}/bib_additions.bib.tmp && mv ${STATE_DIR}/bib_additions.bib.tmp ${STATE_DIR}/bib_additions.bib && mark_done bib
fi

## ---------------------------------------------------------------- summary
if step_done seurat5_env && step_done scbutterfly_env && step_done sccross_env; then
    touch ${STATE_DIR}/envs_ok.flag
    log "all environments ready (${STATE_DIR}/envs_ok.flag)"
else
    log "some environments are not ready yet; rerun this script to resume:"
    for s in seurat5_env scbutterfly_env sccross_env bib; do step_done $s && echo "  $s: done" || echo "  $s: NOT done"; done
fi
