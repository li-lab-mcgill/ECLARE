#!/bin/bash
## R environment for the rGREAT analysis (Fig. 3 SI, supfig:great). Built 2026-12-03 (no R install on the system has rGREAT).
set -e
LOG=/home/mcb/users/dmannk/scMultiCLIP/outputs/downstream/mdd_great/setup_rgreat_env.log
mkdir -p $(dirname $LOG)
for i in 1 2 3; do
  /usr/local/pkgs/bin/conda create -y -n rgreat_env -c conda-forge -c bioconda --override-channels \
    r-base=4.3 bioconductor-rgreat bioconductor-gseabase bioconductor-org.hs.eg.db bioconductor-txdb.hsapiens.ucsc.hg38.knowngene \
    bioconductor-genomicranges r-data.table >> $LOG 2>&1 && break
  echo "attempt $i failed" >> $LOG; sleep 30
done
~/.conda/envs/rgreat_env/bin/Rscript -e 'library(rGREAT); library(GSEABase); library(org.Hs.eg.db); library(TxDb.Hsapiens.UCSC.hg38.knownGene); cat("RGREAT_OK", as.character(packageVersion("rGREAT")), "\n")' >> $LOG 2>&1
echo done >> $LOG
