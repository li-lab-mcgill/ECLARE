# rGREAT on the Fig. 3 consensus regions (EDIT_GUIDE Part S, S8; 2026-12-03). Same analysis as scripts/rGREAT_analysis.R (submitted
# supfig:great): Brain.GMT cortical gene sets (symbols -> Entrez with org.Hs.eg.db, first match), great(gr, gene_sets, "hg38") with
# default regulatory domains (basal plus extension), one CSV of getEnrichmentTables() per sex x cell type. Paths are arguments.
#   Rscript mdd_great.R <bed_dir> <gmt> <out_dir>
suppressPackageStartupMessages({
  library(rGREAT); library(GSEABase); library(GenomicRanges); library(org.Hs.eg.db)
})
args <- commandArgs(trailingOnly = TRUE)
bed_dir <- args[1]; gmt_path <- args[2]; csv_dir <- args[3]
dir.create(csv_dir, showWarnings = FALSE, recursive = TRUE)

gmt <- getGmt(gmt_path)
symList <- geneIds(gmt)
entList <- lapply(symList, function(syms) {
  ids <- mapIds(org.Hs.eg.db, keys = unique(syms), column = "ENTREZID", keytype = "SYMBOL", multiVals = "first")
  as.character(na.omit(unname(ids)))
})

for (sex in c("female", "male")) {
  for (ct in c("Ast", "End", "ExN", "InN", "Mic", "OPC", "Oli")) {
    bed_file <- file.path(bed_dir, paste0(sex, "_", ct, "_peaks.bed"))
    out_csv <- file.path(csv_dir, paste0(sex, "_", ct, ".csv"))
    if (!file.exists(bed_file) || file.exists(out_csv)) next
    peaks_df <- read.table(bed_file, header = FALSE, col.names = c("chr", "start", "end"))
    gr <- GRanges(peaks_df$chr, IRanges(peaks_df$start, peaks_df$end))
    job <- great(gr, entList, "hg38")
    res <- getEnrichmentTables(job)
    write.csv(res, file = out_csv, row.names = FALSE, quote = TRUE)
    cat(sex, ct, length(gr), "regions,", nrow(res), "gene sets\n")
  }
}
