## Zero-shot benchmark runner: Seurat v5 bridge integration (Hao et al., Nat Biotechnol 2024), seurat5_env.
## Source (paired) = bridge, and its RNA = reference (LogNormalize, PCA). Nothing is fitted on target nuclei:
##   target ATAC -> bridge (bridge.query.assay = ATAC, supervised LSI)  -> reference, via FindBridgeTransferAnchors(lsiproject) + MapQuery
##   target RNA  -> bridge (bridge.query.assay = RNA,  supervised PCA)  -> reference, via FindBridgeTransferAnchors(pcaproject) + MapQuery
## Both extended references share the reference, bridge and bridge graph laplacian (built from bridge nuclei mapped onto the reference PCA,
## independent of the query modality), so both modalities are embedded in the same bridge space ('ref.Bridge.reduc'); checked below.
## The same is done for 5000 held-out source nuclei (in-distribution check). Writes latents_{target_eval,source_heldout}.h5, info.json.
##   Rscript seurat_bridge_zs.R --source S --target T --rep r --outdir LEAF [--inputs_dir DIR] [--n_bridge 10000] [--threads 4]

suppressPackageStartupMessages({
    library(Seurat); library(Signac); library(hdf5r); library(Matrix); library(jsonlite)
})
options(future.globals.maxSize = 64 * 1024^3)

## ---------------------------------------------------------------- arguments
args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(name, default = NULL) {
    i <- match(paste0("--", name), args)
    if (is.na(i)) return(default)
    args[[i + 1]]
}
source_ds <- get_arg("source"); target_ds <- get_arg("target"); rep <- as.integer(get_arg("rep")); outdir <- get_arg("outdir")
inputs_dir <- get_arg("inputs_dir", file.path(Sys.getenv("OUTPATH", "/home/mcb/users/dmannk/scMultiCLIP/outputs"), "zeroshot_inputs"))
n_bridge <- as.integer(get_arg("n_bridge", "10000"))
dims_ref <- 1:50
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)
t0 <- Sys.time(); phases <- list()
tic <- function() Sys.time()
toc <- function(name, t) phases[[name]] <<- as.numeric(difftime(Sys.time(), t, units = "secs"))
set.seed(rep)

## ---------------------------------------------------------------- inputs (see io_utils.py)
read_h5ad_counts <- function(path, barcodes, features) {
    f <- H5File$new(path, mode = "r")
    on.exit(f$close_all())
    obs_key <- h5attr(f[["obs"]], "_index"); var_key <- h5attr(f[["var"]], "_index")
    obs_names <- f[["obs"]][[obs_key]][]; var_names <- f[["var"]][[var_key]][]
    X <- f[["X"]]
    shape <- h5attr(X, "shape")
    m <- sparseMatrix(i = X[["indices"]][] + 1, p = X[["indptr"]][], x = as.numeric(X[["data"]][]),
                      dims = c(shape[2], shape[1]), dimnames = list(var_names, obs_names))  # features x cells (CSR of cells x features)
    stopifnot(all(barcodes %in% obs_names), all(features %in% var_names))
    m[features, barcodes, drop = FALSE]
}
split_of <- function(dataset) {
    s <- read.csv(file.path(inputs_dir, "splits", paste0(dataset, ".csv")), colClasses = "character")
    s
}
prefix <- file.path(inputs_dir, "features", paste0(source_ds, "__to__", target_ds))
genes <- readLines(paste0(prefix, ".genes.txt"))
peaks <- read.delim(paste0(prefix, ".peaks.tsv"), colClasses = "character")
col <- paste0("rep", rep)
src_split <- split_of(source_ds); tgt_split <- split_of(target_ds)
src_train <- src_split$barcode[src_split[[col]] == "train"]
src_heldout <- src_split$barcode[src_split[[col]] == "heldout"]
tgt_eval <- tgt_split$barcode[tgt_split[[col]] == "heldout"]
bridge_cells <- sample(src_train, min(n_bridge, length(src_train)))

t <- tic()
raw <- function(dataset, modality) file.path(inputs_dir, "raw", paste0(dataset, "_", modality, ".h5ad"))
src_rna <- read_h5ad_counts(raw(source_ds, "rna"), c(bridge_cells, src_heldout), genes)
src_atac <- read_h5ad_counts(raw(source_ds, "atac"), c(bridge_cells, src_heldout), peaks$source_peak)
rownames(src_atac) <- peaks$target_peak  # source peaks renamed to the target peaks they overlap
tgt_rna <- read_h5ad_counts(raw(target_ds, "rna"), tgt_eval, genes)
tgt_atac <- read_h5ad_counts(raw(target_ds, "atac"), tgt_eval, peaks$target_peak)
toc("load", t)

## Seurat does not allow '_' in feature names
rownames(src_rna) <- rownames(tgt_rna) <- gsub("_", "-", genes)

## ---------------------------------------------------------------- reference (source RNA) and bridge (source multiome)
t <- tic()
reference <- CreateSeuratObject(counts = src_rna[, bridge_cells], assay = "RNA")
reference <- NormalizeData(reference, verbose = FALSE)
reference <- FindVariableFeatures(reference, nfeatures = 2000, verbose = FALSE)
reference <- ScaleData(reference, verbose = FALSE)
reference <- RunPCA(reference, npcs = max(dims_ref), verbose = FALSE)

## The bridge is built from the same source nuclei as the reference: its cells are renamed ("bridge_" prefix) and its RNA assay is named
## "BRNA", so that the extended reference (reference merged with bridge) has no duplicated cells and, on the RNA path, the bridge query
## assay only contains bridge cells (with an "RNA" assay in both objects, reference cells lacked the bridge's supervised PCA).
bridge_counts_rna <- src_rna[, bridge_cells]; colnames(bridge_counts_rna) <- paste0("bridge_", bridge_cells)
bridge_counts_atac <- src_atac[, bridge_cells]; colnames(bridge_counts_atac) <- paste0("bridge_", bridge_cells)
bridge <- CreateSeuratObject(counts = bridge_counts_rna, assay = "BRNA")
bridge[["ATAC"]] <- CreateChromatinAssay(counts = bridge_counts_atac, sep = c(":", "-"))
DefaultAssay(bridge) <- "BRNA"
bridge <- NormalizeData(bridge, verbose = FALSE)
bridge <- FindVariableFeatures(bridge, nfeatures = 2000, verbose = FALSE)
bridge <- ScaleData(bridge, verbose = FALSE)  # supervised PCA (RNA bridge path) runs on scale.data
DefaultAssay(bridge) <- "ATAC"
bridge <- RunTFIDF(bridge, verbose = FALSE)
bridge <- FindTopFeatures(bridge, min.cutoff = "q0", verbose = FALSE)
rm(bridge_counts_rna, bridge_counts_atac)

set.seed(rep)
ext_atac <- PrepareBridgeReference(reference = reference, bridge = bridge, reference.reduction = "pca", reference.dims = dims_ref,
                                   normalization.method = "LogNormalize", bridge.ref.assay = "BRNA", bridge.query.assay = "ATAC",
                                   supervised.reduction = "slsi", verbose = FALSE)
set.seed(rep)
ext_rna <- PrepareBridgeReference(reference = reference, bridge = bridge, reference.reduction = "pca", reference.dims = dims_ref,
                                  normalization.method = "LogNormalize", bridge.ref.assay = "BRNA", bridge.query.assay = "BRNA",
                                  supervised.reduction = "spca", verbose = FALSE)
## both extended references must share the bridge representation of reference nuclei (same reference, bridge and laplacian)
b_atac <- as.matrix(GetAssayData(ext_atac, assay = "Bridge", layer = "data"))
b_rna <- as.matrix(GetAssayData(ext_rna, assay = "Bridge", layer = "data"))
bridge_diff <- max(abs(b_atac - b_rna)) / max(abs(b_atac))
message("relative max difference between bridge representations of reference nuclei: ", bridge_diff)
stopifnot(bridge_diff < 1e-3)
rm(b_atac, b_rna)
toc("train", t)

## ---------------------------------------------------------------- map query nuclei (each modality separately)
map_atac <- function(counts) {
    q <- CreateSeuratObject(counts = CreateChromatinAssay(counts = counts, sep = c(":", "-")), assay = "ATAC")
    q <- RunTFIDF(q, verbose = FALSE)
    anchors <- FindBridgeTransferAnchors(extended.reference = ext_atac, query = q, reduction = "lsiproject", dims = 2:50, verbose = FALSE)
    q <- MapQuery(anchorset = anchors, reference = ext_atac, query = q, verbose = FALSE)  # extended reference (has the Bridge assay), as in the Seurat vignette
    q
}
map_rna <- function(counts) {
    q <- CreateSeuratObject(counts = counts, assay = "RNA")
    q <- NormalizeData(q, verbose = FALSE)
    anchors <- FindBridgeTransferAnchors(extended.reference = ext_rna, query = q, reduction = "pcaproject", dims = dims_ref, verbose = FALSE)
    q <- MapQuery(anchorset = anchors, reference = ext_rna, query = q, verbose = FALSE)
    q
}
embedding <- function(q, cells) {
    red <- grep("^ref\\.", Reductions(q), value = TRUE)
    red <- setdiff(red, grep("umap", red, value = TRUE))
    message("query reductions: ", paste(Reductions(q), collapse = ", "), " -> using ", red[1])
    e <- Embeddings(q, reduction = red[1])
    list(emb = e[cells, , drop = FALSE], reduction = red[1])
}
write_latents <- function(part, rna_q, atac_q, cells) {
    r <- embedding(rna_q, cells); a <- embedding(atac_q, cells)
    stopifnot(r$reduction == a$reduction, ncol(r$emb) == ncol(a$emb))
    f <- H5File$new(file.path(outdir, paste0("latents_", part, ".h5")), mode = "w")
    f[["rna"]] <- t(r$emb); f[["atac"]] <- t(a$emb); f[["barcodes"]] <- cells  # transposed: read as (cells x dims) in python
    f$close_all()
    r$reduction
}

t <- tic()
tgt_atac_q <- map_atac(tgt_atac); tgt_rna_q <- map_rna(tgt_rna)
reduction_used <- write_latents("target_eval", tgt_rna_q, tgt_atac_q, tgt_eval)
src_atac_q <- map_atac(src_atac[, src_heldout]); src_rna_q <- map_rna(src_rna[, src_heldout])
write_latents("source_heldout", src_rna_q, src_atac_q, src_heldout)
toc("embed", t)

write(toJSON(list(method = "seurat_bridge", seurat = as.character(packageVersion("Seurat")), signac = as.character(packageVersion("Signac")),
                  reference = "source RNA (bridge nuclei), LogNormalize, 2000 HVG, PCA 50", bridge = paste(length(bridge_cells), "source training nuclei (random, seed = replicate)"),
                  query_mapping = "each target modality mapped through the bridge (ATAC: supervised LSI, lsiproject dims 2:50; RNA: supervised PCA, pcaproject dims 1:50) with MapQuery",
                  embedding = reduction_used, bridge_representation_max_diff = bridge_diff), auto_unbox = TRUE, pretty = TRUE),
      file.path(outdir, "info.json"))
write(toJSON(list(total_seconds = as.numeric(difftime(Sys.time(), t0, units = "secs")), phases_seconds = phases,
                  peak_rss_gb_self = NA, note = "peak memory recorded by the driver (/usr/bin/time)"), auto_unbox = TRUE, pretty = TRUE),
      file.path(outdir, "runtime.json"))
message("done")
