## Native-protocol Seurat v5 bridge integration (seurat5_env), called by seurat_bridge_native.py, which writes the inputs (counts, h5ad):
##   reference_rna.h5ad  target RNA nuclei (training subsample + evaluation nuclei, renamed rna_*): scRNA-seq reference
##   bridge_{rna,atac}.h5ad  paired multiome nuclei of the other brain datasets (renamed bridge_*): bridge
##   query_atac.h5ad     target evaluation ATAC nuclei (renamed atac_*): query
##   eval_rna.txt        reference cells to report (the evaluation RNA nuclei)
## Reference: LogNormalize, 2000 HVG, PCA 50. Bridge: as in the Seurat bridge vignette (BRNA assay normalized/scaled, ATAC TF-IDF, top
## features), PrepareBridgeReference(supervised.reduction = "slsi"). Query: TF-IDF, FindBridgeTransferAnchors(lsiproject, dims 2:50),
## MapQuery. Embeddings: query ATAC nuclei 'ref.Bridge.reduc' (integrated into the reference's bridge representation), reference RNA
## nuclei their own bridge representation (the 'Bridge.reduc' used by FindAssayAnchor: the reference's Bridge assay data).
##   Rscript seurat_bridge_native.R --dir DIR --outdir LEAF --rep r

suppressPackageStartupMessages({
    library(Seurat); library(Signac); library(hdf5r); library(Matrix); library(jsonlite)
})
options(future.globals.maxSize = 64 * 1024^3)
args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(name, default = NULL) {
    i <- match(paste0("--", name), args)
    if (is.na(i)) return(default)
    args[[i + 1]]
}
indir <- get_arg("dir"); outdir <- get_arg("outdir"); rep <- as.integer(get_arg("rep"))
dims_ref <- 1:50
t0 <- Sys.time(); phases <- list()
toc <- function(name, t) phases[[name]] <<- as.numeric(difftime(Sys.time(), t, units = "secs"))
set.seed(rep)

read_counts <- function(name) {
    f <- H5File$new(file.path(indir, paste0(name, ".h5ad")), mode = "r")
    on.exit(f$close_all())
    obs_names <- f[["obs"]][[h5attr(f[["obs"]], "_index")]][]; var_names <- f[["var"]][[h5attr(f[["var"]], "_index")]][]
    X <- f[["X"]]; shape <- h5attr(X, "shape")
    sparseMatrix(i = X[["indices"]][] + 1, p = X[["indptr"]][], x = as.numeric(X[["data"]][]),
                 dims = c(shape[2], shape[1]), dimnames = list(var_names, obs_names))  # features x cells
}
t <- Sys.time()
ref_counts <- read_counts("reference_rna"); b_rna <- read_counts("bridge_rna"); b_atac <- read_counts("bridge_atac"); q_atac <- read_counts("query_atac")
eval_rna <- readLines(file.path(indir, "eval_rna.txt"))
rownames(ref_counts) <- gsub("_", "-", rownames(ref_counts)); rownames(b_rna) <- gsub("_", "-", rownames(b_rna))  # Seurat: no '_' in features
stopifnot(all(eval_rna %in% colnames(ref_counts)), identical(colnames(b_rna), colnames(b_atac)))
toc("load", t)

t <- Sys.time()
reference <- CreateSeuratObject(counts = ref_counts, assay = "RNA")
reference <- NormalizeData(reference, verbose = FALSE)
reference <- FindVariableFeatures(reference, nfeatures = 2000, verbose = FALSE)
reference <- ScaleData(reference, verbose = FALSE)
reference <- RunPCA(reference, npcs = max(dims_ref), verbose = FALSE)
bridge <- CreateSeuratObject(counts = b_rna, assay = "BRNA")
bridge[["ATAC"]] <- CreateChromatinAssay(counts = b_atac, sep = c(":", "-"))
DefaultAssay(bridge) <- "BRNA"
bridge <- NormalizeData(bridge, verbose = FALSE)
bridge <- FindVariableFeatures(bridge, nfeatures = 2000, verbose = FALSE)
bridge <- ScaleData(bridge, verbose = FALSE)
DefaultAssay(bridge) <- "ATAC"
bridge <- RunTFIDF(bridge, verbose = FALSE)
bridge <- FindTopFeatures(bridge, min.cutoff = "q0", verbose = FALSE)
rm(ref_counts, b_rna, b_atac)
set.seed(rep)
ext <- PrepareBridgeReference(reference = reference, bridge = bridge, reference.reduction = "pca", reference.dims = dims_ref,
                              normalization.method = "LogNormalize", bridge.ref.assay = "BRNA", bridge.query.assay = "ATAC",
                              supervised.reduction = "slsi", verbose = FALSE)
toc("bridge", t)

t <- Sys.time()
q <- CreateSeuratObject(counts = CreateChromatinAssay(counts = q_atac, sep = c(":", "-")), assay = "ATAC")
q <- RunTFIDF(q, verbose = FALSE)
anchors <- FindBridgeTransferAnchors(extended.reference = ext, query = q, reduction = "lsiproject", dims = 2:50, verbose = FALSE)
q <- MapQuery(anchorset = anchors, reference = ext, query = q, verbose = FALSE)
message("query reductions: ", paste(Reductions(q), collapse = ", "))
atac_emb <- Embeddings(q, reduction = "ref.Bridge.reduc")
q_cells <- colnames(q_atac)  # query rows by name, in input order (MapQuery may reorder cells)
missing_q <- setdiff(q_cells, rownames(atac_emb))
if (length(missing_q) > 0) stop(paste("query cells missing from ref.Bridge.reduc:", length(missing_q), paste(head(missing_q), collapse = " "),
                                      "| present e.g.:", paste(head(rownames(atac_emb), 3), collapse = " ")))
atac_emb <- atac_emb[q_cells, , drop = FALSE]
rna_emb <- t(as.matrix(GetAssayData(ext, assay = "Bridge", layer = "data")))[eval_rna, , drop = FALSE]
stopifnot(ncol(atac_emb) == ncol(rna_emb))
toc("map", t)

f <- H5File$new(file.path(outdir, "seurat_latents.h5"), mode = "w")
f[["rna"]] <- t(rna_emb); f[["atac"]] <- t(atac_emb)  # transposed: read as (cells x dims) in python
f[["rna_barcodes"]] <- rownames(rna_emb); f[["atac_barcodes"]] <- rownames(atac_emb)
f$close_all()
write(toJSON(list(seurat = as.character(packageVersion("Seurat")), signac = as.character(packageVersion("Signac")),
                  reference = "target RNA (training subsample + evaluation nuclei), LogNormalize, 2000 HVG, PCA 50",
                  bridge = paste(ncol(bridge), "paired nuclei of the other brain datasets"), query = "target evaluation ATAC nuclei, lsiproject dims 2:50, MapQuery",
                  embedding = "RNA: reference Bridge representation (Bridge.reduc); ATAC: ref.Bridge.reduc", latent_dim = ncol(rna_emb),
                  seconds = as.numeric(difftime(Sys.time(), t0, units = "secs")), phases_seconds = phases), auto_unbox = TRUE, pretty = TRUE),
      file.path(outdir, "seurat_info.json"))
message("done")
