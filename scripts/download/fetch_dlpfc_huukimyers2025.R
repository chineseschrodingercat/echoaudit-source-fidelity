if (dir.exists("C:/R/library/4.6")) .libPaths(c("C:/R/library/4.6", .libPaths()))
suppressPackageStartupMessages({
  library(DeconvoBuddies)
  library(ExperimentHub)
  library(SingleCellExperiment)
  library(SummarizedExperiment)
  library(Matrix)
})

root_dir <- Sys.getenv("ECHOAUDIT_ROOT", unset = ".")
out_dir <- file.path(root_dir, "temp", "data", "brain_dlpfc")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
cache_dir <- file.path(out_dir, "bioc_cache")
dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE)

# 1. Export RNAScope_prop & BRETIGEA markers_df_human_brain
cat("=== 1. Exporting RNAScope_prop and BRETIGEA human brain markers ===\n")
data("RNAScope_prop", package = "DeconvoBuddies")
write.table(RNAScope_prop, file.path(out_dir, "RNAScope_prop.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
cat("RNAScope_prop rows:", nrow(RNAScope_prop), "| unique Sample:", length(unique(RNAScope_prop$Sample)), "\n")
print(table(RNAScope_prop$cell_type, RNAScope_prop$Confidence))

rda_p <- file.path(out_dir, "signatures_raw", "markers_df_human_brain.rda")
if (file.exists(rda_p)) {
  env <- new.env()
  load(rda_p, envir = env)
  bm <- env$markers_df_human_brain
  write.table(bm, file.path(out_dir, "signatures_raw", "bretigea_markers_human_brain.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
  cat("BRETIGEA human brain markers:", nrow(bm), "rows\n")
  print(table(bm$cell))
}

# 2. Export MSigDB C8 human brain cell-type gene sets
cat("\n=== 2. Exporting MSigDB C8 human brain cell-type gene sets ===\n")
library(msigdbr)
c8 <- msigdbr(species = "Homo sapiens", category = "C8")
brain_c8 <- c8[grepl("BRAIN|CORTEX|DLPFC|MIDBRAIN|MANNO|ZHONG|FAN_EMBRYONIC|LAKE|DARMANIS|NEURON|ASTRO|OLIGO|MICROGLIA|OPC", c8$gs_name, ignore.case = TRUE), c("gs_name", "gene_symbol", "gs_description", "gs_pmid")]
gz_c8 <- gzfile(file.path(out_dir, "msigdb_c8_brain_raw.tsv.gz"), "wt")
write.table(brain_c8, gz_c8, sep = "\t", quote = FALSE, row.names = FALSE)
close(gz_c8)
cat("Saved msigdb_c8_brain_raw.tsv.gz (", length(unique(brain_c8$gs_name)), "sets )\n")
print(head(sort(table(sub("_.*", "", unique(brain_c8$gs_name))), decreasing = TRUE), 15))

# 3. Load full DLPFC snRNA-seq sce (~77k nuclei) from cached zip
cat("\n=== 3. Loading full DLPFC snRNA-seq sce (~77k nuclei) ===\n")
sce_obj <- fetch_deconvo_data("sce", destdir = cache_dir)
if (is.character(sce_obj)) {
  cat("sce_obj path:", sce_obj, "\n")
  if (grepl("\\.zip", sce_obj, ignore.case = TRUE)) {
    unzip_dir <- file.path(cache_dir, "sce_DLPFC_unzipped")
    if (!dir.exists(unzip_dir)) {
      dir.create(unzip_dir, recursive = TRUE, showWarnings = FALSE)
      unzip(sce_obj, exdir = unzip_dir)
    }
    files_u <- list.files(unzip_dir, recursive = TRUE, full.names = TRUE)
    cat("Unzipped files:\n")
    print(files_u)
    h5_dirs <- unique(dirname(files_u[grepl("se\\.rds$", files_u)]))
    if (length(h5_dirs) > 0) {
      if (!requireNamespace("HDF5Array", quietly = TRUE)) {
        BiocManager::install("HDF5Array", lib = "C:/R/library/4.6", update = FALSE, ask = FALSE)
      }
      sce <- HDF5Array::loadHDF5SummarizedExperiment(h5_dirs[1])
    } else {
      rds_f <- files_u[grepl("\\.rds$", files_u, ignore.case = TRUE)][1]
      sce <- readRDS(rds_f)
    }
  } else if (grepl("\\.rds$", sce_obj, ignore.case = TRUE)) {
    sce <- readRDS(sce_obj)
  } else {
    env2 <- new.env()
    load(sce_obj, envir = env2)
    sce <- env2[[ls(env2)[1]]]
  }
} else {
  sce <- sce_obj
}

cat("Loaded sce class:", class(sce), "dims:", paste(dim(sce), collapse = " x "), "\n")
cat("sce assayNames:", paste(assayNames(sce), collapse = ", "), "\n")
cat("sce rowData cols:", paste(colnames(rowData(sce)), collapse = ", "), "\n")
cat("sce colData cols:\n")
print(colnames(colData(sce)))

cd_sce <- as.data.frame(colData(sce))
for (cname in intersect(c("cellType_broad_hc", "cellType_hc", "cellType_layer", "Subject", "BrNum", "Sample", "Position", "round"), colnames(cd_sce))) {
  cat("\nTable of", cname, ":\n")
  print(table(cd_sce[[cname]], useNA = "ifany"))
}

# Identify cellType, Sample, Subject columns cleanly
ct_col <- intersect(c("cellType_broad_hc", "cellType_broad", "cellType_hc"), colnames(cd_sce))[1]
smp_col <- intersect(c("Sample", "sample_id", "sample_name"), colnames(cd_sce))[1]
sub_col <- intersect(c("Subject", "BrNum", "donor"), colnames(cd_sce))[1]
cat("Using ct_col =", ct_col, "| smp_col =", smp_col, "| sub_col =", sub_col, "\n")

meta_cols <- intersect(c(smp_col, sub_col, "Position", "region", ct_col, "cellType_hc", "cellType_layer", "sum", "detected"), colnames(cd_sce))
gz_meta <- gzfile(file.path(out_dir, "sce_cell_metadata.tsv.gz"), "wt")
write.table(cd_sce[, meta_cols, drop = FALSE], gz_meta, sep = "\t", quote = FALSE, row.names = FALSE)
close(gz_meta)

rd_sce <- as.data.frame(rowData(sce))
sce_sym_col <- intersect(c("gene_name", "Symbol", "symbol"), colnames(rd_sce))[1]
keep_rds <- sapply(rd_sce, function(x) !is.list(x))
write.table(rd_sce[, keep_rds, drop = FALSE], file.path(out_dir, "sce_rowdata.tsv"), sep = "\t", quote = FALSE, row.names = TRUE)

# Aggregate exact per-(Sample, cellType_broad_hc) UMI sums in chunked/column-wise fashion (works cleanly for DelayedMatrix/HDF5 too!)
counts_sce <- assay(sce, "counts")
grp <- paste(as.character(cd_sce[[smp_col]]), as.character(cd_sce[[ct_col]]), sep = "|")
u_grp <- sort(unique(grp))
cat("Aggregating", ncol(counts_sce), "nuclei across", length(u_grp), "Sample|CellType groups...\n")
pb_dense <- matrix(0, nrow = nrow(counts_sce), ncol = length(u_grp), dimnames = list(rownames(sce), u_grp))
for (gi in seq_along(u_grp)) {
  idx <- which(grp == u_grp[gi])
  if (length(idx) == 1) {
    pb_dense[, gi] <- as.numeric(counts_sce[, idx])
  } else {
    pb_dense[, gi] <- as.numeric(Matrix::rowSums(counts_sce[, idx, drop = FALSE]))
  }
}
pb_df <- cbind(
  ensembl_id = rownames(sce),
  symbol = as.character(rd_sce[[sce_sym_col]]),
  as.data.frame(pb_dense, check.names = FALSE)
)
gz_pb <- gzfile(file.path(out_dir, "sce_pseudobulk_sample_x_broadct.tsv.gz"), "wt")
write.table(pb_df, gz_pb, sep = "\t", quote = FALSE, row.names = FALSE)
close(gz_pb)
cat("Saved sce_pseudobulk_sample_x_broadct.tsv.gz cleanly!\nALL DONE.\n")
