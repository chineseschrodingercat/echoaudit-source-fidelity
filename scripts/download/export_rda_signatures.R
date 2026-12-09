# Export downloaded .rda signature libraries to TSV without requiring Bioconductor GSEABase
root <- Sys.getenv("ECHOAUDIT_ROOT", unset = ".")
data_dir <- file.path(root, "data")
out <- file.path(data_dir, "signatures", "exported_from_r")
dir.create(out, recursive = TRUE, showWarnings = FALSE)

# 1. xCell spillover matrix K and 64-cell-type signatures
e_xc <- new.env()
load(file.path(data_dir, "signatures", "classic_bulk_immune", "xcell_2017", "data", "xCell.data.rda"), envir = e_xc)
xd <- e_xc$xCell.data
if (!is.null(xd$spill) && !is.null(xd$spill$K)) {
  write.table(xd$spill$K, file.path(out, "xcell_spillover_K.tsv"), sep = "\t", quote = FALSE, col.names = NA)
  cat("[OK] Exported xCell spillover K:", nrow(xd$spill$K), "x", ncol(xd$spill$K), "\n")
}
# Extract S4 GeneSetCollection slots via attributes() without loading GSEABase
sig_attrs <- attributes(xd$signatures)
if (!is.null(sig_attrs$.Data)) {
  rows <- lapply(sig_attrs$.Data, function(gs) {
    a <- attributes(gs)
    data.frame(sig_name = as.character(a$setName), gene = as.character(a$geneIds), stringsAsFactors = FALSE)
  })
  df_xc <- do.call(rbind, rows)
  write.table(df_xc, file.path(out, "xcell_64_signatures.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
  cat("[OK] Exported xCell signatures:", nrow(df_xc), "rows,", length(unique(df_xc$sig_name)), "sub-signatures\n")
}

# 2. Zheng Science 2021 Pan-Cancer T cells (Markers_list_PCTIT.rda)
e_zt <- new.env()
load(file.path(data_dir, "signatures", "cns_pancan_atlases", "zheng_science2021_tcell", "Markers_list_PCTIT.rda"), envir = e_zt)
pctit <- e_zt[[ls(e_zt)[1]]]
cat("\nPCTIT class:", class(pctit), "len:", length(pctit), "\n")
if (is.list(pctit)) {
  rows <- do.call(rbind, lapply(names(pctit), function(nm) {
    el <- pctit[[nm]]
    if (is.data.frame(el)) {
      gcol <- if ("gene" %in% tolower(colnames(el))) colnames(el)[tolower(colnames(el)) == "gene"][1] else colnames(el)[1]
      data.frame(cluster = nm, gene = as.character(el[[gcol]]), stringsAsFactors = FALSE)
    } else {
      data.frame(cluster = nm, gene = as.character(el), stringsAsFactors = FALSE)
    }
  }))
  write.table(rows, file.path(out, "zheng_science2021_PCTIT.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
  cat("[OK] Exported Zheng 2021 PCTIT:", nrow(rows), "rows,", length(unique(rows$cluster)), "T-cell states ->", paste(head(unique(rows$cluster), 10), collapse=", "), "\n")
}

# 3. Pan-Cancer TAM (Markers_list_PCTAM.rda)
e_pm <- new.env()
load(file.path(data_dir, "signatures", "cns_pancan_atlases", "cheng_cell2021_myeloid", "Markers_list_PCTAM.rda"), envir = e_pm)
pctam <- e_pm[[ls(e_pm)[1]]]
if (is.list(pctam)) {
  rows <- do.call(rbind, lapply(names(pctam), function(nm) {
    el <- pctam[[nm]]
    if (is.data.frame(el)) {
      gcol <- if ("gene" %in% tolower(colnames(el))) colnames(el)[tolower(colnames(el)) == "gene"][1] else colnames(el)[1]
      data.frame(cluster = nm, gene = as.character(el[[gcol]]), stringsAsFactors = FALSE)
    } else {
      data.frame(cluster = nm, gene = as.character(el), stringsAsFactors = FALSE)
    }
  }))
  write.table(rows, file.path(out, "pctam_markers.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
  cat("[OK] Exported PCTAM:", nrow(rows), "rows,", length(unique(rows$cluster)), "clusters ->", paste(unique(rows$cluster), collapse=", "), "\n")
}

# 4. IOBR curated signature_collection.rda
e_io <- new.env()
load(file.path(data_dir, "signatures", "classic_bulk_immune", "iobr_curated", "signature_collection.rda"), envir = e_io)
sc <- e_io$signature_collection
rows_io <- do.call(rbind, lapply(names(sc), function(nm) {
  data.frame(sig_name = nm, gene = as.character(sc[[nm]]), stringsAsFactors = FALSE)
}))
write.table(rows_io, file.path(out, "iobr_signature_collection.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
cat("[OK] Exported IOBR:", length(sc), "signatures,", nrow(rows_io), "rows\n")
cat("  IOBR CAF/EC/Kieffer/Elyada/Bindea/Charoentong/Macro/Neut hits:\n")
print(grep("caf|endo|myel|macro|neut|bindea|charo|kieffer|elyada|pan_f|tme|nk|b_cell|t_cell|mdsc", names(sc), ignore.case = TRUE, value = TRUE))

# 5. ConsensusTME methodSignatures.rda (Bindea 2013, Danaher, Davoli, MCP, etc.)
e_ct <- new.env()
load(file.path(data_dir, "signatures", "classic_bulk_immune", "bindea_consensustme", "data", "methodSignatures.rda"), envir = e_ct)
ms <- e_ct$methodSignatures
cat("\nConsensusTME methods:", paste(names(ms), collapse=", "), "\n")
if (!is.null(ms$Bindea)) {
  rows_b <- do.call(rbind, lapply(names(ms$Bindea), function(nm) {
    data.frame(cell_type = nm, gene = as.character(ms$Bindea[[nm]]), stringsAsFactors = FALSE)
  }))
  write.table(rows_b, file.path(out, "bindea_immunity2013_24cells.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
  cat("[OK] Exported Bindea 2013:", nrow(rows_b), "rows,", length(unique(rows_b$cell_type)), "cell types\n")
}
