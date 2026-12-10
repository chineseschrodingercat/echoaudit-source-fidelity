root <- Sys.getenv("ECHOAUDIT_ROOT", unset = ".")
ref_dir <- file.path(root, "data", "deconvolution_tools", "xCell2refs", "references")
out_dir <- file.path(root, "data", "deconvolution_tools", "xcell2_exported")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

for (ref_name in c("PanCancer", "TMECompendium", "BlueprintEncode", "LM22", "ImmuneCompendium", "TabulaSapiensBlood")) {
  f <- file.path(ref_dir, paste0(ref_name, ".xCell2Ref.rds"))
  if (!file.exists(f)) next
  obj <- readRDS(f)
  cat("\n===", ref_name, "===\n")
  at <- attributes(obj)
  sigs <- at[["signatures"]]
  gu <- at[["genes_used"]]
  pr <- at[["params"]]
  sm <- at[["spill_mat"]]
  cts <- unique(sub("#.*", "", names(sigs)))
  cat("genes_used:", length(gu), "| sub-sigs:", length(sigs), "| cell types:", length(cts), "\n")
  cat("CTs:", paste(cts, collapse = " | "), "\n")
  rows <- do.call(rbind, lapply(names(sigs), function(sn) {
    ct <- sub("#.*", "", sn)
    gs <- as.character(sigs[[sn]])
    data.frame(subsig = sn, celltype = ct, gene = gs, stringsAsFactors = FALSE)
  }))
  write.table(rows, file.path(out_dir, paste0(ref_name, "_signatures.tsv")), sep = "\t", row.names = FALSE, quote = FALSE)
  writeLines(as.character(gu), file.path(out_dir, paste0(ref_name, "_genes_used.txt")))
  write.table(pr, file.path(out_dir, paste0(ref_name, "_params.tsv")), sep = "\t", row.names = FALSE, quote = FALSE)
  write.table(sm, file.path(out_dir, paste0(ref_name, "_spill_mat.tsv")), sep = "\t", col.names = NA, quote = FALSE)
}
cat("\nEXPORT_OK\n")
