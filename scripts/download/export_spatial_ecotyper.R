root <- Sys.getenv("ECHOAUDIT_ROOT", unset = ".")
p <- file.path(root, "data", "ecotyper_official", "spatial_ecotyper_2026", "inst", "extdata")
out_dir <- file.path(root, "data", "ecotyper_official", "spatial_ecotyper_2026", "exported_tsv")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

for (fn in c("SE_CellStates.rds", "SE_consensus_markers.rds", "SE_recovery_model.rds")) {
  obj <- readRDS(file.path(p, fn))
  cat("\n================ ", fn, " ================\n", sep = "")
  cat("class:", paste(class(obj), collapse = ","), " length:", length(obj), "\n")
  if (is.list(obj)) {
    cat("names:", paste(head(names(obj), 30), collapse = ", "), "\n")
  }
  str(obj, max.level = 2)
}

# Export SE_CellStates, SE_consensus_markers, and SE_recovery_model to TSV for Python
cs <- readRDS(file.path(p, "SE_CellStates.rds"))
if (is.data.frame(cs)) {
  write.table(cs, file.path(out_dir, "SE_CellStates.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
} else if (is.list(cs)) {
  rows <- do.call(rbind, lapply(names(cs), function(nm) data.frame(SE = nm, State = as.character(cs[[nm]]), stringsAsFactors = FALSE)))
  write.table(rows, file.path(out_dir, "SE_CellStates.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
}

cm <- readRDS(file.path(p, "SE_consensus_markers.rds"))
if (is.data.frame(cm)) {
  write.table(cm, file.path(out_dir, "SE_consensus_markers.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
} else if (is.list(cm)) {
  rows <- do.call(rbind, lapply(names(cm), function(nm) data.frame(SE = nm, Gene = as.character(cm[[nm]]), stringsAsFactors = FALSE)))
  write.table(rows, file.path(out_dir, "SE_consensus_markers.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
}

rmod <- readRDS(file.path(p, "SE_recovery_model.rds"))
if (is.matrix(rmod) || is.data.frame(rmod)) {
  write.table(rmod, file.path(out_dir, "SE_recovery_model_W.tsv"), sep = "\t", quote = FALSE, col.names = NA)
} else if (is.list(rmod)) {
  for (nm in names(rmod)) {
    el <- rmod[[nm]]
    if (is.matrix(el) || is.data.frame(el)) {
      write.table(el, file.path(out_dir, paste0("SE_recovery_model__", gsub("[^A-Za-z0-9_.-]", "_", nm), ".tsv")), sep = "\t", quote = FALSE, col.names = NA)
    }
  }
}
cat("\nExported SpatialEcoTyper RDS contents to", out_dir, "\n")
