"""Estimate cohort recovery in DREAM with the EcoTyper R functions.

Report the 69 catalog states, including 63 non-epithelial states. Keep
two additional mapped states in the export for traceability. The omitted
inputs are neutrophils, mast cells and plasma cells (3, 6 and 6 states).
The script uses R's configured library directories and runs all 24 jobs.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT, get_rscript

DATA_DIR = ROOT / "temp" / "data" / "dream_gse199324"
ECO_W_DIR = ROOT / "data" / "ecotyper_official" / "W_matrices"
ECO_LIB_R = (
    ROOT / "data" / "ecotyper_official" / "official_code" / "pipeline__lib__ecotyper.R"
).as_posix()
OUT_DIR = ROOT / "results" / "v10_dream_gse199324"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ABSENT_CTS = {"PMNs", "Mast.cells", "PCs"}
ALL_CTS = [
    "PMNs",
    "Mast.cells",
    "PCs",
    "Epithelial.cells",
    "Fibroblasts",
    "Endothelial.cells",
    "Monocytes.and.Macrophages",
    "Dendritic.cells",
    "CD4.T.cells",
    "CD8.T.cells",
    "NK.cells",
    "B.cells",
]

CT_TO_SIGPREFIX = {
    "PMNs": "EcoTyper::Neutrophils",
    "Mast.cells": "EcoTyper::Mast cells",
    "PCs": "EcoTyper::Plasma cells",
    "Epithelial.cells": "EcoTyper::Epithelial cells",
    "Fibroblasts": "EcoTyper::Fibroblasts",
    "Endothelial.cells": "EcoTyper::Endothelial cells",
    "Monocytes.and.Macrophages": "EcoTyper::Monocytes/Macrophages",
    "Dendritic.cells": "EcoTyper::Dendritic cells",
    "CD4.T.cells": "EcoTyper::CD4 T cells",
    "CD8.T.cells": "EcoTyper::CD8 T cells",
    "NK.cells": "EcoTyper::NK cells",
    "B.cells": "EcoTyper::B cells",
}


def run_one_ct(td: Path, cache_dir: Path, cname: str, expr_path: Path, ct: str):
    z_out = cache_dir / f"Z_{cname}_{ct}.tsv"
    w_path = sorted(ECO_W_DIR.glob(f"{ct}__*__W.txt"))[0]
    gi_path = sorted(ECO_W_DIR.glob(f"{ct}__*__initial_gene_info.txt"))[0]
    map_path = sorted(ECO_W_DIR.glob(f"{ct}__*__mapping_to_initial_states.txt"))[0]
    r_script = td / f"run_{cname}_{ct}.R"

    r_code = f'''
suppressPackageStartupMessages(library(NMF))
source("{ECO_LIB_R}")
W <- read.delim("{w_path.as_posix()}", check.names=FALSE)
initial_gene_info <- read.delim("{gi_path.as_posix()}", check.names=FALSE)
mapping <- read.delim("{map_path.as_posix()}", check.names=FALSE)
data <- read.delim("{expr_path.as_posix()}", row.names=1, check.names=FALSE)
data <- data[match(initial_gene_info$Gene, rownames(data)), , drop=FALSE]
rownames(data) <- initial_gene_info$Gene
data[is.na(data)] <- 0
tmp_cp <- colnames(data)
data <- t(apply(data, 1, scale))
colnames(data) <- tmp_cp
data[is.na(data)] <- 0

set.seed(1234)
nmf_res <- NMFpredict(W, data)
H <- nmf_res@fit@H
rownames(H) <- colnames(W)
H_norm <- apply(H, 2, function(x) x / sum(x))
assignment <- data.frame(ID = colnames(H_norm), State = apply(H_norm, 2, function(x) rownames(H_norm)[which.max(x)]), stringsAsFactors=FALSE)
ref_avg <- averge_FC_marker_genes(data, initial_gene_info, assignment)

n_boot <- 30
boot_mat <- NULL
for (b in 1:n_boot) {{
  set.seed(100 + b)
  rand_data <- t(apply(data, 1, sample))
  colnames(rand_data) <- colnames(data)
  nmf_b <- NMFpredict(W, rand_data)
  Hb <- apply(nmf_b@fit@H, 2, function(x) x / sum(x))
  rownames(Hb) <- colnames(W)
  asg_b <- data.frame(ID = colnames(Hb), State = apply(Hb, 2, function(x) rownames(Hb)[which.max(x)]), stringsAsFactors=FALSE)
  ba <- averge_FC_marker_genes(rand_data, initial_gene_info, asg_b)
  boot_mat <- rbind(boot_mat, ba)
}}
means <- apply(boot_mat, 2, function(x) mean(x, na.rm=TRUE))
sds <- apply(boot_mat, 2, function(x) sd(x, na.rm=TRUE))
Z <- (ref_avg - means) / sds
df_z <- data.frame(InitialState = names(ref_avg), Z = Z, RefMean = ref_avg, BootMean = means, BootSD = sds)
df_out <- df_z[match(mapping$InitialState, df_z$InitialState), ]
df_out$State <- mapping$State
write.table(df_out, "{z_out.as_posix()}", sep="\\t", row.names=FALSE, quote=FALSE)
'''
    r_script.write_text(r_code, encoding="utf-8")
    t_r = time.time()
    proc = subprocess.run(
        [get_rscript(), str(r_script)], capture_output=True, text=True, check=False
    )
    dt = time.time() - t_r
    if proc.returncode != 0:
        return cname, ct, None, dt, proc.stderr[:400]
    return cname, ct, pd.read_table(z_out), dt, ""


def main():
    t0 = time.time()
    print("DREAM recovery, 30 permutations per cell type")

    tpm = pd.read_csv(DATA_DIR / "GSE199324_symbol_tpm.csv.gz", index_col=0)
    props = pd.read_table(DATA_DIR / "dream_props_S7_S8_13ct.tsv", index_col=0)
    admix = sorted(props.index.tolist())
    bm60 = [s for s in admix if s.startswith("BM")]
    expr_log = np.log2(tpm[admix] + 1.0)

    # Map states before evaluating recovery.
    man = pd.read_table(OUT_DIR / "dream_preregistered_signature_map.tsv").set_index("sig_id")

    rows = []
    with tempfile.TemporaryDirectory(prefix="v10_dream_eco_") as tmpd:
        td = Path(tmpd)
        expr_paths = {}
        for cname, sids in [("BM_60_TumorLike", bm60), ("ALL_96", admix)]:
            ep = td / f"expr_{cname}.tsv"
            expr_log[sids].to_csv(ep, sep="\t")
            expr_paths[cname] = ep

        cache_dir = OUT_DIR / "r_raw_z"
        cache_dir.mkdir(parents=True, exist_ok=True)
        jobs = [(cname, ct) for cname in ("BM_60_TumorLike", "ALL_96") for ct in ALL_CTS]
        results_map = {}
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {
                ex.submit(run_one_ct, td, cache_dir, cname, expr_paths[cname], ct): (cname, ct)
                for cname, ct in jobs
            }
            for fut in as_completed(futs):
                cname, ct, z_df, dt, err = fut.result()
                results_map[(cname, ct)] = (z_df, dt, err)
                if z_df is not None:
                    n_pass = int((z_df["Z"] > 1.65).sum())
                    status = "0%_ABSENT" if ct in ABSENT_CTS else "PRESENT  "
                    print(
                        f"  [{cname:15s} | {status}] {ct:26s}: Official Z>1.65 = {n_pass:2d}/{len(z_df):2d} ({100 * n_pass / len(z_df):5.1f}%) | maxZ={z_df['Z'].max():+6.2f} ({dt:.1f}s)",
                        flush=True,
                    )
                else:
                    print(f"  [ERR {cname} {ct}]: {err}", flush=True)

        for cname in ("BM_60_TumorLike", "ALL_96"):
            for ct in ALL_CTS:
                z_df, _, _ = results_map[(cname, ct)]
                if z_df is None:
                    error = results_map[(cname, ct)][2]
                    raise RuntimeError(f"Recovery failed for {cname}/{ct}: {error}")
                is_absent = ct in ABSENT_CTS
                for zr in z_df.itertuples():
                    sid = f"{CT_TO_SIGPREFIX[ct]} {zr.State}"
                    in_cat = sid in man.index
                    grade = str(man.loc[sid, "EchoAudit_Grade"]) if in_cat else "NOT_IN_69_CATALOG"
                    is_ab = grade.startswith("GRADE_A") or grade.startswith("GRADE_B")
                    rows.append(
                        dict(
                            cohort=cname,
                            CellType=ct,
                            State=zr.State,
                            sig_id=sid,
                            in_69_catalog=in_cat,
                            physically_absent=is_absent,
                            Z_official=float(zr.Z),
                            pass_official=bool(zr.Z > 1.65),
                            EchoAudit_Grade=grade,
                            echoaudit_eligible_AB=is_ab,
                            pass_gradeAB_gated=bool((zr.Z > 1.65) and is_ab),
                        )
                    )

    df = pd.DataFrame(rows)
    if df.duplicated(["cohort", "sig_id"]).any():
        raise ValueError("Duplicate cohort-state pair")
    expected = {key for key in man.index if key.startswith("EcoTyper::")}
    if len(expected) != 69:
        raise ValueError(f"Expected 69 catalog states, found {len(expected)}")
    reported = df.loc[df.in_69_catalog & df.CellType.ne("Epithelial.cells")]
    for name in expr_paths:
        found = set(df.loc[(df.cohort == name) & df.in_69_catalog, "sig_id"])
        if found != expected:
            raise ValueError(f"Incomplete recovery for {name}: {sorted(expected - found)}")
    df.to_csv(OUT_DIR / "dream_task1_official_ecotyper_69states.tsv", sep="\t", index=False)
    for (cohort, absent), group in reported.groupby(["cohort", "physically_absent"]):
        label = "omitted" if absent else "represented"
        for gate, rows in (("all", group), ("A/B", group[group.echoaudit_eligible_AB])):
            finite = np.isfinite(rows.Z_official)
            passed = (finite & rows.Z_official.gt(1.65)).sum()
            print(
                f"{cohort} {label} {gate}: candidates={len(group)} retained={len(rows)} "
                f"finite={finite.sum()} passed={passed}"
            )
    print(f"Elapsed: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
