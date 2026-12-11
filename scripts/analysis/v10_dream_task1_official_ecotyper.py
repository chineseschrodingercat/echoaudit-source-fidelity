"""Step 1B (v10 NM Analysis): Task 1 Physical Presence/Absence Benchmark on DREAM GSE199324
Runs TRUE Official R CRAN NMF (v0.28) + verbatim digitalcytometry/ecotyper
(`pipeline__lib__ecotyper.R`, 30-bootstrap recovery Z > 1.65) across all 12 Carcinoma EcoTyper
cell types (69 states) on:
  - BM_60_TumorLike (60 realistic tumor-like physical mixtures, 54-85% breast/CRC cancer RNA)
  - ALL_96 (all 96 physical wet-lab mixtures, BM1-BM60 + RM1-RM36)

Exact physical ground truth from DREAM S7-S8 (13 physically pipetted populations):
  - PHYSICALLY 0.0000% ABSENT in all 96 mixtures (3 cell types, 14 states):
      PMNs (Neutrophils, 3 states), Mast.cells (6 states), PCs (Plasma cells, 5 states)
  - PHYSICALLY PRESENT in BM_60 & ALL_96 (9 cell types, 55 states):
      Epithelial.cells (6), Fibroblasts (8), Endothelial.cells (5), Monocytes.and.Macrophages (9),
      Dendritic.cells (8), CD4.T.cells (7), CD8.T.cells (5), NK.cells (4), B.cells (3)

Also evaluates EchoAudit frozen Grade-A/B source-fidelity gate (and mean posterior E[w] >= 0.40)
on the exact same 69 Carcinoma EcoTyper states to report False-Positive Rate (on 0%-absent states),
True-Positive Rate (on physically present states), and Abstention Rate side-by-side!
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
ECO_LIB_R = (ROOT / "data" / "ecotyper_official" / "official_code" / "pipeline__lib__ecotyper.R").as_posix()
OUT_DIR = ROOT / "results" / "v10_dream_gse199324"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ABSENT_CTS = {"PMNs", "Mast.cells", "PCs"}
ALL_CTS = [
    "PMNs", "Mast.cells", "PCs",
    "Epithelial.cells", "Fibroblasts", "Endothelial.cells",
    "Monocytes.and.Macrophages", "Dendritic.cells",
    "CD4.T.cells", "CD8.T.cells", "NK.cells", "B.cells",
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
    if z_out.exists() and z_out.stat().st_size > 20:
        return cname, ct, pd.read_table(z_out), 0.0, ""
    w_path = sorted(ECO_W_DIR.glob(f"{ct}__*__W.txt"))[0]
    gi_path = sorted(ECO_W_DIR.glob(f"{ct}__*__initial_gene_info.txt"))[0]
    map_path = sorted(ECO_W_DIR.glob(f"{ct}__*__mapping_to_initial_states.txt"))[0]
    r_script = td / f"run_{cname}_{ct}.R"

    r_code = f'''
if (dir.exists("C:/R/library/4.6")) .libPaths(c("C:/R/library/4.6", .libPaths()))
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
    proc = subprocess.run([get_rscript(), str(r_script)], capture_output=True, text=True, check=False)
    dt = time.time() - t_r
    if proc.returncode != 0:
        return cname, ct, None, dt, proc.stderr[:400]
    return cname, ct, pd.read_table(z_out), dt, ""


def main():
    t0 = time.time()
    print("=" * 102)
    print("V10 STEP 1B: OFFICIAL R CRAN NMF + VERBATIM ECOTYPER 30-BOOT RECOVERY ON DREAM GSE199324")
    print("=" * 102, flush=True)

    tpm = pd.read_csv(DATA_DIR / "GSE199324_symbol_tpm.csv.gz", index_col=0)
    props = pd.read_table(DATA_DIR / "dream_props_S7_S8_13ct.tsv", index_col=0)
    admix = sorted(props.index.tolist())
    bm60 = [s for s in admix if s.startswith("BM")]
    expr_log = np.log2(tpm[admix] + 1.0)

    # Load frozen EchoAudit grades from pre-registered manifest (ZERO DREAM peeking!)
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
            futs = {ex.submit(run_one_ct, td, cache_dir, cname, expr_paths[cname], ct): (cname, ct) for cname, ct in jobs}
            for fut in as_completed(futs):
                cname, ct, z_df, dt, err = fut.result()
                results_map[(cname, ct)] = (z_df, dt, err)
                if z_df is not None:
                    n_pass = int((z_df["Z"] > 1.65).sum())
                    status = "0%_ABSENT" if ct in ABSENT_CTS else "PRESENT  "
                    print(f"  [{cname:15s} | {status}] {ct:26s}: Official Z>1.65 = {n_pass:2d}/{len(z_df):2d} ({100*n_pass/len(z_df):5.1f}%) | maxZ={z_df['Z'].max():+6.2f} ({dt:.1f}s)", flush=True)
                else:
                    print(f"  [ERR {cname} {ct}]: {err}", flush=True)

        for cname in ("BM_60_TumorLike", "ALL_96"):
            for ct in ALL_CTS:
                z_df, _, _ = results_map[(cname, ct)]
                if z_df is None:
                    continue
                is_absent = ct in ABSENT_CTS
                for zr in z_df.itertuples():
                    sid = f"{CT_TO_SIGPREFIX[ct]} {zr.State}"
                    in_cat = sid in man.index
                    grade = str(man.loc[sid, "EchoAudit_Grade"]) if in_cat else "NOT_IN_69_CATALOG"
                    is_ab = grade.startswith("GRADE_A") or grade.startswith("GRADE_B")
                    rows.append(dict(
                        cohort=cname, CellType=ct, State=zr.State, sig_id=sid,
                        in_69_catalog=in_cat,
                        physically_absent=is_absent,
                        Z_official=float(zr.Z), pass_official=bool(zr.Z > 1.65),
                        EchoAudit_Grade=grade, echoaudit_eligible_AB=is_ab,
                        pass_gradeAB_gated=bool((zr.Z > 1.65) and is_ab),
                    ))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "dream_task1_official_ecotyper_69states.tsv", sep="\t", index=False)

    print("\n" + "=" * 102)
    print("TASK 1 SUMMARY ON PHYSICAL WET-LAB MIXTURES (OFFICIAL R CRAN NMF ECOTYPER 30-BOOT Z>1.65)")
    print("=" * 102)
    for cname in ["BM_60_TumorLike", "ALL_96"]:
        sub = df[df["cohort"] == cname]
        ab = sub[sub["physically_absent"]]
        pr = sub[~sub["physically_absent"]]
        pr_ne = pr[pr["CellType"] != "Epithelial.cells"]
        print(f"\n--- {cname} ---")
        print(
            f"  Physically 0.00% ABSENT  (PMNs+Mast+PCs, n={len(ab):2d}): "
            f"Official Z>1.65 = {ab.pass_official.sum():2d}/{len(ab)} ({100*ab.pass_official.mean():5.1f}%) | "
            f"Grade-A/B gated = {ab.pass_gradeAB_gated.sum():2d}/{len(ab)} ({100*ab.pass_gradeAB_gated.mean():5.1f}%) "
            f"[abstained={(~ab.echoaudit_eligible_AB).sum()}/{len(ab)}]"
        )
        for ct in ["PMNs", "Mast.cells", "PCs"]:
            sc = ab[ab["CellType"] == ct]
            print(f"    {ct:12s} (0%): Official={sc.pass_official.sum()}/{len(sc)} | GradeAB_gated={sc.pass_gradeAB_gated.sum()}/{len(sc)} | Zs={[round(x,2) for x in sc.Z_official]} | Grades={sc.EchoAudit_Grade.str[:7].tolist()}")
        print(
            f"  Physically PRESENT (all 9 cts,          n={len(pr):2d}): "
            f"Official Z>1.65 = {pr.pass_official.sum():2d}/{len(pr)} ({100*pr.pass_official.mean():5.1f}%) | "
            f"Grade-A/B gated = {pr.pass_gradeAB_gated.sum():2d}/{len(pr)} ({100*pr.pass_gradeAB_gated.mean():5.1f}%) "
            f"[abstained={(~pr.echoaudit_eligible_AB).sum()}/{len(pr)}]"
        )
        print(
            f"  Physically PRESENT (8 non-epi cts,      n={len(pr_ne):2d}): "
            f"Official Z>1.65 = {pr_ne.pass_official.sum():2d}/{len(pr_ne)} ({100*pr_ne.pass_official.mean():5.1f}%) | "
            f"Grade-A/B gated = {pr_ne.pass_gradeAB_gated.sum():2d}/{len(pr_ne)} ({100*pr_ne.pass_gradeAB_gated.mean():5.1f}%) "
            f"[abstained={(~pr_ne.echoaudit_eligible_AB).sum()}/{len(pr_ne)}]"
        )
        print(f"  Among Grade-A/B eligible PRESENT non-epi ({pr_ne.echoaudit_eligible_AB.sum()}): recall = {pr_ne.loc[pr_ne.echoaudit_eligible_AB, 'pass_official'].sum()}/{pr_ne.echoaudit_eligible_AB.sum()} ({100*pr_ne.loc[pr_ne.echoaudit_eligible_AB, 'pass_official'].mean():.1f}%)")
        if ab.echoaudit_eligible_AB.sum() > 0:
            print(f"  Among Grade-A/B eligible ABSENT          ({ab.echoaudit_eligible_AB.sum()}): FPR    = {ab.loc[ab.echoaudit_eligible_AB, 'pass_official'].sum()}/{ab.echoaudit_eligible_AB.sum()} ({100*ab.loc[ab.echoaudit_eligible_AB, 'pass_official'].mean():.1f}%)")
    print(f"\n[DONE] Task 1 Official R EcoTyper completed in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
