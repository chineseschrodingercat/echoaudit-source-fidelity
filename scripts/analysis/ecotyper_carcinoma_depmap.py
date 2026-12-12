"""Evaluate official Carcinoma EcoTyper cell-state recovery (30-bootstrap
permutation significance) on microenvironment-free DepMap 24Q4 cancer cell lines
and calibrate against Gaussian noise controls.
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_ind
from statsmodels.stats.multitest import multipletests

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

DATA = ROOT / "data"
W_DIR = DATA / "ecotyper_official" / "W_matrices"
ECO_DIR = DATA / "signatures" / "ecotyper_all12"
DEPMAP_DIR = DATA / "depmap_24q4"
OUT_DIR = ROOT / "results" / "verifications"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CELL_TYPES = [
    "B.cells",
    "CD4.T.cells",
    "CD8.T.cells",
    "Dendritic.cells",
    "Endothelial.cells",
    "Epithelial.cells",
    "Fibroblasts",
    "Mast.cells",
    "Monocytes.and.Macrophages",
    "NK.cells",
    "PCs",
    "PMNs",
]

# Non-carcinoma solid lineages excluded in the strict epithelial-organ carcinoma sensitivity cohort
NON_CARCINOMA_LINEAGES = {
    "Soft Tissue",
    "Bone",
    "CNS/Brain",
    "Peripheral Nervous System",
    "Skin",
    "Eye",
    "Pleura",
    "Other",
}


def load_depmap_24q4():
    models = pd.read_csv(DEPMAP_DIR / "Model.csv", index_col="ModelID")
    expr = pd.read_csv(DEPMAP_DIR / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", index_col=0)
    info = models.loc[
        expr.index,
        [
            "CellLineName",
            "ModelType",
            "OncotreeLineage",
            "OncotreePrimaryDisease",
            "OncotreeSubtype",
        ],
    ].copy()
    excl = (
        info.ModelType.ne("Cell Line")
        | info.OncotreeLineage.isin(["Lymphoid", "Myeloid", "B lymphoblast", "Fibroblast"])
        | info.OncotreePrimaryDisease.eq("Non-Cancerous")
        | info.OncotreeLineage.isna()
        | info.OncotreePrimaryDisease.isna()
    )
    info = info[~excl].copy()
    expr = expr.loc[info.index].T
    expr.index = expr.index.str.extract(r"^(.*) \(\d+\)$", expand=False)
    expr = expr.groupby(level=0, sort=False).mean()
    return expr, info


def scale_rows_r(mat: np.ndarray) -> np.ndarray:
    """Exact R t(apply(data, 1, scale)) with ddof=1 and NaN/Inf -> 0."""
    means = mat.mean(axis=1, keepdims=True)
    stds = mat.std(axis=1, ddof=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (mat - means) / stds
    z[~np.isfinite(z)] = 0.0
    return z


def nmf_predict_from_scaled(
    W_full: np.ndarray,
    scaled_data: np.ndarray,
    rng: np.random.Generator,
    max_iter: int = 1000,
    tol: float = 1e-6,
) -> np.ndarray:
    """Exact port of pipeline/lib/ecotyper.R :: NMFpredict(W, scaled_data).

    W_full has shape (2*G, K) ordered as [__pos rows; __neg rows] aligned with scaled_data (G, N).
    Returns column-normalized H (K, N) summing to 1 per sample.
    """
    v_pos = np.maximum(scaled_data, 0.0)
    v_neg = np.maximum(-scaled_data, 0.0)
    V_full = np.vstack([v_pos, v_neg])

    # Line 31-32 of lib/ecotyper.R: keep rows with var(to_predict) > 0
    keep = V_full.var(axis=1, ddof=1) > 0
    V = V_full[keep]
    W = W_full[keep]

    eps = np.finfo(np.float64).eps
    k = W.shape[1]
    n = V.shape[1]

    # Positive random initialization (fixed-W KL-NMF is strictly convex in H)
    H = rng.uniform(0.1, 1.0, size=(k, n))
    W_col_sum = W.sum(axis=0, keepdims=True).T + eps  # (k, 1)
    WT = W.T

    prev_assign = None
    stable_checks = 0
    for it in range(1, max_iter + 1):
        WH = np.maximum(W @ H, eps)
        H_new = H * ((WT @ (V / WH)) / W_col_sum)
        if it % 10 == 0:
            H_new = np.maximum(H_new, eps)
            rel_diff = np.max(np.abs(H_new - H)) / (np.max(H) + eps)
            H = H_new
            cur_assign = np.argmax(H, axis=0)
            if prev_assign is not None and np.array_equal(cur_assign, prev_assign):
                stable_checks += 1
            else:
                stable_checks = 0
            prev_assign = cur_assign
            # Converged by either strict numerical tolerance or R NMF Stop='connectivity' (40 checks)
            if rel_diff < tol or (stable_checks >= 40 and rel_diff < 1e-4):
                break
        else:
            H = H_new

    H_norm = H / (H.sum(axis=0, keepdims=True) + eps)
    return H_norm


def average_fc_marker_genes(
    scaled_data: np.ndarray,
    gene_state_idx: np.ndarray,
    sample_assign_idx: np.ndarray,
    n_states: int,
) -> np.ndarray:
    """Exact port of pipeline/lib/ecotyper.R :: averge_FC_marker_genes (lines 52-74).

    For each initial state x in 0..n_states-1:
      FC_g = mean(data[g, assign==x]) - mean(data[g, assign!=x])
      score[x] = mean(FC_g for g belonging to state x), requiring >= 2 marker genes & >=1 assigned sample.
    """
    scores = np.full(n_states, np.nan, dtype=np.float64)
    n_samples = scaled_data.shape[1]
    for s in range(n_states):
        g_mask = gene_state_idx == s
        if g_mask.sum() < 2:
            continue
        in_mask = sample_assign_idx == s
        n_in = int(in_mask.sum())
        if n_in == 0 or n_in == n_samples:
            continue
        sub = scaled_data[g_mask, :]
        fc = sub[:, in_mask].mean(axis=1) - sub[:, ~in_mask].mean(axis=1)
        scores[s] = float(np.nanmean(fc))
    return scores


def run_celltype_recovery_and_significance(
    ct: str,
    expr_df: pd.DataFrame,
    n_bootstraps: int = 30,
    seed_base: int = 100,
):
    w_file = next(W_DIR.glob(f"{ct}__k*__W.txt"))
    igi_file = next(W_DIR.glob(f"{ct}__k*__initial_gene_info.txt"))
    map_file = next(W_DIR.glob(f"{ct}__k*__mapping_to_initial_states.txt"))

    W_df = pd.read_table(w_file, index_col=0)
    igi = pd.read_table(igi_file)
    mp = pd.read_table(map_file)

    # Exact gene order matching state_recovery_bulk.R line 49 and NMFpredict line 5-6
    pos_rows = [r for r in W_df.index if r.endswith("__pos")]
    genes = [r[:-5] for r in pos_rows]
    # Reorder igi to match genes order (verified 1:1 identical set)
    igi_aligned = igi.set_index("Gene").loc[genes].reset_index()

    # Exact unmodified match (as in R state_recovery_bulk.R line 49), missing -> 0
    avail = set(expr_df.index)
    n_matched_exact = sum(1 for g in genes if g in avail)
    sub = expr_df.reindex(genes).fillna(0.0).to_numpy(dtype=np.float64)
    scaled_data = scale_rows_r(sub)

    w_row_order = [g + "__pos" for g in genes] + [g + "__neg" for g in genes]
    W_full = W_df.reindex(w_row_order).fillna(0.0).to_numpy(dtype=np.float64)
    init_states = list(W_df.columns)
    state_to_idx = {s: i for i, s in enumerate(init_states)}
    n_states = len(init_states)
    gene_state_idx = np.array([state_to_idx[s] for s in igi_aligned["State"]], dtype=np.int64)

    # Reference NMFpredict
    rng_ref = np.random.default_rng(42)
    H_init = nmf_predict_from_scaled(W_full, scaled_data, rng_ref)
    assign_idx = np.argmax(H_init, axis=0)
    ref_avg = average_fc_marker_genes(scaled_data, gene_state_idx, assign_idx, n_states)

    # 30-bootstrap row-permutation null (exact lines 85-101 of lib/ecotyper.R)
    boot_avgs = np.full((n_bootstraps, n_states), np.nan, dtype=np.float64)
    n_genes, n_samples = scaled_data.shape
    for b in range(n_bootstraps):
        rng_b = np.random.default_rng(seed_base + b + 1)
        rand_data = np.empty_like(scaled_data)
        for gi in range(n_genes):
            rand_data[gi] = scaled_data[gi, rng_b.permutation(n_samples)]
        H_b = nmf_predict_from_scaled(W_full, rand_data, rng_b, max_iter=600)
        assign_b = np.argmax(H_b, axis=0)
        boot_avgs[b] = average_fc_marker_genes(rand_data, gene_state_idx, assign_b, n_states)

    with np.errstate(all="ignore"):
        boot_mean = np.nanmean(boot_avgs, axis=0)
        boot_sd = np.nanstd(boot_avgs, axis=0, ddof=1)
        z_scores = (ref_avg - boot_mean) / boot_sd

    # Counts of samples assigned to each initial state
    assign_counts = np.bincount(assign_idx, minlength=n_states)

    # Map to final states (exact lines 113-115 of lib/ecotyper.R)
    sig_rows = []
    for _, row in mp.iterrows():
        fin_s = str(row["State"])
        ini_s = str(row["InitialState"])
        si = state_to_idx[ini_s]
        sig_rows.append(
            dict(
                CellType=ct,
                State=fin_s,
                ID=f"{ct}_{fin_s}",
                InitialState=ini_s,
                n_genes_total=len(genes),
                n_genes_matched=n_matched_exact,
                n_state_markers=int((gene_state_idx == si).sum()),
                n_samples_assigned=int(assign_counts[si]),
                pct_samples_assigned=100.0 * assign_counts[si] / n_samples,
                RefMean=float(ref_avg[si]),
                BootstrapMean=float(boot_mean[si]),
                BootstrapSD=float(boot_sd[si]),
                Z=float(z_scores[si]),
                Significant_Z_gt_1_65=bool(np.isfinite(z_scores[si]) and z_scores[si] > 1.65),
            )
        )

    # Final H matrix (lines 80-81 of state_recovery_bulk.R)
    H_init_df = pd.DataFrame(H_init, index=init_states, columns=expr_df.columns)
    H_fin = H_init_df.loc[mp["InitialState"].tolist()].copy()
    H_fin.index = [f"{ct}_{s}" for s in mp["State"].tolist()]

    # Exact state_assignment.txt (lines 84-86 of state_recovery_bulk.R)
    init_to_fin = dict(zip(mp["InitialState"].astype(str), mp["State"].astype(str)))
    sample_fin_state = pd.Series(
        [init_to_fin.get(init_states[i], None) for i in assign_idx],
        index=expr_df.columns,
    ).dropna()

    return pd.DataFrame(sig_rows), H_fin, sample_fin_state


def run_ecotypes_recovery(
    all_H_full: pd.DataFrame, sample_fin_states: dict, ecotypes_df: pd.DataFrame
):
    """Exact port of pipeline/ecotypes_recovery.R lines 44-101."""
    # Check AssignedToEcotypeStates (line 44-56 & line 99)
    assigned_any_ecotype_state = set()
    for ct, ser in sample_fin_states.items():
        valid_states = set(ecotypes_df.loc[ecotypes_df["CellType"] == ct, "State"])
        assigned_any_ecotype_state.update(ser[ser.isin(valid_states)].index)

    all_H = all_H_full.loc[ecotypes_df["ID"].tolist()].copy()
    ce_levels = [f"CE{i}" for i in range(1, 11)]
    ce_H = pd.DataFrame(index=ce_levels, columns=all_H.columns, dtype=float)
    ce_P = pd.DataFrame(index=ce_levels, columns=all_H.columns, dtype=float)

    for ce in ce_levels:
        inc = ecotypes_df.loc[ecotypes_df["Ecotype"] == ce, "ID"].tolist()
        in_mask = all_H.index.isin(inc)
        ce_H.loc[ce] = all_H.loc[in_mask].mean(axis=0)
        vals_in = all_H.loc[in_mask].to_numpy()
        vals_out = all_H.loc[~in_mask].to_numpy()
        _, pvals = ttest_ind(vals_in, vals_out, axis=0, equal_var=False)
        ce_P.loc[ce] = np.nan_to_num(pvals, nan=1.0)

    ce_H_norm = ce_H.div(ce_H.sum(axis=0), axis=1)
    max_ce = ce_H_norm.idxmax(axis=0)
    assign_p = pd.Series(
        [ce_P.loc[max_ce[s], s] for s in ce_H_norm.columns], index=ce_H_norm.columns
    )
    _, assign_q, _, _ = multipletests(assign_p.to_numpy(), method="fdr_bh")
    assign_q = pd.Series(assign_q, index=ce_H_norm.columns)
    in_eco_states = pd.Series(
        [s in assigned_any_ecotype_state for s in ce_H_norm.columns], index=ce_H_norm.columns
    )
    assigned_ce = pd.Series(
        np.where((assign_q < 0.25) & in_eco_states, max_ce, "Unassigned"),
        index=ce_H_norm.columns,
    )
    return ce_H_norm, assigned_ce, assign_q, all_H


def load_table_s3d_s4a():
    # Parse EcoTyper Cell 2021 Table S3D (Meta-z score across 7 scRNA-seq cohorts)
    s3d = pd.read_excel(
        DATA / "signatures" / "ecotyper_cell2021_tableS3.xlsx", sheet_name="S3D", skiprows=5
    )
    s3d = s3d.iloc[:, [0, 1, 9]].copy()
    s3d.columns = ["CT_pretty", "State", "Published_scRNA_MetaZ"]
    s3d = s3d.dropna(subset=["CT_pretty", "State"])

    ct_pretty_to_dir = {
        "B cells": "B.cells",
        "CD4 T cells": "CD4.T.cells",
        "CD8 T cells": "CD8.T.cells",
        "Dendritic cells": "Dendritic.cells",
        "Endothelial cells": "Endothelial.cells",
        "Epithelial cells": "Epithelial.cells",
        "Fibroblasts": "Fibroblasts",
        "Mast cells": "Mast.cells",
        "Monocytes/Macrophages": "Monocytes.and.Macrophages",
        "NK cells": "NK.cells",
        "Plasma cells": "PCs",
        "PMNs": "PMNs",
    }
    s3d["CellType"] = s3d["CT_pretty"].astype(str).str.strip().map(ct_pretty_to_dir)
    s3d["ID"] = s3d["CellType"] + "_" + s3d["State"].astype(str).str.strip()
    s3d["Published_scRNA_MetaZ"] = pd.to_numeric(s3d["Published_scRNA_MetaZ"], errors="coerce")

    s4a = pd.read_excel(
        DATA / "signatures" / "ecotyper_cell2021_tableS4.xlsx", sheet_name="S4A", skiprows=7
    )
    s4a = s4a.iloc[:, [0, 1, 3, 4, 6, 7, 9]].copy()
    s4a.columns = [
        "CT_pretty",
        "State",
        "Annotation",
        "Ecotype_S4A",
        "OS_Z",
        "Jaccard_Lambrechts",
        "Jaccard_Zilionis",
    ]
    s4a = s4a.dropna(subset=["CT_pretty", "State"])
    s4a["CellType"] = s4a["CT_pretty"].astype(str).str.strip().map(ct_pretty_to_dir)
    s4a["ID"] = s4a["CellType"] + "_" + s4a["State"].astype(str).str.strip()
    return s3d[["ID", "Published_scRNA_MetaZ"]], s4a[
        ["ID", "Annotation", "Ecotype_S4A", "OS_Z", "Jaccard_Lambrechts", "Jaccard_Zilionis"]
    ]


def evaluate_cohort(
    name: str, expr_df: pd.DataFrame, ecotypes_df: pd.DataFrame, n_bootstraps: int = 30
):
    t0 = time.time()
    print(
        f"\n{'=' * 80}\nRunning official EcoTyper recovery + {n_bootstraps}-bootstrap significance on: {name} (n={expr_df.shape[1]})\n{'=' * 80}"
    )
    sig_parts = []
    H_parts = []
    fin_states = {}
    for ct in CELL_TYPES:
        tct = time.time()
        df_s, H_fin, st_ser = run_celltype_recovery_and_significance(
            ct, expr_df, n_bootstraps=n_bootstraps
        )
        sig_parts.append(df_s)
        H_parts.append(H_fin)
        fin_states[ct] = st_ser
        n_sig = int(df_s["Significant_Z_gt_1_65"].sum())
        med_z = float(df_s["Z"].median())
        print(
            f"  [{ct:26s}] {n_sig:2d}/{len(df_s):2d} states Z>1.65 | median Z={med_z:6.2f} | max Z={df_s['Z'].max():6.2f} ({time.time() - tct:.1f}s)"
        )

    sig_all = pd.concat(sig_parts, ignore_index=True)
    all_H_full = pd.concat(H_parts, axis=0)
    ce_H_norm, assigned_ce, assign_q, all_H_eco = run_ecotypes_recovery(
        all_H_full, fin_states, ecotypes_df
    )

    # Within-Ecotype pairwise Spearman correlation of official NMF H
    ce_rows = []
    for ce in [f"CE{i}" for i in range(1, 11)]:
        inc = ecotypes_df.loc[ecotypes_df["Ecotype"] == ce, "ID"].tolist()
        rhos = [
            spearmanr(all_H_eco.loc[inc[i]], all_H_eco.loc[inc[j]]).statistic
            for i in range(len(inc))
            for j in range(i + 1, len(inc))
        ]
        sub_sig = sig_all[sig_all["ID"].isin(inc)]
        ce_rows.append(
            dict(
                Cohort=name,
                Ecotype=ce,
                n_states=len(inc),
                n_states_Z_gt_1_65=int(sub_sig["Significant_Z_gt_1_65"].sum()),
                n_nonEpi_states=int((sub_sig["CellType"] != "Epithelial.cells").sum()),
                n_nonEpi_Z_gt_1_65=int(
                    (
                        (sub_sig["CellType"] != "Epithelial.cells")
                        & sub_sig["Significant_Z_gt_1_65"]
                    ).sum()
                ),
                median_Z=round(float(sub_sig["Z"].median()), 2),
                min_Z=round(float(sub_sig["Z"].min()), 2),
                max_Z=round(float(sub_sig["Z"].max()), 2),
                n_samples_assigned=int((assigned_ce == ce).sum()),
                pct_samples_assigned=round(100.0 * (assigned_ce == ce).mean(), 1),
                med_within_CE_H_rho=round(float(np.median(rhos)), 3),
                max_within_CE_H_rho=round(float(np.max(rhos)), 3),
            )
        )
    ce_summary = pd.DataFrame(ce_rows)
    n_assigned = int((assigned_ce != "Unassigned").sum())
    n_non_epi_tot = int((sig_all["CellType"] != "Epithelial.cells").sum())
    n_non_epi_sig = int(
        ((sig_all["CellType"] != "Epithelial.cells") & sig_all["Significant_Z_gt_1_65"]).sum()
    )
    print(f"\nSUMMARY [{name}] ({time.time() - t0:.1f}s):")
    print(
        f"  ALL 69 states passing Z > 1.65:          {sig_all['Significant_Z_gt_1_65'].sum()}/69 ({100 * sig_all['Significant_Z_gt_1_65'].mean():.1f}%) | median Z = {sig_all['Z'].median():.2f}"
    )
    print(
        f"  63 NON-EPITHELIAL states passing Z>1.65: {n_non_epi_sig}/{n_non_epi_tot} ({100 * n_non_epi_sig / n_non_epi_tot:.1f}%) | median Z = {sig_all.loc[sig_all['CellType'] != 'Epithelial.cells', 'Z'].median():.2f}"
    )
    print(
        f"  Samples assigned to CE1-CE10 (FDR<0.25): {n_assigned}/{len(assigned_ce)} ({100 * n_assigned / len(assigned_ce):.1f}%)"
    )
    return sig_all, ce_summary, assigned_ce


def main():
    t_start = time.time()
    ecotypes_df = pd.read_table(ECO_DIR / "ecotypes.txt")
    expr_all, info_all = load_depmap_24q4()
    print(
        f"Loaded DepMap 24Q4 pure solid cancer lines: {expr_all.shape[0]} genes x {expr_all.shape[1]} lines"
    )
    assert expr_all.shape[1] == 1329, f"Expected 1329, got {expr_all.shape[1]}"

    # Strict epithelial-organ carcinoma-only cohort
    is_carc = ~info_all["OncotreeLineage"].isin(NON_CARCINOMA_LINEAGES)
    expr_carc = expr_all.loc[:, is_carc]
    print(
        f"Strict epithelial-organ CARCINOMA subset: {expr_carc.shape[1]} lines (lineages: {sorted(info_all.loc[is_carc, 'OncotreeLineage'].unique())})"
    )

    # Full 1,329 pure solid cancer cell lines
    sig_1329, ce_1329, assign_1329 = evaluate_cohort(
        "DepMap_1329_SolidCancer", expr_all, ecotypes_df, n_bootstraps=30
    )

    # Strict 889 pure epithelial-organ carcinoma cell lines
    sig_carc, ce_carc, assign_carc = evaluate_cohort(
        f"DepMap_{expr_carc.shape[1]}_PureCarcinoma", expr_carc, ecotypes_df, n_bootstraps=30
    )

    # Synthetic Gaussian independent-gene calibration control (same gene universe, n=1329)
    rng_null = np.random.default_rng(2026)
    null_mat = rng_null.standard_normal(size=(expr_all.shape[0], expr_all.shape[1]))
    expr_null = pd.DataFrame(null_mat, index=expr_all.index, columns=expr_all.columns)
    sig_null, ce_null, assign_null = evaluate_cohort(
        "Calibration_GaussianNull_1329", expr_null, ecotypes_df, n_bootstraps=30
    )

    # Merge with published Table S3D & S4A + Ecotype mapping
    s3d, s4a = load_table_s3d_s4a()
    merged = (
        sig_1329.merge(
            sig_carc[["ID", "Z", "Significant_Z_gt_1_65", "n_samples_assigned"]].rename(
                columns={
                    "Z": "Z_PureCarcinoma",
                    "Significant_Z_gt_1_65": "Sig_PureCarcinoma",
                    "n_samples_assigned": "n_assigned_PureCarcinoma",
                }
            ),
            on="ID",
            how="left",
        )
        .merge(
            sig_null[["ID", "Z", "Significant_Z_gt_1_65"]].rename(
                columns={"Z": "Z_GaussianNull", "Significant_Z_gt_1_65": "Sig_GaussianNull"}
            ),
            on="ID",
            how="left",
        )
        .merge(ecotypes_df[["ID", "Ecotype"]], on="ID", how="left")
        .merge(s3d, on="ID", how="left")
        .merge(s4a, on="ID", how="left")
    )
    merged["Ecotype"] = merged["Ecotype"].fillna("Unassigned_CE")

    # Save tables
    merged.to_csv(OUT_DIR / "v1_ecotyper_recovery_significance_depmap.tsv", sep="\t", index=False)
    ce_all = pd.concat([ce_1329, ce_carc, ce_null], ignore_index=True)
    ce_all.to_csv(OUT_DIR / "v1_ecotyper_ecotype_summary_depmap.tsv", sep="\t", index=False)

    # Print key diagnostic tables
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.max_rows", 100)
    print("\nEcotype scores across cohorts")
    print(ce_all.to_string(index=False))

    print("\nRecovery statistics for the 69 carcinoma states")
    cols = [
        "ID",
        "Ecotype",
        "n_state_markers",
        "Z",
        "Z_PureCarcinoma",
        "Z_GaussianNull",
        "Published_scRNA_MetaZ",
        "OS_Z",
        "Annotation",
    ]
    print(merged.sort_values("Z", ascending=False)[cols].round(2).to_string(index=False))
    print(f"\nTotal runtime: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
