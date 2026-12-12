"""Test cis DNA copy-number dosage correlations of Carcinoma EcoTyper states
across matched DepMap 24Q4 expression and gene-level copy-number profiles.
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, mannwhitneyu

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

DATA = ROOT / "data"
DEPMAP = DATA / "depmap_24q4"
ECO_CARC = DATA / "signatures" / "ecotyper_all12"
W_CARC = DATA / "ecotyper_official" / "W_matrices"
OUT_DIR = ROOT / "results" / "verifications"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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

CE7_AMPLICON_BANDS = {
    "7q21",
    "13q34",
    "12q13",
    "12q14",
    "12q15",
    "5q31",
    "8p11",
    "8p23",
    "17q23",
    "3q26",
    "11q13",
}


def clean_depmap_matrix(csv_path: Path, model_ids: pd.Index, genes_needed: set = None):
    """Read only needed columns from large DepMap CSV cleanly and fast"""
    hdr_df = pd.read_csv(csv_path, nrows=0)
    cols = list(hdr_df.columns)
    id_col = cols[0]
    if genes_needed is not None:
        use_cols = [id_col]
        for col in cols[1:]:
            g = col.split(" (")[0].strip().strip('"')
            if g in genes_needed:
                use_cols.append(col)
        df = pd.read_csv(csv_path, usecols=use_cols, index_col=0)
    else:
        df = pd.read_csv(csv_path, index_col=0)
    keep = df.index.intersection(model_ids)
    df = df.loc[keep].T
    df.index = df.index.str.extract(r"^(.*) \(\d+\)$", expand=False)
    df = df.groupby(level=0, sort=False).mean()
    return df


def residualize(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """OLS residual of y after projecting out columns of X (+ intercept)."""
    X_aug = np.column_stack([np.ones(len(y)), X])
    beta, _, _, _ = np.linalg.lstsq(X_aug, y, rcond=None)
    return y - X_aug @ beta


def scale_rows_r(mat):
    means = mat.mean(axis=1, keepdims=True)
    stds = mat.std(axis=1, ddof=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (mat - means) / stds
    z[~np.isfinite(z)] = 0.0
    return z


def nmf_predict_fast(W_df, expr_df):
    genes = [r[:-5] for r in W_df.index if r.endswith("__pos")]
    sub = expr_df.reindex(genes).fillna(0.0).to_numpy(dtype=np.float64)
    z = scale_rows_r(sub)
    V_full = np.vstack([np.maximum(z, 0.0), np.maximum(-z, 0.0)])
    w_order = [g + "__pos" for g in genes] + [g + "__neg" for g in genes]
    W_full = W_df.reindex(w_order).fillna(0.0).to_numpy(dtype=np.float64)
    keep = V_full.var(axis=1, ddof=1) > 0
    V, W = V_full[keep], W_full[keep]
    eps = np.finfo(np.float64).eps
    rng = np.random.default_rng(42)
    H = rng.uniform(0.1, 1.0, size=(W.shape[1], V.shape[1]))
    W_col = W.sum(axis=0, keepdims=True).T + eps
    WT = W.T
    for it in range(1, 601):
        H_new = H * ((WT @ (V / np.maximum(W @ H, eps))) / W_col)
        if it % 10 == 0:
            H_new = np.maximum(H_new, eps)
            if np.max(np.abs(H_new - H)) / (np.max(H) + eps) < 1e-6:
                H = H_new
                break
        H = H_new
    H /= H.sum(axis=0, keepdims=True) + eps
    return pd.DataFrame(H, index=W_df.columns, columns=expr_df.columns)


def main():
    t0 = time.time()
    models = pd.read_csv(DEPMAP / "Model.csv", index_col="ModelID")
    expr_ids = pd.read_csv(
        DEPMAP / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", usecols=[0], index_col=0
    ).index
    info = models.loc[
        models.index.intersection(expr_ids),
        ["CellLineName", "ModelType", "OncotreeLineage", "OncotreePrimaryDisease"],
    ].copy()
    excl = (
        info.ModelType.ne("Cell Line")
        | info.OncotreeLineage.isin(["Lymphoid", "Myeloid", "B lymphoblast", "Fibroblast"])
        | info.OncotreePrimaryDisease.eq("Non-Cancerous")
        | info.OncotreeLineage.isna()
        | info.OncotreePrimaryDisease.isna()
    )
    info = info[~excl].copy()
    carc_ids = info.index[~info["OncotreeLineage"].isin(NON_CARCINOMA_LINEAGES)]

    # Load all 69 EcoTyper Carcinoma states + gene cytobands from V2
    ecotypes = pd.read_table(ECO_CARC / "ecotypes.txt")
    eco_map = ecotypes.set_index("ID")["Ecotype"].to_dict()
    cyto_df = pd.read_table(OUT_DIR / "v2_ecotyper_69states_gene_cytobands.tsv")
    gene_band = (
        cyto_df.dropna(subset=["band"]).drop_duplicates("Gene").set_index("Gene")["band"].to_dict()
    )

    # Collect all genes across W_matrices & gene_info + canonical oncogene amplicon anchors
    state_genes = {}
    all_needed = {
        "CDK4",
        "MDM2",
        "CDK6",
        "CUL4A",
        "TFDP1",
        "PAK1",
        "RSF1",
        "CCND1",
        "PIK3CA",
        "DCUN1D1",
        "RPS6KB1",
        "PPM1D",
        "MYC",
        "EGFR",
    }
    for f in sorted(ECO_CARC.glob("*__gene_info.txt")):
        ct = f.name.split("__")[0]
        df = pd.read_table(f)
        for st, grp in df.groupby("State"):
            gs = sorted(set(grp["Gene"].astype(str)))
            state_genes[f"{ct}_{st}"] = gs
            all_needed.update(gs)
    for wf in sorted(W_CARC.glob("*__W.txt")):
        W = pd.read_table(wf, index_col=0)
        all_needed.update(r[:-5] for r in W.index if r.endswith("__pos"))

    print(
        f"Loading DepMap 24Q4 Expression + Relative Log2 CN + Absolute CN for {len(all_needed)} needed genes...",
        flush=True,
    )
    expr = clean_depmap_matrix(
        DEPMAP / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", info.index, all_needed
    )
    cn_rel = clean_depmap_matrix(DEPMAP / "OmicsCNGene.csv", info.index, all_needed)
    cn_abs = clean_depmap_matrix(DEPMAP / "OmicsAbsoluteCNGene.csv", info.index, all_needed)

    common_rel = expr.columns.intersection(cn_rel.columns)
    common_abs = expr.columns.intersection(cn_abs.columns)
    common_carc = common_rel.intersection(carc_ids)
    print(
        f"Matched DepMap lines: Expr∩RelCN = {len(common_rel)} (strict pure carcinoma = {len(common_carc)}), Expr∩AbsCN = {len(common_abs)} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    expr_m = expr[common_rel]
    cn_m = cn_rel[common_rel]
    cn_a = cn_abs[common_abs]
    expr_a = expr[common_abs]

    # Compute genome-wide CN instability proxy per cell line (SD of relative CN across all loaded genes)
    global_cn_sd = cn_m.std(axis=0).to_numpy(dtype=float)

    # Compute official EcoTyper NMF H abundances on matched lines
    H_parts = []
    for wf in sorted(W_CARC.glob("*__W.txt")):
        ct = wf.name.split("__")[0]
        mp = pd.read_table(next(W_CARC.glob(f"{ct}__k*__mapping_to_initial_states.txt")))
        W_df = pd.read_table(wf, index_col=0)
        H_i = nmf_predict_fast(W_df, expr_m)
        H_f = H_i.loc[mp["InitialState"].tolist()].copy()
        H_f.index = [f"{ct}_{s}" for s in mp["State"].tolist()]
        H_parts.append(H_f)
    H_all = pd.concat(H_parts, axis=0)

    # all 69 states: Direct RNA <-> DNA Copy Number Dosage & NMF H <-> DNA CN

    st_rows = []
    gene_dosage_rows = []
    for sid, glist in sorted(state_genes.items()):
        ce = eco_map.get(sid, "Unassigned_CE")
        hits = [g for g in glist if g in expr_m.index and g in cn_m.index]
        if len(hits) < 3:
            continue
        # Gene-by-gene cis RNA-CN correlation across matched cell lines
        g_rhos = []
        g_abs_rhos = []
        for g in hits:
            ev = expr_m.loc[g].to_numpy(dtype=float)
            cv = cn_m.loc[g].to_numpy(dtype=float)
            ok = np.isfinite(ev) & np.isfinite(cv)
            r_g = spearmanr(ev[ok], cv[ok]).statistic if ok.sum() > 20 else np.nan
            g_rhos.append(r_g)
            r_abs = np.nan
            if g in cn_a.index:
                eva = expr_a.loc[g].to_numpy(dtype=float)
                cva = cn_a.loc[g].to_numpy(dtype=float)
                oka = np.isfinite(eva) & np.isfinite(cva)
                if oka.sum() > 20:
                    r_abs = spearmanr(eva[oka], cva[oka]).statistic
                    g_abs_rhos.append(r_abs)
            if ce == "CE7" or (ce == "CE8" and gene_band.get(g) == "7q21"):
                gene_dosage_rows.append(
                    dict(
                        State=sid,
                        Ecotype=ce,
                        Gene=g,
                        Band=gene_band.get(g, ""),
                        In_CE7_Amplicons=gene_band.get(g, "") in CE7_AMPLICON_BANDS,
                        cis_rho_RNA_vs_RelCN=round(float(r_g), 3) if np.isfinite(r_g) else np.nan,
                        cis_rho_RNA_vs_AbsCN=round(float(r_abs), 3)
                        if np.isfinite(r_abs)
                        else np.nan,
                        mean_log2TPM=round(float(np.nanmean(ev)), 2),
                    )
                )

        # State-level RNA score vs State-level mean DNA CN (Relative & Absolute)
        rna_sc = expr_m.loc[hits].mean(axis=0).to_numpy(dtype=float)
        cn_sc = cn_m.loc[hits].mean(axis=0).to_numpy(dtype=float)
        ok_s = np.isfinite(rna_sc) & np.isfinite(cn_sc)
        rho_rna_cn = spearmanr(rna_sc[ok_s], cn_sc[ok_s]).statistic
        r_rna_cn, p_rna_cn = pearsonr(rna_sc[ok_s], cn_sc[ok_s])

        # Pure carcinoma subset
        c_idx = expr_m.columns.isin(common_carc)
        ok_c = ok_s & c_idx
        rho_carc_cn = spearmanr(rna_sc[ok_c], cn_sc[ok_c]).statistic

        # Official EcoTyper NMF H abundance vs State DNA CN
        h_vec = H_all.loc[sid].to_numpy(dtype=float)
        ok_h = np.isfinite(h_vec) & np.isfinite(cn_sc)
        rho_H_cn = spearmanr(h_vec[ok_h], cn_sc[ok_h]).statistic
        r_H_cn, p_H_cn = pearsonr(h_vec[ok_h], cn_sc[ok_h])
        rho_H_carc_cn = spearmanr(h_vec[ok_h & c_idx], cn_sc[ok_h & c_idx]).statistic

        # Absolute CN check
        hits_a = [g for g in hits if g in cn_a.index]
        rho_H_abscn = np.nan
        if len(hits_a) >= 3:
            cna_sc = cn_a.loc[hits_a].mean(axis=0).to_numpy(dtype=float)
            ha_vec = H_all.loc[sid, common_abs].to_numpy(dtype=float)
            oka = np.isfinite(cna_sc) & np.isfinite(ha_vec)
            if oka.sum() > 20:
                rho_H_abscn = spearmanr(ha_vec[oka], cna_sc[oka]).statistic

        # Correlation with global CN instability
        rho_H_instab = spearmanr(h_vec, global_cn_sd).statistic

        st_rows.append(
            dict(
                ID=sid,
                Ecotype=ce,
                n_genes_matched=len(hits),
                med_gene_cis_RNA_CN_rho=round(float(np.nanmedian(g_rhos)), 3),
                pct_genes_cis_rho_gt_0_4=round(100.0 * np.nanmean(np.array(g_rhos) > 0.4), 1),
                state_RNA_vs_RelCN_rho=round(float(rho_rna_cn), 3),
                state_RNA_vs_RelCN_R2=round(float(r_rna_cn**2), 3),
                state_RNA_vs_RelCN_carcinoma_rho=round(float(rho_carc_cn), 3),
                official_NMF_H_vs_RelCN_rho=round(float(rho_H_cn), 3),
                official_NMF_H_vs_RelCN_p=float(p_H_cn),
                official_NMF_H_vs_RelCN_carcinoma_rho=round(float(rho_H_carc_cn), 3),
                official_NMF_H_vs_AbsCN_rho=round(float(rho_H_abscn), 3)
                if np.isfinite(rho_H_abscn)
                else np.nan,
                official_NMF_H_vs_GlobalCN_SD_rho=round(float(rho_H_instab), 3),
            )
        )

    df_st = pd.DataFrame(st_rows).sort_values("med_gene_cis_RNA_CN_rho", ascending=False)
    df_st.to_csv(OUT_DIR / "v5_depmap_all69states_dna_cn_causality.tsv", sep="\t", index=False)
    df_gd = pd.DataFrame(gene_dosage_rows).sort_values("cis_rho_RNA_vs_RelCN", ascending=False)
    df_gd.to_csv(OUT_DIR / "v5_ce7_gene_level_dna_cn_dosage.tsv", sep="\t", index=False)

    # CE7 specific focal amplicon DNA CN causality matrix & partial correlations

    ce7_states = ["CD4.T.cells_S06", "Fibroblasts_S04", "Monocytes.and.Macrophages_S08", "PCs_S06"]
    # Build focal locus DNA CN matrix from canonical amplicon loci in CE7
    locus_genes = {
        "CN_7q21_CDK6": [
            "CDK6",
            "KRIT1",
            "ANKIB1",
            "VPS50",
            "RBM48",
            "PEX1",
            "GATAD1",
            "FAM133B",
            "LMTK2",
            "BAIAP2L1",
        ],
        "CN_13q34_CUL4A": ["CUL4A", "TFDP1", "PCID2", "LAMP1", "ING1", "TMCO3"],
        "CN_12q14_15_CDK4": [
            "CDK4",
            "OS9",
            "METTL1",
            "TSPAN31",
            "MARCH9",
            "YEATS4",
            "FRS2",
            "RAB3IP",
            "MDM2",
        ],
        "CN_5q31": ["ANKHD1", "HARS2", "KDM3B", "MATR3", "PAIP2", "TAF7", "YIPF5", "ZMAT2"],
        "CN_8p11_KAT6A": ["KAT6A", "AP3M2", "GPAT4", "POLB"],
        "CN_17q23_RPS6KB1": ["RPS6KB1", "PPM1D", "TUBD1", "USP32"],
        "CN_3q26_PIK3CA": ["PIK3CA", "DCUN1D1", "USP13"],
        "CN_11q13_14_PAK1_RSF1": ["PAK1", "RSF1", "CCND1"],
    }
    cn_loci = pd.DataFrame(index=common_rel)
    for lname, gl in locus_genes.items():
        hh = [g for g in gl if g in cn_m.index]
        cn_loci[lname] = cn_m.loc[hh].mean(axis=0)
    cn_loci["Global_CN_SD"] = global_cn_sd

    ce7_cn_rows = []
    for st in ce7_states:
        hv = H_all.loc[st].to_numpy(dtype=float)
        # Joint OLS R^2 of official NMF H explained solely by DNA Copy Number of CE7 loci
        X_cn = cn_loci.to_numpy(dtype=float)
        ok = np.isfinite(hv) & np.all(np.isfinite(X_cn), axis=1)
        res = residualize(hv[ok], X_cn[ok])
        r2_loci = 1.0 - np.var(res) / np.var(hv[ok])
        # Also test RNA score explained by all state genes' own DNA CN mean + focal loci
        rec = dict(State=st, OLS_R2_H_by_8_Amplicon_DNA_CN=round(float(r2_loci), 3))
        for lname in locus_genes:
            r_l = spearmanr(hv[ok], cn_loci[lname].to_numpy()[ok]).statistic
            rec[f"rho_{lname}"] = round(float(r_l), 3)
        ce7_cn_rows.append(rec)
    df_ce7_cn = pd.DataFrame(ce7_cn_rows)
    df_ce7_cn.to_csv(OUT_DIR / "v5_ce7_focal_amplicon_dna_cn_matrix.tsv", sep="\t", index=False)

    # Partial correlation among the 4 CE7 states before vs after removing DNA CN
    X_all_ce7_cn = cn_loci.to_numpy(dtype=float)
    ok_all = np.all(np.isfinite(X_all_ce7_cn), axis=1)
    pair_rows = []
    for i in range(len(ce7_states)):
        for j in range(i + 1, len(ce7_states)):
            s1, s2 = ce7_states[i], ce7_states[j]
            h1, h2 = H_all.loc[s1].to_numpy()[ok_all], H_all.loc[s2].to_numpy()[ok_all]
            r_raw = spearmanr(h1, h2).statistic
            h1_res = residualize(h1, X_all_ce7_cn[ok_all])
            h2_res = residualize(h2, X_all_ce7_cn[ok_all])
            r_adj = spearmanr(h1_res, h2_res).statistic
            # Also for raw RNA state scores
            g1 = [g for g in state_genes[s1] if g in expr_m.index and g in cn_m.index]
            g2 = [g for g in state_genes[s2] if g in expr_m.index and g in cn_m.index]
            sc1 = expr_m.loc[g1].mean(axis=0).to_numpy()[ok_all]
            sc2 = expr_m.loc[g2].mean(axis=0).to_numpy()[ok_all]
            c1 = cn_m.loc[g1].mean(axis=0).to_numpy()[ok_all]
            c2 = cn_m.loc[g2].mean(axis=0).to_numpy()[ok_all]
            r_rna_raw = spearmanr(sc1, sc2).statistic
            r_rna_adj = spearmanr(
                residualize(sc1, np.column_stack([c1, c2, X_all_ce7_cn[ok_all]])),
                residualize(sc2, np.column_stack([c1, c2, X_all_ce7_cn[ok_all]])),
            ).statistic
            pair_rows.append(
                dict(
                    State1=s1,
                    State2=s2,
                    NMF_H_raw_rho=round(float(r_raw), 3),
                    NMF_H_after_DNA_CN_adj_rho=round(float(r_adj), 3),
                    RNA_score_raw_rho=round(float(r_rna_raw), 3),
                    RNA_score_after_DNA_CN_adj_rho=round(float(r_rna_adj), 3),
                )
            )
    df_pairs = pd.DataFrame(pair_rows)
    df_pairs.to_csv(OUT_DIR / "v5_ce7_partial_corr_after_dna_cn.tsv", sep="\t", index=False)

    # Compare CE7 vs all other 65 states on median gene cis RNA-CN dosage
    ce7_meds = df_st.loc[df_st["Ecotype"] == "CE7", "med_gene_cis_RNA_CN_rho"]
    oth_meds = df_st.loc[df_st["Ecotype"] != "CE7", "med_gene_cis_RNA_CN_rho"]
    _, p_mwu = mannwhitneyu(ce7_meds, oth_meds, alternative="greater")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_rows", 80)

    print("\nTwenty states with the largest cis correlations")
    print(df_st.head(20).to_string(index=False))
    print(
        f"\nCE7 (4 states) median gene cis RNA<->DNA-CN rho = {ce7_meds.median():.3f} (range {ce7_meds.min():.3f}-{ce7_meds.max():.3f}) vs other 65 states = {oth_meds.median():.3f} (Mann-Whitney P = {p_mwu:.2e})!"
    )

    print("\nCis correlations by ecotype")
    ec_agg = (
        df_st.groupby("Ecotype", as_index=False)[
            [
                "med_gene_cis_RNA_CN_rho",
                "pct_genes_cis_rho_gt_0_4",
                "state_RNA_vs_RelCN_rho",
                "official_NMF_H_vs_RelCN_rho",
                "official_NMF_H_vs_AbsCN_rho",
            ]
        ]
        .median()
        .sort_values("med_gene_cis_RNA_CN_rho", ascending=False)
    )
    print(ec_agg.round(3).to_string(index=False))

    print("\nCE7 states and eight focal amplicons")
    print(df_ce7_cn.to_string(index=False))

    print("\nPairwise CE7 correlations before and after adjustment")
    print(df_pairs.to_string(index=False))

    print("\nTwenty-five CE7 genes with the largest cis correlations")
    print(df_gd.head(25).to_string(index=False))
    print(f"\nTotal runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
