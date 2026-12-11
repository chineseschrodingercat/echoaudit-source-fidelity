"""Build official Supplementary Tables S15n and S15o:
  - S15n: Design-class labels, verified primary-source Methods provenance, and failure counts
          across all 22 catalog libraries (460 lineage-specific signatures) and 13 held-out
          2020-2026 studies (124 lineage-specific signatures, split into 14 design-homogeneous panels).
  - S15o: Pooled failure rates and exact 95% Wilson confidence intervals by discovery data type,
          a-priori design class, catalog positive-control tag, cross-tumor variance, and held-out studies.

Every count is computed programmatically from S6, S15a, and S12b in manuscript_NM/tables/.
"""
from __future__ import annotations

import math
from pathlib import Path
import pandas as pd

import os
ROOT = Path(os.environ.get("ECHOAUDIT_ROOT") or Path(__file__).resolve().parents[2])
NM_DIR = (ROOT / "manuscript_NM") if (ROOT / "manuscript_NM").exists() else (ROOT / "manuscript")
T = NM_DIR / "tables"

NEG_LIBS_CATALOG = {
    "Bagaev_29_Fges",
    "Kieffer_CD2020_CAF7",
    "Kotlov_LymphomaMap_27",
    "Danaher_2017_14",
    "Rooney_2015",
    "Salcher_TableS5_Controls",
}

BULK_LIBS_CATALOG = {
    "Bagaev_29_Fges",
    "Kotlov_LymphomaMap_27",
    "Danaher_2017_14",
    "Rooney_2015",
    "Published_Clinical_Benchmarks",
    "Clinical_ICB_IOBR",
    "Bindea_2013_26",
    "EcoTyper_69_States",
    "xCell_2017_64",
    "Charoentong_2017_28",
    "EcoTyper_Sarcoma_23",
    "EcoTyper_Lymphoma_44",
}

PROVENANCE_CATALOG = {
    "Bagaev_29_Fges": (
        "Bagaev et al., Cancer Cell 39, 845-865 (2021), STAR Methods ('Functional Gene Expression Signatures'): "
        "29 manually curated bulk TME signatures refined against sorted immune, stromal, and malignant populations "
        "to exclude cross-compartment genes prior to ssGSEA scoring (14 lineage-specific evaluated; 15 multi-compartment exempt)."
    ),
    "Kieffer_CD2020_CAF7": (
        "Kieffer et al., Cancer Discov. 10, 1330-1351 (2020), p. 1334 & Methods p. 1346 (Supplementary Data S2): "
        "explicitly excluded every gene expressed (>1 in >10% of tumor cells) in melanoma, NSCLC, or HNSCC scRNA-seq "
        "cancer cells to ensure CAF-S1 cluster signatures remain specific in bulk RNA-seq."
    ),
    "Kotlov_LymphomaMap_27": (
        "Kotlov et al., Cancer Discov. 11, 1468-1489 (2021), Methods ('Functional Gene Expression Signatures'): "
        "bulk-curated lymphoma microenvironment FGES filtered against malignant B-cell and non-target compartments "
        "for bulk ssGSEA deconvolution (16 lineage-specific evaluated; 11 multi-compartment exempt)."
    ),
    "Danaher_2017_14": (
        "Danaher et al., J. Immunother. Cancer 5, 18 (2017), Methods: pan-TCGA (n=9,986) co-expression and similarity-matrix "
        "filtering discarding candidate leukocyte markers with background expression in tumor or non-target cells (60 genes, 14 populations)."
    ),
    "Rooney_2015": (
        "Rooney et al., Cell 160, 48-61 (2015), Experimental Procedures ('Immune Cell Type Gene Signatures'): "
        "FANTOM5/DMAP markers filtered to require >=2-fold higher expression in the target immune population than in all "
        "other cell types and parenchymal/tumor cells, plus the 2-gene GZMA/PRF1 cytolytic index."
    ),
    "Salcher_TableS5_Controls": (
        "Salcher et al., Cancer Cell 40, 1503-1520 (2022), Table S5 & official script 94d_cell_type_signatures.py: "
        "cross-validated patient pseudobulk grid search across all major NSCLC compartments optimizing minimum fold change "
        "(min_fc), second-highest compartment fold change (min_sfc), and AUROC (up to 0.97) specifically for bulk scoring."
    ),
    "Swarbrick_scSubtype_4": (
        "Wu et al., Nat. Genet. 53, 1334-1347 (2021): within-malignant breast cancer scSubtype markers (Basal, Her2E, LumA, LumB); "
        "not negatively selected against non-epithelial compartments (passes mean ownership because epithelium is dominant, fails variance 4/4)."
    ),
    "Ma_PCTAM_7": (
        "Ma, Black & Qian, Trends Immunol. 43, 546-563 (2022): literature-curated pan-cancer TAM subset marker sets synthesized "
        "from within-myeloid scRNA-seq studies without formal pan-TME/malignant negative filtering."
    ),
    "Published_Clinical_Benchmarks": (
        "Curated clinical oncology/ICB bulk biomarker panels (e.g., IMmotion150 Teff/Angio/Myeloid, Ayers 18-gene GEP, Pan-F-TBRS, "
        "ISG.RS, Mariathasan et al. 2018); derived primarily from clinical response or pathway associations without uniform pan-TME negative selection."
    ),
    "Zheng_Science2021_T40": (
        "Zheng et al., Science 374, abe6474 (2021): within-T-cell pan-cancer scRNA-seq cluster markers without negative filtering against "
        "malignant or non-T microenvironment compartments."
    ),
    "Clinical_ICB_IOBR": (
        "IOBR-curated clinical immunotherapy signatures (Mariathasan et al. 2018; Ayers et al. 2017; Benguigui et al. 2024): "
        "bulk response or myeloid/neutrophil signatures not uniformly negatively selected against pan-cancer malignant expression."
    ),
    "Cheng_Cell2021_Myeloid15": (
        "Cheng et al., Cell 184, 792-809 (2021): within-myeloid pan-cancer scRNA-seq subcluster top-100 markers without pan-TME/malignant negative filtering."
    ),
    "Bindea_2013_26": (
        "Bindea et al., Immunity 39, 782-795 (2013): purified immune-cell microarray signatures derived by comparing immune subsets "
        "without negative selection against solid-tumor malignant cells."
    ),
    "EcoTyper_69_States": (
        "Luca et al., Cell 184, 5482-5496 (2021), Table S4A: CIBERSORTx HiRes bulk-imputed cell-type profiles factored via KL-NMF "
        "within each imputed cell type without post-imputation pan-TME/malignant negative filtering."
    ),
    "xCell_2017_64": (
        "Aran, Hu & Butte, Genome Biol. 18, 220 (2017): 64 purified-cell reference gene sets compiled from FANTOM5/Blueprint/ENCODE/IRIS/Novershtern "
        "with post-hoc spillover matrix K rather than tumor-compartment negative selection."
    ),
    "Charoentong_2017_28": (
        "Charoentong et al., Cell Rep. 18, 248-262 (2017): 28 immune-subset signatures aggregated from purified immune profiles without "
        "malignant/stromal negative selection."
    ),
    "EcoTyper_Sarcoma_23": (
        "Subramanian et al., Nat. Cancer 5, 642-658 (2024): bulk-imputed CIBERSORTx HiRes KL-NMF sarcoma cell states without "
        "pan-TME/malignant negative filtering."
    ),
    "Goveia_CC2020_EC10": (
        "Goveia et al., Cancer Cell 37, 21-36 (2020): within-endothelial NSCLC scRNA-seq subcluster top-50 markers without pan-TME/malignant negative filtering."
    ),
    "EcoTyper_Lymphoma_44": (
        "Steen et al., Cancer Cell 39, 1422-1437 (2021): bulk-imputed CIBERSORTx HiRes KL-NMF lymphoma cell states without "
        "pan-TME/malignant negative filtering."
    ),
    "PanCancer_Neutrophil_Atlases": (
        "Wu et al., Cell 187, 1422-1439 (2024); Gungabeesoon et al., Cell 186, 1448-1464 (2023); Veglia et al., J. Exp. Med. 218, e20201803 (2021): "
        "within-neutrophil scRNA-seq state markers without negative filtering against abundant tumor/myeloid compartments."
    ),
    "Tang_Cell2023_NK14": (
        "Tang et al., Cell 186, 4235-4251 (2023): within-NK pan-cancer scRNA-seq subcluster top-50 markers without pan-TME/malignant negative filtering."
    ),
    "Yang_Cell2024_B20": (
        "Yang et al., Cell 187, 4790-4811 (2024): within-B-cell pan-cancer scRNA-seq subcluster top-50 markers without pan-TME/malignant negative filtering."
    ),
}

HELDOUT_NEG_PANELS = {
    "Caronni_Nature2023 (author-filtered)",
    "Dominguez_CancerDiscov2020",
    "NalioRamos_Cell2022",
    "Bill_Science2023 (Table S2 dominant bulk markers)",
}

PROVENANCE_HELDOUT = {
    "Caronni_Nature2023 (author-filtered)": (
        "Caronni et al., Nature 623, 415-422 (2023), p. 2 & Table S1 ('TAM Markers_MNP specific_HR'): "
        "explicitly selected scRNA-seq TAM markers and 'filtered out non-MNP-specific transcripts' prior to TCGA bulk scoring."
    ),
    "Dominguez_CancerDiscov2020": (
        "Dominguez et al., Cancer Discov. 10, 232-253 (2020), p. 243-244 & Fig. 6B/S6A: "
        "11-gene LRRC15+ TGFb-CAF bulk signature requiring expression in <10% of all other cell types across the complete PDAC "
        "scRNA-seq atlas and verified low/absent expression in tumor cells."
    ),
    "NalioRamos_Cell2022": (
        "Nalio Ramos et al., Cell 185, 1189-1207 (2022), p. 1198 & Table S4 ('Gene-signatures'): "
        "compact curated bulk signatures distinguishing macrophage/immune subsets from other leukocyte and non-immune lineages "
        "(explicitly excluding LYVE1 'because of its endothelial expression')."
    ),
    "Bill_Science2023 (Table S2 dominant bulk markers)": (
        "Bill et al., Science 381, 515-524 (2023), Supplementary Methods p. 5 ('Dominant marker genes analysis') & Table S2: "
        "bootstrap FWER p < 0.05 and >=3-fold expression in the target cell type relative to EVERY other cell type across the "
        "entire tumor scRNA-seq dataset (8 lineage panels; 1/8 failed: Mast cells)."
    ),
    "Bill_Science2023 (Tables S5-S6 macrophage polarity)": (
        "Bill et al., Science 381, 515-524 (2023), Tables S5-S6: macrophage-only CXCL9:SPP1 polarity correlates and ligand-receptor "
        "programs derived within macrophages without pan-tissue negative filtering (paired within-study contrast vs Table S2)."
    ),
    "Caronni_Nature2023 (raw scRNA)": (
        "Caronni et al., Nature 623, 415-422 (2023), Table S1 ('scRNAseq_TAMs_Markers'): "
        "unfiltered within-TAM scRNA-seq cluster DEGs prior to non-MNP negative filtering (paired within-study contrast vs MNPfilt)."
    ),
    "Simkin_NatGenet2026": (
        "Simkin et al., Nat. Genet. 58, 2240-2253 (2026), Methods p. 16 & Table S2: whole-tissue Visium NMF and Leiden consensus "
        "metaprograms (top-50 recurrent genes per spatial MP); not explicitly negatively selected against other compartments "
        "(6 broad compartment MPs pass 0/6 because whole-tissue spatial NMF concentrates major lineage-defining factors)."
    ),
    "Zhang_Cell2020": (
        "Zhang et al., Cell 181, 442-459 (2020), Tables S2 & S3B: within-myeloid CRC scRNA-seq top-13 AUC cluster markers and "
        "C1QC vs SPP1 top-30 DEGs without pan-TME/malignant negative selection."
    ),
    "Mulder_Immunity2021": (
        "Mulder et al., Immunity 54, 1883-1900 (2021), Tables S4-S5: within-MNP/MoMac-VERSE scRNA-seq cluster signatures "
        "(counterfactual bulk test; not negative-selected against tumor/stromal compartments)."
    ),
    "Chu_NatMed2023": (
        "Chu et al., Nat. Med. 29, 1550-1562 (2023), p. 5, p. 9 & Table S12: within-T-cell unique DEGs across T-cell states "
        "(authors note on p. 9 that TSTR genes remain expressed by cancer and non-T cells in bulk RNA-seq)."
    ),
    "Tang_CancerCell2025": (
        "Tang et al., Cancer Cell 43, 1025-1044 (2025), Table S5: curated/scRNA Stereo-seq & bulk GSVA gene sets without "
        "pan-TME/malignant negative selection."
    ),
    "Xue_Nature2022": (
        "Xue et al., Nature 612, 141-147 (2022), Table 3e: within-neutrophil liver cancer scRNA-seq top-50 cluster DEGs "
        "without pan-TME/malignant negative selection."
    ),
    "Ma_Science2024": (
        "Ma et al., Science 384, eadj4857 (2024), Supp. Methods p. 3 & Table S2: within-B-cell FindAllMarkers top-40 DEGs "
        "without pan-TME/malignant negative selection."
    ),
    "Ng_Science2024": (
        "Ng et al., Science 383, eadf6493 (2024), Table S3: within-neutrophil T1/T2/T3 DEGs without pan-TME/malignant negative selection."
    ),
}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / den
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return round(p * 100.0, 1), round(max(0.0, c - h) * 100.0, 1), round(min(1.0, c + h) * 100.0, 1)


def main():
    s6 = pd.read_table(T / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv")
    s6 = s6[s6["strict_cell_type"].astype(bool)].copy()
    assert len(s6) == 460

    s15a = pd.read_table(T / "Supplementary_Table_S15a_CrossSample_Variance_Decomposition_46t_100t.tsv")
    c100 = [c for c in s15a["cohort"].unique() if "100" in str(c)][0]
    var100 = s15a[s15a["cohort"] == c100].copy()
    var_fail_map = dict(zip(var100["sig_id"], var100["withinCancer_Var_fail"].astype(bool)))
    s6["var_fail_100t"] = s6["sig_id"].map(var_fail_map)
    assert s6["var_fail_100t"].notna().all()

    s12b = pd.read_table(T / "Supplementary_Table_S12b_HeldOut_140Sigs_Frozen_GradeCard.tsv")
    s12b = s12b[s12b["strict_cell_type"].astype(bool)].copy()
    assert len(s12b) == 124

    def heldout_panel(row) -> str:
        sid = row["sig_id"]
        p = row["paper_label"]
        if sid.startswith("CaronniNat2023::MNPfilt_"):
            return "Caronni_Nature2023 (author-filtered)"
        if sid.startswith("CaronniNat2023::scRaw_"):
            return "Caronni_Nature2023 (raw scRNA)"
        if sid.startswith("BillSci2023::S2_BulkDom_"):
            return "Bill_Science2023 (Table S2 dominant bulk markers)"
        if p == "Bill_Science2023":
            return "Bill_Science2023 (Tables S5-S6 macrophage polarity)"
        return p

    s12b["panel"] = s12b.apply(heldout_panel, axis=1)

    # ---- Build S15n ----
    rows_n = []
    for lib, grp in s6.groupby("library", sort=False):
        n_s = len(grp)
        n_f = int(grp["cross_lineage_dominated_in_46t"].astype(bool).sum())
        n_v = int(grp["var_fail_100t"].sum())
        dc = "negatively_selected" if lib in NEG_LIBS_CATALOG else "unscreened"
        dd = "bulk_designed" if lib in BULK_LIBS_CATALOG else "single_cell_atlas"
        pctags = sorted({t for t in grp["fairness_tag"].dropna().unique() if str(t).startswith("PositiveControl_")})
        rows_n.append({
            "scope": "catalog_22_libraries",
            "library_or_study": lib,
            "design_class": dc,
            "discovery_data": dd,
            "catalog_positive_control_tag": ";".join(pctags),
            "n_signatures": n_s,
            "n_fail_mean_ownership": n_f,
            "fail_pct": round(100.0 * n_f / n_s, 1),
            "n_fail_variance_100_tumors": n_v,
            "variance_fail_pct_100_tumors": round(100.0 * n_v / n_s, 1),
            "source_statement_for_design_class": PROVENANCE_CATALOG[lib],
        })

    rows_n.sort(key=lambda r: (0 if r["design_class"] == "negatively_selected" else 1, r["fail_pct"], r["library_or_study"]))

    rows_h = []
    for panel, grp in s12b.groupby("panel", sort=False):
        n_s = len(grp)
        n_f = int(grp["cross_lineage_dominated"].astype(bool).sum())
        dc = "negatively_selected" if panel in HELDOUT_NEG_PANELS else "unscreened"
        rows_h.append({
            "scope": "heldout_13_studies",
            "library_or_study": panel,
            "design_class": dc,
            "discovery_data": "",
            "catalog_positive_control_tag": "",
            "n_signatures": n_s,
            "n_fail_mean_ownership": n_f,
            "fail_pct": round(100.0 * n_f / n_s, 1),
            "n_fail_variance_100_tumors": "",
            "variance_fail_pct_100_tumors": "",
            "source_statement_for_design_class": PROVENANCE_HELDOUT[panel],
        })
    rows_h.sort(key=lambda r: (0 if r["design_class"] == "negatively_selected" else 1, r["fail_pct"], r["library_or_study"]))

    df_n = pd.DataFrame(rows_n + rows_h)
    out_n = T / "Supplementary_Table_S15n_DesignClass_Labels_and_Provenance_22Libs_13Studies.tsv"
    df_n.to_csv(out_n, sep="\t", index=False)

    # ---- Build S15o ----
    def add_pool(rows, scope, grouping, group, k, n):
        pct, lo, hi = wilson_ci(k, n)
        rows.append({
            "scope": scope, "grouping": grouping, "group": group,
            "n_fail": k, "n_signatures": n, "fail_pct": pct,
            "wilson95_low": lo, "wilson95_high": hi,
        })

    rows_o = []
    s6_fail = s6["cross_lineage_dominated_in_46t"].astype(bool)
    s6_neg = s6["library"].isin(NEG_LIBS_CATALOG)
    s6_bulk = s6["library"].isin(BULK_LIBS_CATALOG)
    s6_pc = s6["fairness_tag"].astype(str).str.startswith("PositiveControl_")

    add_pool(rows_o, "catalog", "all", "all 460", int(s6_fail.sum()), len(s6))
    add_pool(rows_o, "catalog", "discovery_data", "bulk_designed", int(s6_fail[s6_bulk].sum()), int(s6_bulk.sum()))
    add_pool(rows_o, "catalog", "discovery_data", "single_cell_atlas", int(s6_fail[~s6_bulk].sum()), int((~s6_bulk).sum()))
    add_pool(rows_o, "catalog", "design_class (6 libraries)", "negatively_selected", int(s6_fail[s6_neg].sum()), int(s6_neg.sum()))
    add_pool(rows_o, "catalog", "design_class (6 libraries)", "unscreened", int(s6_fail[~s6_neg].sum()), int((~s6_neg).sum()))
    add_pool(rows_o, "catalog", "catalog positive-control tag", "PositiveControl_*", int(s6_fail[s6_pc].sum()), int(s6_pc.sum()))
    add_pool(rows_o, "catalog", "catalog positive-control tag", "other", int(s6_fail[~s6_pc].sum()), int((~s6_pc).sum()))

    s6_vfail = s6["var_fail_100t"].astype(bool)
    add_pool(rows_o, "catalog_variance_100_tumors", "all", "all 460", int(s6_vfail.sum()), len(s6))
    add_pool(rows_o, "catalog_variance_100_tumors", "design_class (6 libraries)", "negatively_selected", int(s6_vfail[s6_neg].sum()), int(s6_neg.sum()))
    add_pool(rows_o, "catalog_variance_100_tumors", "design_class (6 libraries)", "unscreened", int(s6_vfail[~s6_neg].sum()), int((~s6_neg).sum()))

    h_fail = s12b["cross_lineage_dominated"].astype(bool)
    h_neg = s12b["panel"].isin(HELDOUT_NEG_PANELS)
    add_pool(rows_o, "heldout", "all", "all 124", int(h_fail.sum()), len(s12b))
    add_pool(rows_o, "heldout", "design_class (4 Methods-verified panels)", "negatively_selected", int(h_fail[h_neg].sum()), int(h_neg.sum()))
    add_pool(rows_o, "heldout", "design_class (4 Methods-verified panels)", "unscreened", int(h_fail[~h_neg].sum()), int((~h_neg).sum()))

    # Paired within-study controls (Caronni & Bill)
    c_f = s12b[s12b["panel"] == "Caronni_Nature2023 (author-filtered)"]
    c_r = s12b[s12b["panel"] == "Caronni_Nature2023 (raw scRNA)"]
    add_pool(rows_o, "heldout_within_study", "Caronni_Nature2023", "author_filtered_MNP", int(c_f["cross_lineage_dominated"].sum()), len(c_f))
    add_pool(rows_o, "heldout_within_study", "Caronni_Nature2023", "unfiltered_scRNA", int(c_r["cross_lineage_dominated"].sum()), len(c_r))
    b_f = s12b[s12b["panel"] == "Bill_Science2023 (Table S2 dominant bulk markers)"]
    b_r = s12b[s12b["panel"] == "Bill_Science2023 (Tables S5-S6 macrophage polarity)"]
    add_pool(rows_o, "heldout_within_study", "Bill_Science2023", "TableS2_dominant_bulk_3x", int(b_f["cross_lineage_dominated"].sum()), len(b_f))
    add_pool(rows_o, "heldout_within_study", "Bill_Science2023", "TablesS5S6_macrophage_only", int(b_r["cross_lineage_dominated"].sum()), len(b_r))

    df_o = pd.DataFrame(rows_o)
    out_o = T / "Supplementary_Table_S15o_DesignClass_Pooled_Failure_and_WilsonCI.tsv"
    df_o.to_csv(out_o, sep="\t", index=False)

    print(f"Wrote {out_n.name} ({len(df_n)} rows)")
    print(f"Wrote {out_o.name} ({len(df_o)} rows)")
    print("\n--- S15o ---")
    print(df_o.to_string(index=False))


if __name__ == "__main__":
    main()
