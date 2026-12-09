"""Assemble Supplementary Tables S1-S11f into manuscript/tables/ from
analysis outputs under results/.
"""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT
DATA = ROOT / "data"
VER = ROOT / "results/verifications"
EXP = ROOT / "results/expanded_atlas"
AUD = ROOT / "results/echoaudit_benchmark"
V2 = ROOT / "results/v2_remediation"
TAB_DIR = ROOT / "manuscript/tables"


def scrub_df(df: pd.DataFrame) -> pd.DataFrame:
    """Scrub internal identifiers and harmonize nomenclature across all public tables."""
    out = df.copy()
    # Clean column names
    rename_cols = {}
    for c in out.columns:
        nc = (
            str(c)
            .replace("DepMap449", "DepMap453")
            .replace("DepMapTest449", "DepMapTest453")
            .replace("hijacked_in_46t", "cross_lineage_dominated_in_46t")
            .replace("was_hijacked", "was_cross_lineage_dominated")
            .replace("was_hij", "was_cross_lineage_dominated")
            .replace("sc46_hijacked", "sc46_cross_lineage_dominated")
            .replace("hijacked", "cross_lineage_dominated")
        )
        if nc != c:
            rename_cols[c] = nc
    if rename_cols:
        out = out.rename(columns=rename_cols)

    # Clean string cell values
    repl_map = {
        "Paper1Ref::": "PublishedBench::",
        "Paper1_Anchors": "Published_Clinical_Benchmarks",
        "CNS_Neutrophils": "PanCancer_Neutrophil_Atlases",
        "CNS Atlases": "Single-cell subcluster atlases",
        "GRADE_C_CROSS_LINEAGE_HIJACKED": "GRADE_C_CROSS_LINEAGE_DOMINATED",
        "Hijacked by ": "Cross-lineage dominated by ",
        "hijacked": "cross_lineage_dominated",
        "DepMap_449_HeldOutCarcinoma": "DepMap_453_HeldOutCarcinoma",
        "HeldOut449": "HeldOut453",
    }
    for c in out.select_dtypes(include=["object"]).columns:
        s = out[c].astype(str)
        changed = False
        for old, new in repl_map.items():
            if s.str.contains(old, regex=False).any():
                s = s.str.replace(old, new, regex=False)
                changed = True
        if changed:
            # Preserve true NaN strings
            out[c] = s.where(out[c].notna(), np.nan)
    return out


def save_clean(df: pd.DataFrame, filename: str):
    scrub_df(df).to_csv(TAB_DIR / filename, sep="\t", index=False)


def main():
    # Clean out old manuscript/tables files cleanly (already archived)
    if TAB_DIR.exists():
        for f in TAB_DIR.iterdir():
            if f.is_file():
                f.unlink()
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    # S1: Data Manifest + Overview Summary Tables (formerly Tables 1 & 2, moved to Supplement per nm 6-display-item spec)
    save_clean(pd.read_table(DATA / "DATA_MANIFEST.tsv"), "Supplementary_Table_S1_Data_Manifest.tsv")

    t_eco_rows = [
        dict(
            Atlas="Carcinoma EcoTyper (Luca et al., Cell 2021)",
            Training_Modality="CIBERSORTx HiRes bulk imputation (TCGA)",
            Cell_Types_States="12 cell types / 69 published states (CE1-CE10)",
            ZeroTME_DepMap_NonEpi="60/63 (95.2%) pure carcinoma (n=899; 79.1% sample ecotype assignment vs 0.2% Gaussian null); 6/6 native epi",
            ZeroTME_PDX_and_Ablated="Ablated tumors (n=46): 50/63 (79.4%); In-vivo PDX (n=93): 49/63 (77.8%); Real-bulk bladder PDOs (GSE103990, n=34/28 passaged): 29/63 (46.0%) / 27/63 (42.9%)",
            ZeroTME_WithinEcotype_H_rho="CE1: 0.649, CE7: 0.589, CE6: 0.550, CE8: 0.455",
            Genomic_SCNA_Sex_Features="CE7 ranks #1-#4 of 69 in cis DNA-CN (med rho=0.433 vs 0.094, exact perm P=1.16e-6); 7q21 (CD4 S06, 77.7x), 13q34 (Mac S08, 53.6x), 12q14 (PC S06, 95.1x), 5q31 (Fibro S04, 8.3x)",
            Post_EchoAudit_ZeroTME="EchoAudit gated recovery: DepMap 0/21 (0%), PDX 0/21 (0%), real-bulk bladder PDOs 0/21 (0%), strict-LOCO ablated 7/18 (7/63=11.1%; 0/21 on held-out CRC); intact LOCO 15/18 (83.3%), IMvigor210 18-20/21",
        ),
        dict(
            Atlas="Lymphoma EcoTyper (Steen/Luca et al., Cancer Cell 2021)",
            Training_Modality="CIBERSORTx HiRes bulk imputation (DLBCL)",
            Cell_Types_States="13 cell types / 44 states (LE1-LE9)",
            ZeroTME_DepMap_NonEpi="37/39 (94.9%) non-B TME in 108 pure B-cell lines; 42/44 total",
            ZeroTME_PDX_and_Ablated="67/108 (62.0%) pure B-cell lines assigned to ecotypes",
            ZeroTME_WithinEcotype_H_rho="LE4: 0.726 (max 0.849), LE9: 0.695 (max 0.790) in pure B-cell lines",
            Genomic_SCNA_Sex_Features="LE6 4q13 salivary (P=7.3e-8), 1q21 epidermal (P=5.1e-6), chrX CTAs (P=3.0e-6); chrY (DDX3Y/KDM5D/UTY, P=3.1e-4)",
            Post_EchoAudit_ZeroTME="Evaluated in pan-atlas 522-signature EchoAudit audit and purification benchmark",
        ),
        dict(
            Atlas="Sarcoma EcoTyper (Subramanian et al., Nat. Cancer 2024)",
            Training_Modality="CIBERSORTx HiRes bulk imputation (TCGA-SARC)",
            Cell_Types_States="9 cell types / 23 states (E1-E3)",
            ZeroTME_DepMap_NonEpi="16/23 (69.6%) in 131 pure Sarcoma/Bone lines; 17/23 in 1,329 solid",
            ZeroTME_PDX_and_Ablated="85/131 (64.9%) pure Sarcoma/Bone lines assigned to ecotypes",
            ZeroTME_WithinEcotype_H_rho="E3: 0.648 (max 0.840), E2 max 0.846, E1 max 0.795 in Sarcoma/Bone",
            Genomic_SCNA_Sex_Features="Fibro S02 12q14-15 DDLPS CDK4/FRS2/YEATS4 (23.1x, P=9.6e-10); PMN S01 13q34 (89.3x); Endo S02 Yq11",
            Post_EchoAudit_ZeroTME="Evaluated in pan-atlas 522-signature EchoAudit audit and purification benchmark",
        ),
        dict(
            Atlas="Spatial EcoTyper (Nature, 2026)",
            Training_Modality="Single-cell & spatial transcriptomics (no CIBERSORTx HiRes)",
            Cell_Types_States="9 non-epi W matrices (SE01-SE11) + SE1-SE9 consensus",
            ZeroTME_DepMap_NonEpi="SE1-SE9 consensus: 73.7-100.0% genes >=1 TPM in pure carcinoma",
            ZeroTME_PDX_and_Ablated="Median 49.4% W overlap across 36 CT pairs (max 76.9% B-DC)",
            ZeroTME_WithinEcotype_H_rho="SE08: 0.558, SE07: 0.515, SE10: 0.437 vs cross-SE background 0.044 (n=899)",
            Genomic_SCNA_Sex_Features="Zero focal SCNA amplicons (only 6p21 MHC, 4q13 CXCL, 1p36 TNFRSF paralogs)",
            Post_EchoAudit_ZeroTME="Shared pan-lineage meta-program overlap when projected without pure cell isolation",
        ),
    ]
    save_clean(pd.DataFrame(t_eco_rows), "Supplementary_Table_S1a_EcoTyper_Quartet_Audit_Summary.tsv")

    # S1b: Pan-Atlas Library Benchmark Summary (using Unified Complete-Case TCGA n=8,086)
    gd = pd.read_table(AUD / "echoaudit_522sigs_master_grade_card.tsv")
    cox = pd.read_table(V2 / "v14_tcga_unified_complete_case_cox_527sigs.tsv")
    m = gd.merge(cox[["sig_id", "M0_OS_Z", "M1_nonParent_OS_Z", "M2a_pureDNA3_OS_Z"]], on="sig_id", how="left")
    strict = m[m["EchoAudit_Grade"] != "EXEMPT_FUNCTIONAL_OR_NONTME"].copy()
    lib_rows = []
    for (lg, lib), grp in strict.groupby(["library_group", "library"]):
        n = len(grp)
        n_fail = int(grp["EchoAudit_Grade"].isin(["GRADE_C_CANCER_AUTONOMOUS_LEAK", "GRADE_C_CROSS_LINEAGE_HIJACKED", "GRADE_D_SCNA_DOSAGE_ARTIFACT"]).sum())
        n_a = int((grp["EchoAudit_Grade"] == "GRADE_A_BULK_READY").sum())
        uni_m = grp["M0_OS_Z"].abs() >= 1.96
        n_uni = int(uni_m.sum())
        lf_m1 = ((grp.loc[uni_m, "M1_nonParent_OS_Z"].abs() < 1.96) | (np.sign(grp.loc[uni_m, "M1_nonParent_OS_Z"]) != np.sign(grp.loc[uni_m, "M0_OS_Z"]))).sum() if n_uni else 0
        lib_rows.append(dict(
            Group=lg, Library=lib, N_Strict_CT=n,
            Med_Genes=int(round(grp["n_genes"].median())),
            CrossLineage_Dominated_46T_Pct=round(100.0 * grp["hijacked_in_46t"].mean(), 1),
            Med_Parent_Shapley_Pct=round(float(grp["med_parent_shap_pct"].median()), 1),
            Med_Parent_R=round(float(grp["med_parent_R"].median()), 2),
            DepMap899_Med_log2TPM=round(float(grp["DepMap_899_med_log2TPM"].median()), 2),
            TCGA_UniSig_N=n_uni,
            TCGA_M1_LostOrFlip_Pct=round(100.0 * lf_m1 / n_uni, 1) if n_uni else np.nan,
            EchoAudit_GradeA_Pct=round(100.0 * n_a / n, 1),
            EchoAudit_FailCD_Pct=round(100.0 * n_fail / n, 1),
        ))
    save_clean(pd.DataFrame(lib_rows).sort_values(["EchoAudit_FailCD_Pct", "Med_Parent_Shapley_Pct"], ascending=[False, True]),
               "Supplementary_Table_S1b_PanAtlas_522Sigs_Library_Benchmark.tsv")

    # S2: Master Catalog 522 Signatures
    save_clean(pd.read_table(EXP / "master_catalog_summary.tsv"), "Supplementary_Table_S2a_Master_Catalog_522_Signatures_Summary.tsv")
    save_clean(pd.read_table(EXP / "master_catalog_expanded.tsv"), "Supplementary_Table_S2b_Master_Catalog_522_Signatures_Genes.tsv")

    # S3: EcoTyper Quartet DepMap, PDX, Lineage-Ablated & Block-Permutation Null Controls
    c_sig = pd.read_table(VER / "v1_ecotyper_recovery_significance_depmap.tsv")
    c_sig = c_sig[~c_sig["ID"].isin(["Endothelial.cells_S03", "Fibroblasts_S07"])].copy()
    c_sig.insert(0, "Atlas", "Carcinoma_2021")
    l_sig = pd.read_table(VER / "v3_lymphoma_recovery_significance_depmap.tsv")
    l_sig.insert(0, "Atlas", "Lymphoma_2021")
    s_sig = pd.read_table(VER / "v6_sarcoma_recovery_sig_depmap.tsv")
    s_sig.insert(0, "Atlas", "Sarcoma_2024")
    save_clean(pd.concat([c_sig, l_sig, s_sig], ignore_index=True), "Supplementary_Table_S3a_EcoTyper_Quartet_DepMap_Recovery_States.tsv")
    save_clean(pd.concat([
        pd.read_table(VER / "v6_spatial_ecotyper_2026_NMF_DepMap_1329_SolidCancer.tsv"),
        pd.read_table(VER / "v6_spatial_ecotyper_2026_NMF_DepMap_899_PureCarcinoma.tsv"),
    ], ignore_index=True), "Supplementary_Table_S3b_SpatialEcoTyper2026_DepMap_NMF_Correlations.tsv")
    save_clean(pd.read_table(V2 / "v13_pdx_gse183187_ecotyper69_qc.tsv"), "Supplementary_Table_S3c_InVivo_PDX_GSE183187_EcoTyper69_QC.tsv")
    save_clean(pd.read_table(V2 / "v13_real46_lineage_ablated_vs_intact_ecotyper69.tsv"), "Supplementary_Table_S3d_Real46_LineageAblated_vs_Intact_EcoTyper69.tsv")
    save_clean(pd.read_table(V2 / "v15_dual_gated_nmf_5cohorts_summary.tsv"), "Supplementary_Table_S3e_DualGated_EchoPurgeNMF_5Cohorts_Summary.tsv")
    save_clean(pd.read_table(V2 / "v15_dual_stage1_anchor_and_bp_gates.tsv"), "Supplementary_Table_S3f_Stage1_LineageAnchor_and_BayesPrism_Gates.tsv")
    save_clean(pd.read_table(V2 / "v13_depmap899_block_permutation_null_comparison.tsv"), "Supplementary_Table_S3g_DepMap899_BlockPermutation_Null.tsv")
    save_clean(pd.read_table(V2 / "v15_deconv_gated_spikein_4endpoints.tsv"), "Supplementary_Table_S3h_SpikeIn_Titration_4Endpoints_Summary.tsv")
    save_clean(pd.read_table(V2 / "v16_strict_loco_ablated_vs_intact_summary.tsv"), "Supplementary_Table_S3i_StrictLOCO_LineageAblated_Recovery.tsv")
    save_clean(pd.read_table(V2 / "v18_pdo_real_bulk_negative_control.tsv"), "Supplementary_Table_S3j_RealBulk_Human_Bladder_PDO_NegativeControl_GSE103990.tsv")
    save_clean(pd.read_table(V2 / "v18_pdo_real_bulk_per_state.tsv"), "Supplementary_Table_S3k_RealBulk_Bladder_PDO_PerState_Recovery.tsv")

    # S4: Copy-Number & Cytogenetic Amplicon Audits (exact 69 Carcinoma states + Spearman P)
    s4a = pd.read_table(VER / "v5_depmap_all69states_dna_cn_causality.tsv")
    s4a = s4a[~s4a["ID"].isin(["Endothelial.cells_S03", "Fibroblasts_S07"])].copy()
    if "official_NMF_H_vs_RelCN_p" in s4a.columns:
        s4a = s4a.rename(columns={"official_NMF_H_vs_RelCN_p": "official_NMF_H_vs_RelCN_pearson_p"})
    save_clean(s4a, "Supplementary_Table_S4a_Carcinoma69_DepMap_DNACN_Causality.tsv")
    save_clean(pd.read_table(VER / "v2_ce7_amplicon_tests.tsv"), "Supplementary_Table_S4b_CE7_Amplicon_Enrichment.tsv")
    save_clean(pd.read_table(VER / "v6_sarcoma_cytoband_enrichment.tsv"), "Supplementary_Table_S4c_Sarcoma_Cytoband_Enrichment.tsv")
    save_clean(pd.read_table(VER / "v3b_lymphoma_cytoband_enrichment.tsv"), "Supplementary_Table_S4d_Lymphoma_Cytoband_Enrichment.tsv")
    save_clean(pd.read_table(V2 / "v18_scna_causal_intervention_hires.tsv"), "Supplementary_Table_S4e_Causal_SCNA_Amplicon_Intervention_HiRes_Sim.tsv")

    # S5: Within-Named-Cell-Type Expression Audit (exact 69 states)
    v4 = pd.read_table(VER / "v4_all69_ecotyper_within_lineage_expression.tsv")
    v4 = v4[~v4["ID"].isin(["Endothelial.cells_S03", "Fibroblasts_S07"])].copy()
    save_clean(v4, "Supplementary_Table_S5a_WithinLineage_All69States.tsv")
    save_clean(pd.read_table(VER / "v4_flagship_gene_level_within_lineage.tsv"), "Supplementary_Table_S5b_Flagship_GeneLevel_WithinLineage.tsv")

    # S6: Pan-Atlas 522 Signatures (46 Tumors + DepMap + Per-Tumor Molecular Share )
    save_clean(pd.read_table(V2 / "per_tumor_molecular_share_reconciliation.tsv"), "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv")

    # S7: Visium hd Unconditional P/O/U Bounds + Strictly Disjoint Zero-Anchor Co-Localization
    vhd8 = pd.read_table(EXP / "v7_visium_hd_8um_vs_55um_522sigs_summary.tsv")
    pou = pd.read_table(V2 / "v14_visium_hd_unconditional_POU_522sigs.tsv").drop(columns=["library", "named_parent"])
    save_clean(vhd8.merge(pou, on="sig_id", how="left"), "Supplementary_Table_S7a_VisiumHD_8um_POU_and_55um_522Sigs.tsv")
    save_clean(pd.read_table(V2 / "v14_visium_hd_disjoint_anchor_coloc_per_patient.tsv"), "Supplementary_Table_S7b_VisiumHD_Disjoint_ZeroAnchor_PerPatient.tsv")
    save_clean(pd.read_table(V2 / "v14_visium_hd_disjoint_anchor_coloc_summary.tsv"), "Supplementary_Table_S7c_VisiumHD_Disjoint_ZeroAnchor_Summary.tsv")

    # S8: Official TIDE (Within-Cancer Stratified + DepMap) & Full xCell Spillover-Compensated Benchmark
    save_clean(pd.read_table(EXP / "v7_tide_official_depmap_audit.tsv"), "Supplementary_Table_S8a_TIDE_Official_DepMap_Audit.tsv")
    save_clean(pd.read_table(EXP / "v12_tide_within_cancer_stratified_46tumors.tsv"), "Supplementary_Table_S8b_TIDE_WithinCancer_Stratified_46Tumors.tsv")
    save_clean(pd.read_table(V2 / "v14_xcell_spillover_compensated_benchmark.tsv"), "Supplementary_Table_S8c_xCell_Spillover_Compensated_Benchmark.tsv")

    # S9: Unified Complete-Case TCGA Pan-Cancer Cox (HR + 95% CI + FDR + PH) & Disaggregated IMvigor210 CD8 IHC + Top-20 BOR spurious signals
    save_clean(cox, "Supplementary_Table_S9a_TCGA_Unified_CompleteCase_Cox_HR_95CI_527Sigs.tsv")
    save_clean(pd.read_table(V2 / "v15_imvigor210_disaggregated_ihc3class_bor_tmbos.tsv"), "Supplementary_Table_S9b_IMvigor210_Disaggregated_IHC3Class_BOR_TMBOS.tsv")
    save_clean(pd.read_table(V2 / "v15_imvigor210_disaggregated_summary.tsv"), "Supplementary_Table_S9c_IMvigor210_Disaggregated_Sublineage_Summary.tsv")
    # Enrich S9d (IMvigor210 top-20 raw BOR) with grade-independent empirical metrics (DepMap expr, IMv prolif rho, cis DNA-CN rho)
    top20 = pd.read_table(V2 / "v15_imvigor210_top20_raw_bor_ghost_audit.tsv")
    s6_ref = pd.read_table(V2 / "per_tumor_molecular_share_reconciliation.tsv").set_index("sig_id")
    top20 = top20.merge(
        s6_ref[["DepMap_899_med_log2TPM", "DepMap_med_cis_DNA_CN_rho", "med_parent_shap_pct"]],
        left_on="sig_id", right_index=True, how="left",
    )
    imv_p = DATA / "clinical_bulk" / "IMvigor_package_counts.tsv.gz"
    if imv_p.exists():
        from scipy.stats import spearmanr
        imv_df = pd.read_table(imv_p).dropna(subset=["symbol"]).drop_duplicates("symbol").set_index("symbol")
        imv_cnt = imv_df.drop(columns=["length"], errors="ignore").astype(np.float64)
        imv_log = np.log2(imv_cnt.div(imv_cnt.sum(axis=0), axis=1) * 1e6 + 1.0)
        cat_exp = pd.read_table(EXP / "master_catalog_expanded.tsv")
        sig2g = cat_exp.groupby("sig_id")["gene"].apply(list).to_dict()
        prolif_g = [g for g in ["MKI67", "TOP2A", "CDK1", "CCNB1", "UBE2C", "BIRC5", "AURKA", "TYMS", "BUB1B", "PCNA"] if g in imv_log.index]
        def _zsig(gs):
            sub = imv_log.loc[[g for g in gs if g in imv_log.index]].to_numpy()
            mu = sub.mean(axis=1, keepdims=True); sd = sub.std(axis=1, keepdims=True); sd[sd < 1e-8] = 1.0
            return ((sub - mu) / sd).mean(axis=0)
        pv = _zsig(prolif_g)
        rhos = []
        for sid in top20["sig_id"]:
            gs = sig2g.get(sid, sig2g.get(sid.replace("PublishedBench::", "Paper1Ref::"), []))
            avail = [g for g in gs if g in imv_log.index]
            rhos.append(round(float(spearmanr(_zsig(avail), pv).statistic), 3) if len(avail) >= 2 else np.nan)
        top20["IMv_rho_Prolif"] = rhos
    save_clean(top20, "Supplementary_Table_S9d_IMvigor210_Top20_Raw_BOR_Artifact_Audit.tsv")
    save_clean(pd.read_table(EXP / "v8_imvigor210_527sigs_donor_correlations.tsv"), "Supplementary_Table_S9e_IMvigor210_Donor_Correlations_527Sigs.tsv")
    save_clean(pd.read_table(V2 / "v16_imvigor210_cd8_residual_vs_purify.tsv"), "Supplementary_Table_S9f_IMvigor210_CD8_Residual_vs_Purify.tsv")
    save_clean(pd.read_table(V2 / "v18_icb_6cohorts_442sigs_long.tsv"), "Supplementary_Table_S9g_ICB_6Cohorts_CrossTrial_Reproducibility_442Sigs.tsv")
    save_clean(pd.read_table(V2 / "v18_imv_to_5external_replication.tsv"), "Supplementary_Table_S9h_IMvigor210_to_5External_ICB_Replication.tsv")

    # S10: Strict Outer-Fold Baselines (with Purity+Prolif Residual & Size-Matched Random Parent), Pareto, Ablation, LOCO, Collapse, Visium HD, & Non-Circular Unsupervised State Titration
    save_clean(pd.read_table(V2 / "v17_unified_loco_baselines_with_random_parent.tsv"), "Supplementary_Table_S10a_EchoAudit_HeadToHead_Baselines_StrictLOCO.tsv")
    save_clean(pd.read_table(V2 / "echopurge_outerfold_per_signature.tsv"), "Supplementary_Table_S10b_EchoAudit_StrictOuterFold_PerSignature.tsv")
    save_clean(pd.read_table(V2 / "v14_echopurge_threshold_sensitivity_pareto_grid.tsv"), "Supplementary_Table_S10c_EchoAudit_Threshold_Pareto_60Configs.tsv")
    save_clean(pd.read_table(AUD / "v11_echopurge_6way_ablation.tsv"), "Supplementary_Table_S10d_EchoAudit_6Way_Ablation.tsv")
    save_clean(pd.read_table(AUD / "v11_echopurge_4fold_loco_cv.tsv"), "Supplementary_Table_S10e_EchoAudit_4Fold_LOCO_CV.tsv")
    save_clean(pd.read_table(V2 / "v14_within_lineage_score_correlation_audit.tsv"), "Supplementary_Table_S10f_WithinLineage_ScoreCorrelation_and_Collapse.tsv")
    save_clean(pd.read_table(AUD / "v11_within_lineage_substate_fidelity.tsv"), "Supplementary_Table_S10g_VisiumHD_11FineSublineage_Fidelity_171Sigs.tsv")
    save_clean(pd.read_table(V2 / "v17_noncircular_unsup_state_titration_per_sig.tsv"), "Supplementary_Table_S10h_FixedProportion_State_Titration_157Sigs.tsv")
    save_clean(pd.read_table(V2 / "v17_noncircular_unsup_state_titration_summary.tsv"), "Supplementary_Table_S10i_FixedProportion_State_Titration_Summary.tsv")
    save_clean(pd.read_table(V2 / "v18_prob_weighting_loco_460.tsv"), "Supplementary_Table_S10j_ZeroThreshold_PosteriorWeighting_LOCO_460Sigs.tsv")
    save_clean(pd.read_table(V2 / "v18_prob_weighting_imvigor210_cd8.tsv"), "Supplementary_Table_S10k_ZeroThreshold_PosteriorWeighting_IMvigor210_CD8.tsv")
    save_clean(pd.read_table(V2 / "v18_prob_noncircular_titration.tsv"), "Supplementary_Table_S10l_ZeroThreshold_PosteriorWeighting_NonCircular_Titration.tsv")

    # S11: Converged Native Two-Stage BayesPrism (6000/3000/5 + Cohort MAP psi_env), Fine-12 Bladder LOPO, & R 4.6.2 Parity
    save_clean(pd.read_table(V2 / "v15_bayesprism_converged_coarse_proportions.tsv"), "Supplementary_Table_S11a_Native_BayesPrism_Converged_Coarse_Proportions.tsv")
    save_clean(pd.read_table(V2 / "v13_bayesprism_native_fixed_truth_loco_442sigs.tsv"), "Supplementary_Table_S11b_Native_BayesPrism_Z1_FixedTruth_LOCO_442Sigs.tsv")
    save_clean(pd.read_table(V2 / "v15_bayesprism_converged_6000_mcmc_diagnostics.tsv"), "Supplementary_Table_S11c_Native_BayesPrism_Converged6000_MCMC_Rhat_ESS.tsv")
    save_clean(pd.read_table(V2 / "v15_bladder_fine12_bayesprism_proportions.tsv"), "Supplementary_Table_S11d_Fine12_Bladder_LOPO_BayesPrism_Proportions.tsv")
    save_clean(pd.read_table(V2 / "v15_bladder_fine12_bayesprism_state_fidelity.tsv"), "Supplementary_Table_S11e_Fine12_Bladder_LOPO_BayesPrism_Z1_StateFidelity.tsv")
    save_clean(pd.read_table(V2 / "v13_r_vs_python_end_to_end_parity.tsv"), "Supplementary_Table_S11f_EndToEnd_R462_vs_Python_Parity.tsv")

    files = sorted(TAB_DIR.glob("*.tsv"))
    print(f"[DONE] Rebuilt & scrubbed {len(files)} Supplementary Tables in {TAB_DIR}")


if __name__ == "__main__":
    main()
