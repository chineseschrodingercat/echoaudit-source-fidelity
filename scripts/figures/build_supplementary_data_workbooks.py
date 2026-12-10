"""Consolidate all 90 audited supplementary TSV tables into 11 thematic multi-sheet
Nature Methods Excel workbooks (manuscript/supplementary_data/Supplementary_Data_1..11.xlsx),
while preserving all machine-readable TSVs in manuscript/tables/ for code reproducibility.
"""
from pathlib import Path
import shutil
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "manuscript" / "tables"
V5 = ROOT / "results" / "v5_final"
V6 = ROOT / "results" / "v6_final"
V62 = ROOT / "results" / "v6_2_final"
V7 = ROOT / "results" / "v7_audit"
OUT_DIR = ROOT / "manuscript" / "supplementary_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Ensure v5 and v6 tables are synced into manuscript/tables/
EXTRA_COPIES = [
    (V5 / "v5_exact_shapley_equal4cancer_robustness.tsv",
     TAB / "Supplementary_Table_S6b_EqualWeight_4Cancer_ExactShapley_Robustness.tsv"),
    (V5 / "v5_equal_cancer_weight_robustness.tsv",
     TAB / "Supplementary_Table_S6c_EqualWeight_7Cancer_100Tumors_Robustness.tsv"),
    (V6 / "e3_5seed_stability.tsv",
     TAB / "Supplementary_Table_S4f_Causal_SCNA_Official_EcoTyper_NMF_5Seed.tsv"),
    (V6 / "e3_scna_ecotyper_nmf_closed_loop_states.tsv",
     TAB / "Supplementary_Table_S4g_Causal_SCNA_Official_EcoTyper_NMF_States.tsv"),
    (V6 / "e1_460strict_gavish_mp41_decomposition.tsv",
     TAB / "Supplementary_Table_S4h_Gavish2023_41MPs_460Strict_Decomposition.tsv"),
    (V6 / "e1_spatial_ecotyper2026_mp41_decomposition.tsv",
     TAB / "Supplementary_Table_S4i_SpatialEcoTyper2026_Gavish41MPs.tsv"),
    (V6 / "e4_gene_overlap_aware_6contrasts.tsv",
     TAB / "Supplementary_Table_S6d_GeneOverlapAware_Robustness_6Contrasts.tsv"),
    (V6 / "e4_460strict_overlap_clusters.tsv",
     TAB / "Supplementary_Table_S6e_460Strict_GeneOverlap_Clusters.tsv"),
    (V6 / "heldout_lit_provenance.tsv",
     TAB / "Supplementary_Table_S12a_HeldOut_13Papers_140Sigs_Provenance.tsv"),
    (V6 / "e2_heldout_140sigs_grade_card.tsv",
     TAB / "Supplementary_Table_S12b_HeldOut_140Sigs_Frozen_GradeCard.tsv"),
    (V6 / "e2_landmark_spotlights.tsv",
     TAB / "Supplementary_Table_S12c_HeldOut_Landmark_Spotlights.tsv"),
    (V6 / "e2_unseen54_zeroshot.tsv",
     TAB / "Supplementary_Table_S12d_HeldOut_Unseen54_ZeroShot.tsv"),
    (V6 / "e2_wu24_realbulk_zeroshot.tsv",
     TAB / "Supplementary_Table_S12e_HeldOut_Wu24_RealBulk_ZeroShot.tsv"),
    (V6 / "e2_cptac7_proteomics_zeroshot.tsv",
     TAB / "Supplementary_Table_S12f_HeldOut_CPTAC7_Proteomics_ZeroShot.tsv"),
    (V6 / "e2_xenium5k_4organs_zeroshot.tsv",
     TAB / "Supplementary_Table_S12g_HeldOut_Xenium5K_4Organs_ZeroShot.tsv"),
    (V6 / "e2_icb6_zeroshot.tsv",
     TAB / "Supplementary_Table_S12h_HeldOut_ICB6_ZeroShot.tsv"),
    (V6 / "heldout_lit_genes.tsv",
     TAB / "Supplementary_Table_S12i_HeldOut_140Sigs_Verbatim_Genes.tsv"),
    (V62 / "loco_3tier_summary.tsv",
     TAB / "Supplementary_Table_S3l_LOCO_3Tier_Ambient_Decontam_Summary.tsv"),
    (V62 / "loco_3tier_gates.tsv",
     TAB / "Supplementary_Table_S3m_LOCO_3Tier_Stage1_Gates.tsv"),
    (V62 / "bladder_8tumors_singlecell_ambient_decomposition.tsv",
     TAB / "Supplementary_Table_S3n_Bladder8_SingleCell_Ambient_Decomposition.tsv"),
    (V62 / "all46_per_tumor_doublet_and_ambient_rho.tsv",
     TAB / "Supplementary_Table_S3o_All46_Doublet_and_Ambient_Rho.tsv"),
    (V62 / "xcell2_4axis_source_fidelity_audit.tsv",
     TAB / "Supplementary_Table_S8d_xCell2_4Axis_SourceFidelity_Audit.tsv"),
    (V62 / "xcell2_46tumors_parent_and_leakage.tsv",
     TAB / "Supplementary_Table_S8e_xCell2_46Tumors_Parent_and_Leakage.tsv"),
    (V62 / "xcell2_depmap_and_pdo_negative_controls.tsv",
     TAB / "Supplementary_Table_S8f_xCell2_DepMap_and_PDO_NegativeControls.tsv"),
    (V62 / "xcell2_imvigor210_cd8_ihc.tsv",
     TAB / "Supplementary_Table_S8g_xCell2_IMvigor210_CD8_IHC.tsv"),
    (V62 / "xcell2_wu24_real_bulk.tsv",
     TAB / "Supplementary_Table_S8h_xCell2_Wu24_RealMatchedBulk.tsv"),
    (V62 / "xcell2_cptac7_proteomics.tsv",
     TAB / "Supplementary_Table_S8i_xCell2_CPTAC7_Proteomics.tsv"),
    # v7 independent audit & remediation tables (M01-M11)
    (V7 / "v7_m04_mixednative30_stress.tsv",
     TAB / "Supplementary_Table_S4j_Causal_SCNA_MixedNative30_StressTest.tsv"),
    (V7 / "v7_m01_grade_sensitivity.tsv",
     TAB / "Supplementary_Table_S6f_Frozen_vs_StrictTier_Grade_Sensitivity.tsv"),
    (V7 / "v7_m02_discovery46_same6_reconciliation.tsv",
     TAB / "Supplementary_Table_S6g_Discovery46_SameUniverse6_UMI_vs_Shapley.tsv"),
    (V7 / "v7_m06_xenium_same_slide_resolution_summary.tsv",
     TAB / "Supplementary_Table_S7g_Xenium5K_SameSlide_Resolution_Coarsening.tsv"),
    (V7 / "v7_m06_xenium_56um_zero_anchor_missrate.tsv",
     TAB / "Supplementary_Table_S7h_Xenium5K_56um_ZeroAnchor_MissRate.tsv"),
    (V7 / "v7_m08_icb_strict_loco_sensitivity.tsv",
     TAB / "Supplementary_Table_S9j_ICB_6Trials_StrictLOCO_LeaveOneOut_Sensitivity.tsv"),
    (V7 / "v7_m11_imvigor210_top20_completecase_n272.tsv",
     TAB / "Supplementary_Table_S9k_IMvigor210_Top20_CompleteCase_n272_OS.tsv"),
    (V7 / "v7_m11_patient_level_paired_bootstrap.tsv",
     TAB / "Supplementary_Table_S9l_Paired_PatientLevel_Bootstrap_1000.tsv"),
    (V7 / "v7_m02_unseen54_catalog_true_shapley_per_cohort.tsv",
     TAB / "Supplementary_Table_S10p_Unseen54_Catalog_True64Shapley.tsv"),
    (V7 / "v7_m05_donor_split_titration_per_sig.tsv",
     TAB / "Supplementary_Table_S10q_Bladder_DonorSplit_State_Titration_157Sigs.tsv"),
    (V7 / "v7_m05_abundance_vs_state_by_mp.tsv",
     TAB / "Supplementary_Table_S10r_Unseen54_RealBulk_Abundance_vs_State_by_MP.tsv"),
    (V7 / "v7_m02_unseen54_heldout_true_shapley_per_cohort.tsv",
     TAB / "Supplementary_Table_S12j_HeldOut_13Papers_Unseen54_True64Shapley.tsv"),
]
for src, dst in EXTRA_COPIES:
    if src.exists():
        shutil.copy2(src, dst)

WORKBOOKS = [
    (
        "Supplementary_Data_1_Data_Manifest_and_Catalog.xlsx",
        "Public dataset manifest, four-release EcoTyper summary, 22-library benchmark, and 522-signature verbatim catalog.",
        [
            ("S1_Data_Manifest", "Supplementary_Table_S1_Data_Manifest.tsv"),
            ("S1a_EcoTyper_4Releases", "Supplementary_Table_S1a_EcoTyper_Quartet_Audit_Summary.tsv"),
            ("S1b_PanAtlas_22Libs", "Supplementary_Table_S1b_PanAtlas_522Sigs_Library_Benchmark.tsv"),
            ("S2a_Catalog_522_Sum", "Supplementary_Table_S2a_Master_Catalog_522_Signatures_Summary.tsv"),
            ("S2b_Catalog_522_Genes", "Supplementary_Table_S2b_Master_Catalog_522_Signatures_Genes.tsv"),
        ],
    ),
    (
        "Supplementary_Data_2_Negative_Controls_PDO_PDX_Gating.xlsx",
        "Microenvironment-free negative controls (DepMap, PDX, bladder PDOs, ablated tumors), 3-tier doublet/ambient RNA decontamination audit, block-permutation nulls, spike-ins, and two-stage gated recovery.",
        [
            ("S3a_DepMap_4Releases", "Supplementary_Table_S3a_EcoTyper_Quartet_DepMap_Recovery_States.tsv"),
            ("S3b_Spatial2026_DepMap", "Supplementary_Table_S3b_SpatialEcoTyper2026_DepMap_NMF_Correlations.tsv"),
            ("S3c_PDX_93_Eco69", "Supplementary_Table_S3c_InVivo_PDX_GSE183187_EcoTyper69_QC.tsv"),
            ("S3d_Ablated_vs_Intact", "Supplementary_Table_S3d_Real46_LineageAblated_vs_Intact_EcoTyper69.tsv"),
            ("S3e_Gated_5Cohorts", "Supplementary_Table_S3e_DualGated_EchoPurgeNMF_5Cohorts_Summary.tsv"),
            ("S3f_Stage1_Gates", "Supplementary_Table_S3f_Stage1_LineageAnchor_and_BayesPrism_Gates.tsv"),
            ("S3g_BlockPerm_Null", "Supplementary_Table_S3g_DepMap899_BlockPermutation_Null.tsv"),
            ("S3h_SpikeIn_Titration", "Supplementary_Table_S3h_SpikeIn_Titration_4Endpoints_Summary.tsv"),
            ("S3i_LOCO_Ablated", "Supplementary_Table_S3i_StrictLOCO_LineageAblated_Recovery.tsv"),
            ("S3j_Bladder_PDO_Sum", "Supplementary_Table_S3j_RealBulk_Human_Bladder_PDO_NegativeControl_GSE103990.tsv"),
            ("S3k_Bladder_PDO_States", "Supplementary_Table_S3k_RealBulk_Bladder_PDO_PerState_Recovery.tsv"),
            ("S3l_LOCO_3Tier_Decontam", "Supplementary_Table_S3l_LOCO_3Tier_Ambient_Decontam_Summary.tsv"),
            ("S3m_LOCO_3Tier_Gates", "Supplementary_Table_S3m_LOCO_3Tier_Stage1_Gates.tsv"),
            ("S3n_Bladder8_AmbientSC", "Supplementary_Table_S3n_Bladder8_SingleCell_Ambient_Decomposition.tsv"),
            ("S3o_All46_AmbientRho", "Supplementary_Table_S3o_All46_Doublet_and_Ambient_Rho.tsv"),
        ],
    ),
    (
        "Supplementary_Data_3_SCNA_Cytobands_and_Causal_NNLS.xlsx",
        "DepMap cis RNA-DNA copy-number correlations, focal cytoband screens, causal sliding-window NNLS + official EcoTyper NMF/ecotype 5-seed closed loop, and Gavish Nature 2023 41-MP mechanistic decomposition.",
        [
            ("S4a_Carcinoma69_CN", "Supplementary_Table_S4a_Carcinoma69_DepMap_DNACN_Causality.tsv"),
            ("S4b_CE7_Cytobands", "Supplementary_Table_S4b_CE7_Amplicon_Enrichment.tsv"),
            ("S4c_Sarcoma_Cytobands", "Supplementary_Table_S4c_Sarcoma_Cytoband_Enrichment.tsv"),
            ("S4d_Lymphoma_Cytobands", "Supplementary_Table_S4d_Lymphoma_Cytoband_Enrichment.tsv"),
            ("S4e_Causal_NNLS_Sim", "Supplementary_Table_S4e_Causal_SCNA_Amplicon_Intervention_HiRes_Sim.tsv"),
            ("S4f_Causal_EcoTyper_5Seed", "Supplementary_Table_S4f_Causal_SCNA_Official_EcoTyper_NMF_5Seed.tsv"),
            ("S4g_Causal_EcoTyper_States", "Supplementary_Table_S4g_Causal_SCNA_Official_EcoTyper_NMF_States.tsv"),
            ("S4h_Gavish41MP_460Strict", "Supplementary_Table_S4h_Gavish2023_41MPs_460Strict_Decomposition.tsv"),
            ("S4i_Gavish41MP_Spatial26", "Supplementary_Table_S4i_SpatialEcoTyper2026_Gavish41MPs.tsv"),
            ("S4j_Causal_MixedNat30", "Supplementary_Table_S4j_Causal_SCNA_MixedNative30_StressTest.tsv"),
        ],
    ),
    (
        "Supplementary_Data_4_PanAtlas_522_GradeCard_and_Robustness.xlsx",
        "Within-lineage expression fidelity, complete 522-signature EchoAudit Grade Card, equal-cancer-weight (4-cancer & 7-cancer 100-tumor) robustness, and gene-overlap-aware statistical inference (B=2,000).",
        [
            ("S5a_WithinLin_69", "Supplementary_Table_S5a_WithinLineage_All69States.tsv"),
            ("S5b_GeneLevel_Lin", "Supplementary_Table_S5b_Flagship_GeneLevel_WithinLineage.tsv"),
            ("S6_GradeCard_522", "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv"),
            ("S6b_EqWt_4Can_Shapley", "Supplementary_Table_S6b_EqualWeight_4Cancer_ExactShapley_Robustness.tsv"),
            ("S6c_EqWt_7Can_100Tum", "Supplementary_Table_S6c_EqualWeight_7Cancer_100Tumors_Robustness.tsv"),
            ("S6d_Overlap_6Contrasts", "Supplementary_Table_S6d_GeneOverlapAware_Robustness_6Contrasts.tsv"),
            ("S6e_Overlap_460Clusters", "Supplementary_Table_S6e_460Strict_GeneOverlap_Clusters.tsv"),
            ("S6f_GradeA_Sensitivity", "Supplementary_Table_S6f_Frozen_vs_StrictTier_Grade_Sensitivity.tsv"),
            ("S6g_Disc46_Same6_UMI_Shap", "Supplementary_Table_S6g_Discovery46_SameUniverse6_UMI_vs_Shapley.tsv"),
        ],
    ),
    (
        "Supplementary_Data_5_FiveOrgan_Spatial_VisiumHD_and_Xenium5K.xlsx",
        "Intact FFPE CRC Visium HD 8 um and 56 um disjoint empty-tile audits plus four-organ non-CRC 10x Xenium Prime 5K subcellular single-cell and 56 um audits.",
        [
            ("S7a_VisiumHD_8um_POU", "Supplementary_Table_S7a_VisiumHD_8um_POU_and_55um_522Sigs.tsv"),
            ("S7b_VHD_ZeroAnc_Pt", "Supplementary_Table_S7b_VisiumHD_Disjoint_ZeroAnchor_PerPatient.tsv"),
            ("S7c_VHD_ZeroAnc_Sum", "Supplementary_Table_S7c_VisiumHD_Disjoint_ZeroAnchor_Summary.tsv"),
            ("S7d_Xenium5K_4Organs", "Supplementary_Table_S7d_Xenium5K_4Cancers_SingleCell_Audit.tsv"),
            ("S7e_Xenium5K_Empty56", "Supplementary_Table_S7e_Xenium5K_4Cancers_56um_EmptyTile_Colocalization.tsv"),
            ("S7f_Xenium5K_Meta", "Supplementary_Table_S7f_Xenium5K_4Cancers_Slide_Metadata.tsv"),
            ("S7g_Xenium5K_Resolution", "Supplementary_Table_S7g_Xenium5K_SameSlide_Resolution_Coarsening.tsv"),
            ("S7h_Xenium5K_ZeroAncMiss", "Supplementary_Table_S7h_Xenium5K_56um_ZeroAnchor_MissRate.tsv"),
        ],
    ),
    (
        "Supplementary_Data_6_TIDE_and_xCell_Audits.xlsx",
        "Official TIDE DepMap and within-cancer stratified audits, xCell 1.0 K-matrix spillover benchmark, and full xCell 2.0 (PanCancer, TMECompendium, BlueprintEncode) multi-modal source-fidelity & algorithm audit.",
        [
            ("S8a_TIDE_DepMap", "Supplementary_Table_S8a_TIDE_Official_DepMap_Audit.tsv"),
            ("S8b_TIDE_WithinCan", "Supplementary_Table_S8b_TIDE_WithinCancer_Stratified_46Tumors.tsv"),
            ("S8c_xCell_Spillover", "Supplementary_Table_S8c_xCell_Spillover_Compensated_Benchmark.tsv"),
            ("S8d_xCell2_4Axis_Grade", "Supplementary_Table_S8d_xCell2_4Axis_SourceFidelity_Audit.tsv"),
            ("S8e_xCell2_46Tumors", "Supplementary_Table_S8e_xCell2_46Tumors_Parent_and_Leakage.tsv"),
            ("S8f_xCell2_DepMap_PDO", "Supplementary_Table_S8f_xCell2_DepMap_and_PDO_NegativeControls.tsv"),
            ("S8g_xCell2_IMv210_IHC", "Supplementary_Table_S8g_xCell2_IMvigor210_CD8_IHC.tsv"),
            ("S8h_xCell2_Wu24_Bulk", "Supplementary_Table_S8h_xCell2_Wu24_RealMatchedBulk.tsv"),
            ("S8i_xCell2_CPTAC7_Prot", "Supplementary_Table_S8i_xCell2_CPTAC7_Proteomics.tsv"),
        ],
    ),
    (
        "Supplementary_Data_7_TCGA_IMvigor210_and_6Trial_ICB.xlsx",
        "Unified TCGA Cox survival re-attribution (n=8,086), IMvigor210 disaggregated CD8 IHC, BOR, and TMB-OS audits, and six-trial ICB reproducibility (n=662).",
        [
            ("S9a_TCGA_8086_Cox", "Supplementary_Table_S9a_TCGA_Unified_CompleteCase_Cox_HR_95CI_527Sigs.tsv"),
            ("S9b_IMv_Disagg_IHC", "Supplementary_Table_S9b_IMvigor210_Disaggregated_IHC3Class_BOR_TMBOS.tsv"),
            ("S9c_IMv_Sublin_Sum", "Supplementary_Table_S9c_IMvigor210_Disaggregated_Sublineage_Summary.tsv"),
            ("S9d_IMv_Top20_BOR", "Supplementary_Table_S9d_IMvigor210_Top20_Raw_BOR_Artifact_Audit.tsv"),
            ("S9e_IMv_DonorCorr", "Supplementary_Table_S9e_IMvigor210_Donor_Correlations_527Sigs.tsv"),
            ("S9f_IMv_CD8_ResPur", "Supplementary_Table_S9f_IMvigor210_CD8_Residual_vs_Purify.tsv"),
            ("S9g_ICB_6Trials", "Supplementary_Table_S9g_ICB_6Cohorts_CrossTrial_Reproducibility_442Sigs.tsv"),
            ("S9h_IMv_to_5Ext", "Supplementary_Table_S9h_IMvigor210_to_5External_ICB_Replication.tsv"),
            ("S9j_ICB_StrictLOCO_Sens", "Supplementary_Table_S9j_ICB_6Trials_StrictLOCO_LeaveOneOut_Sensitivity.tsv"),
            ("S9k_IMv210_Top20_n272", "Supplementary_Table_S9k_IMvigor210_Top20_CompleteCase_n272_OS.tsv"),
            ("S9l_Patient_Bootstrap", "Supplementary_Table_S9l_Paired_PatientLevel_Bootstrap_1000.tsv"),
        ],
    ),
    (
        "Supplementary_Data_8_CPTAC_7Cohorts_770Tumors_Proteomics.xlsx",
        "Zero-shot RNA-to-protein TMT mass-spectrometry validation across seven CPTAC cohorts (n=770 tumors including CNS GBM, 0% gene-protein overlap; gamma=2 & gamma=3).",
        [
            ("S9i_CPTAC_7Cohorts", "Supplementary_Table_S9i_CPTAC_7Cohorts_770Tumors_Proteomics_Audit.tsv"),
        ],
    ),
    (
        "Supplementary_Data_9_LOCO_Titration_Unseen54_RealBulk_Fine12.xlsx",
        "Strict LOCO head-to-head baselines, Pareto grid, ablation, non-circular bladder state titration, EchoAudit-Prob (gamma=2 & 3), 54 unseen scRNA tumors, Wu Breast real bulk (n=24), and Hierarchical Fine-12.",
        [
            ("S10a_LOCO_Baselines", "Supplementary_Table_S10a_EchoAudit_HeadToHead_Baselines_StrictLOCO.tsv"),
            ("S10b_LOCO_PerSig", "Supplementary_Table_S10b_EchoAudit_StrictOuterFold_PerSignature.tsv"),
            ("S10c_Pareto_60Cfg", "Supplementary_Table_S10c_EchoAudit_Threshold_Pareto_60Configs.tsv"),
            ("S10d_6Way_Ablation", "Supplementary_Table_S10d_EchoAudit_6Way_Ablation.tsv"),
            ("S10e_4Fold_LOCO_CV", "Supplementary_Table_S10e_EchoAudit_4Fold_LOCO_CV.tsv"),
            ("S10f_WithinLin_Coll", "Supplementary_Table_S10f_WithinLineage_ScoreCorrelation_and_Collapse.tsv"),
            ("S10g_VHD_11Fine", "Supplementary_Table_S10g_VisiumHD_11FineSublineage_Fidelity_171Sigs.tsv"),
            ("S10h_Titration_157", "Supplementary_Table_S10h_FixedProportion_State_Titration_157Sigs.tsv"),
            ("S10i_Titration_Sum", "Supplementary_Table_S10i_FixedProportion_State_Titration_Summary.tsv"),
            ("S10j_Prob_LOCO_460", "Supplementary_Table_S10j_ZeroThreshold_PosteriorWeighting_LOCO_460Sigs.tsv"),
            ("S10k_Prob_IMv_CD8", "Supplementary_Table_S10k_ZeroThreshold_PosteriorWeighting_IMvigor210_CD8.tsv"),
            ("S10l_Prob_Titration", "Supplementary_Table_S10l_ZeroThreshold_PosteriorWeighting_NonCircular_Titration.tsv"),
            ("S10m_Unseen54_4Coh", "Supplementary_Table_S10m_Unseen54_4Cohorts_ZeroShot_Audit.tsv"),
            ("S10n_Wu24_RealBulk", "Supplementary_Table_S10n_Wu2021_Breast24_RealMatchedBulk_Audit.tsv"),
            ("S10o_Hier_Fine12", "Supplementary_Table_S10o_MultiCancer_45Tumors_Hierarchical_Fine12_Audit.tsv"),
            ("S10p_Unseen54_TrueShap", "Supplementary_Table_S10p_Unseen54_Catalog_True64Shapley.tsv"),
            ("S10q_DonorSplit_Titr", "Supplementary_Table_S10q_Bladder_DonorSplit_State_Titration_157Sigs.tsv"),
            ("S10r_PF_vs_Part_MP", "Supplementary_Table_S10r_Unseen54_RealBulk_Abundance_vs_State_by_MP.tsv"),
        ],
    ),
    (
        "Supplementary_Data_10_Native_BayesPrism_MCMC_and_R_Parity.xlsx",
        "Converged native two-stage BayesPrism coarse and fine-12 proportions, state fidelity, MCMC split-chain R-hat/ESS diagnostics, and end-to-end R 4.6.2 parity.",
        [
            ("S11a_BP_Coarse_Prop", "Supplementary_Table_S11a_Native_BayesPrism_Converged_Coarse_Proportions.tsv"),
            ("S11b_BP_Z1_LOCO442", "Supplementary_Table_S11b_Native_BayesPrism_Z1_FixedTruth_LOCO_442Sigs.tsv"),
            ("S11c_BP_MCMC_Rhat", "Supplementary_Table_S11c_Native_BayesPrism_Converged6000_MCMC_Rhat_ESS.tsv"),
            ("S11d_BP_Fine12_Prop", "Supplementary_Table_S11d_Fine12_Bladder_LOPO_BayesPrism_Proportions.tsv"),
            ("S11e_BP_Fine12_Stat", "Supplementary_Table_S11e_Fine12_Bladder_LOPO_BayesPrism_Z1_StateFidelity.tsv"),
            ("S11f_R462_Parity", "Supplementary_Table_S11f_EndToEnd_R462_vs_Python_Parity.tsv"),
        ],
    ),
    (
        "Supplementary_Data_11_HeldOut_2020_2026_13Papers_StressTest.xlsx",
        "Zero-leakage prospective stress test of frozen echoaudit v1.3.0 (gamma=2.0, zero retraining) across 13 unseen 2020-2026 landmark papers (140 verbatim signatures) spanning 54 unseen scRNA tumors, Wu 24 real bulk, 7 CPTAC proteomics cohorts, 4-organ Xenium 5K, and 6 ICB trials.",
        [
            ("S12a_HeldOut_Provenance", "Supplementary_Table_S12a_HeldOut_13Papers_140Sigs_Provenance.tsv"),
            ("S12b_HeldOut_GradeCard", "Supplementary_Table_S12b_HeldOut_140Sigs_Frozen_GradeCard.tsv"),
            ("S12c_HeldOut_Spotlights", "Supplementary_Table_S12c_HeldOut_Landmark_Spotlights.tsv"),
            ("S12d_HeldOut_Unseen54", "Supplementary_Table_S12d_HeldOut_Unseen54_ZeroShot.tsv"),
            ("S12e_HeldOut_Wu24Bulk", "Supplementary_Table_S12e_HeldOut_Wu24_RealBulk_ZeroShot.tsv"),
            ("S12f_HeldOut_CPTAC7", "Supplementary_Table_S12f_HeldOut_CPTAC7_Proteomics_ZeroShot.tsv"),
            ("S12g_HeldOut_Xenium5K", "Supplementary_Table_S12g_HeldOut_Xenium5K_4Organs_ZeroShot.tsv"),
            ("S12h_HeldOut_ICB6", "Supplementary_Table_S12h_HeldOut_ICB6_ZeroShot.tsv"),
            ("S12i_HeldOut_140Genes", "Supplementary_Table_S12i_HeldOut_140Sigs_Verbatim_Genes.tsv"),
            ("S12j_HeldOut_TrueShap", "Supplementary_Table_S12j_HeldOut_13Papers_Unseen54_True64Shapley.tsv"),
        ],
    ),
]


def main():
    header_fill = PatternFill(start_color="1F3A52", end_color="1F3A52", fill_type="solid")
    header_font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Arial", size=9)
    title_font = Font(name="Arial", size=12, bold=True, color="1F3A52")

    covered = set()
    total_sheets = 0

    for fname, desc, sheets in WORKBOOKS:
        out_path = OUT_DIR / fname
        wb = openpyxl.Workbook()
        ws_readme = wb.active
        ws_readme.title = "Contents"
        ws_readme["A1"] = fname.replace(".xlsx", "").replace("_", " ")
        ws_readme["A1"].font = title_font
        ws_readme["A2"] = desc
        ws_readme["A2"].font = Font(name="Arial", size=10, italic=True)
        ws_readme["A4"] = "Sheet Name"
        ws_readme["B4"] = "Source Machine-Readable TSV"
        ws_readme["C4"] = "Rows"
        ws_readme["D4"] = "Columns"
        for col in ("A", "B", "C", "D"):
            ws_readme[f"{col}4"].fill = header_fill
            ws_readme[f"{col}4"].font = header_font

        row_idx = 5
        for sh_name, tsv_name in sheets:
            assert len(sh_name) <= 31, f"Sheet name too long: {sh_name}"
            tsv_path = TAB / tsv_name
            assert tsv_path.exists(), f"Missing TSV: {tsv_path}"
            covered.add(tsv_name)
            df = pd.read_table(tsv_path, low_memory=False)
            ws_readme.cell(row=row_idx, column=1, value=sh_name).font = body_font
            ws_readme.cell(row=row_idx, column=2, value=tsv_name).font = body_font
            ws_readme.cell(row=row_idx, column=3, value=int(len(df))).font = body_font
            ws_readme.cell(row=row_idx, column=4, value=int(len(df.columns))).font = body_font
            row_idx += 1

            ws = wb.create_sheet(title=sh_name)
            ws.freeze_panes = "A2"
            ws.append(list(df.columns))
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="left", vertical="center")
            for rec in df.itertuples(index=False, name=None):
                cleaned = [None if (isinstance(v, float) and pd.isna(v)) else v for v in rec]
                ws.append(cleaned)
            # Clean readable column widths (capped)
            for col_cells in ws.iter_cols(min_row=1, max_row=min(len(df) + 1, 40)):
                col_letter = col_cells[0].column_letter
                max_len = max(len(str(c.value or "")) for c in col_cells)
                ws.column_dimensions[col_letter].width = min(max(max_len + 3, 10), 42)
            total_sheets += 1

        for col_letter, width in [("A", 26), ("B", 72), ("C", 12), ("D", 12)]:
            ws_readme.column_dimensions[col_letter].width = width
        wb.save(out_path)
        print(f"  [XLSX] {fname}: {len(sheets)} data sheets ({out_path.stat().st_size / 1024:.0f} KB)")

    all_tsvs = {p.name for p in TAB.glob("*.tsv")}
    missing = sorted(all_tsvs - covered)
    assert not missing, f"Uncovered TSVs in manuscript/tables/: {missing}"
    print(f"[DONE] Packaged {total_sheets} data sheets across {len(WORKBOOKS)} workbooks (100% coverage of {len(all_tsvs)} TSVs).")


if __name__ == "__main__":
    main()
