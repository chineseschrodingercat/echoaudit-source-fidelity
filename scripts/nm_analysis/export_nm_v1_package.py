"""Nature Methods Analysis (v1.0) — Complete Package Exporter
Exports all deliverables cleanly inside manuscript_NM/ (100% isolated from manuscript_NC/):
  1. Supplementary_Data_1..13.xlsx (copies Data 1-12 + builds formatted Data 13 for S14a-S14g)
  2. manuscript_main.docx & .pdf (6 embedded vector Main Figures, double-spaced, line numbers)
  3. supplementary_information.docx & .pdf (10 embedded vector Extended Data Figures)
  4. Nature_Portfolio_Reporting_Summary.docx & .pdf
  5. Cover_Letter_Nature_Methods.docx & .pdf
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

NC_DIR = ROOT / "manuscript_NC"
NM_DIR = (ROOT / "manuscript_NM") if (ROOT / "manuscript_NM").exists() else (ROOT / "manuscript")
NM_FIG = NM_DIR / "figures"
NM_TAB = NM_DIR / "tables"
NM_SD = NM_DIR / "supplementary_data"
NM_SD.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "scripts" / "manuscript"))
import export_manuscript_docx_pdf as exp


def _write_formatted_workbook(out_xlsx: Path, sheets: list[tuple[str, str, str]]):
    wb = openpyxl.Workbook()
    ws0 = wb.active
    ws0.title = "Contents"
    hdr_fill = PatternFill("solid", fgColor="1F2933")
    hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10, color="1F2933")

    ws0.append(["Sheet", "Source TSV", "Rows", "Columns", "Description"])
    for cell in ws0[1]:
        cell.fill = hdr_fill; cell.font = hdr_font; cell.alignment = Alignment(vertical="center")

    for sh_name, tsv_name, desc in sheets:
        df = pd.read_table(NM_TAB / tsv_name)
        ws0.append([sh_name, tsv_name, len(df), df.shape[1], desc])
        ws = wb.create_sheet(title=sh_name[:31])
        ws.append(list(df.columns))
        for cell in ws[1]:
            cell.fill = hdr_fill; cell.font = hdr_font
        for row in df.itertuples(index=False, name=None):
            ws.append([None if (isinstance(v, float) and pd.isna(v)) else v for v in row])
        ws.freeze_panes = "A2"
        for col_idx, col_name in enumerate(df.columns, 1):
            col_ltr = openpyxl.utils.get_column_letter(col_idx)
            ws.column_dimensions[col_ltr].width = min(36, max(12, len(str(col_name)) + 3))

    for col_idx, width in [(1, 26), (2, 62), (3, 10), (4, 10), (5, 78)]:
        ws0.column_dimensions[openpyxl.utils.get_column_letter(col_idx)].width = width
    for row in ws0.iter_rows(min_row=2):
        for cell in row:
            cell.font = body_font
    ws0.freeze_panes = "A2"
    wb.save(out_xlsx)
    print(f"[Excel] Saved -> {out_xlsx.name} ({out_xlsx.stat().st_size // 1024} KB)")


def build_supplementary_data_13():
    # Copy unchanged baseline workbooks (Data 1–7, 9–11) from manuscript_NC if present,
    # then rebuild Data 8 (signed S9i), Data 12 (canonical Brain S13a–S13d), and Data 13 (DREAM S14a–S14g)
    # directly from manuscript_NM/tables/ so all Excel sheets match TSVs 100%!
    rebuild_names = {
        "Supplementary_Data_8_CPTAC_7Cohorts_770Tumors_Proteomics.xlsx",
        "Supplementary_Data_12_Normal_Human_Brain_DLPFC_Validation.xlsx",
        "Supplementary_Data_13_DREAM_GSE199324_WetLab_and_ThreeTask_HeadToHead.xlsx",
        "Supplementary_Data_14_NM_v2_Variance_All10Ecotypes_TCGA_LOD_BinProp.xlsx",
    }
    if (NC_DIR / "supplementary_data").exists():
        n_copied = 0
        for src in sorted((NC_DIR / "supplementary_data").glob("Supplementary_Data_*.xlsx")):
            if src.name in rebuild_names:
                continue
            shutil.copy2(src, NM_SD / src.name)
            n_copied += 1
        print(f"[Excel] Copied {n_copied} unchanged workbooks into {NM_SD}")

    _write_formatted_workbook(
        NM_SD / "Supplementary_Data_8_CPTAC_7Cohorts_770Tumors_Proteomics.xlsx",
        [
            ("S9i_CPTAC7_Proteomics", "Supplementary_Table_S9i_CPTAC_7Cohorts_770Tumors_Proteomics_Audit.tsv",
             "7-cohort CPTAC paired RNA-seq + TMT mass-spectrometry proteomics (n=770 incl. OOD GBM; strictly 0% gene-protein overlap; signed parent and proliferation Spearman rho)"),
            ("S9m_GenericParent_Ceiling", "Supplementary_Table_S9m_GenericParent_Baseline_and_Neff_Collapse_Audit.tsv",
             "Unified full-denominator GenericParentMarkers ceiling, effective gene count N_eff, pairwise within-lineage collapse, and Grade D focal-vs-mixed disaggregation"),
        ],
    )
    _write_formatted_workbook(
        NM_SD / "Supplementary_Data_12_Normal_Human_Brain_DLPFC_Validation.xlsx",
        [
            ("S13a_Brain215_Shapley", "Supplementary_Table_S13a_Brain_DLPFC_215Sigs_Shapley_Grades_and_Provenance.tsv",
             "215 verbatim human brain signatures (Gerrits R duplicate suffixes resolved; 0 zero-match) graded with canonical fixed-background Shapley (identical to oncology) + re-ranking sensitivity"),
            ("S13b_Brain_RealBulk_IF", "Supplementary_Table_S13b_Brain_DLPFC_RealBulk_snRNA_and_RNAScope_DonorCV.tsv",
             "Strict donor-level CV (LODO & 5v5) across snRNA pseudobulk and 6 paired real bulk protocols vs snRNA proportions and orthogonal RNAScope/IF microscopy"),
            ("S13c_Brain_BootStats", "Supplementary_Table_S13c_Brain_DLPFC_Summary_and_DonorBootstrap_Stats.tsv",
             "Donor-clustered paired bootstrap (B=1,000) and AvgLink_J10 overlap cluster bootstrap (B=2,000) statistics across DLPFC assays"),
            ("S13d_Shapley_BiopsySens", "Supplementary_Table_S13d_Shapley_Algorithm_and_BiopsySite_Sensitivity.tsv",
             "Unified sensitivity table comparing canonical fixed-background vs full-genome re-ranking Shapley across 46 tumors, 24 strictly primary tumors (excl. 22 Pozniak melanoma biopsies), and 19 DLPFC blocks"),
        ],
    )
    _write_formatted_workbook(
        NM_SD / "Supplementary_Data_13_DREAM_GSE199324_WetLab_and_ThreeTask_HeadToHead.xlsx",
        [
            ("S14a_TargetMapping", "Supplementary_Table_S14a_DREAM_GSE199324_TargetMapping_Manifest.tsv",
             "DREAM GSE199324 raw signature-to-target mapping assigned from published labels and frozen oncology reference prior to evaluating DREAM performance"),
            ("S14a2_Purified22_Check", "Supplementary_Table_S14a2_DREAM_GSE199324_Purified22_SanityCheck.tsv",
             "Separate unmixed purified 22-population baseline enrichment check for intra-CD4 signatures (Treg, Naive CD4, Memory CD4)"),
            ("S14b_Task1_EcoTyper69", "Supplementary_Table_S14b_DREAM_GSE199324_Task1_OfficialEcoTyper_69States.tsv",
             "Task 1 Presence benchmark: Official R CRAN NMF v0.28 + verbatim EcoTyper cohort-level 30-bootstrap recovery (Z>1.65) on 60 tumor-like & all 96 mixtures (omitted PMN/Mast/PC vs represented lineages)"),
            ("S14c_Task2_Parent390", "Supplementary_Table_S14c_DREAM_GSE199324_Task2_ParentAbundance_390Sigs.tsv",
             "Task 2 Parent-Lineage Abundance across 390 represented non-epithelial signatures (60 tumor-like [57-85% tumor RNA], all 96, 36 random, Cohort A, Cohort B)"),
            ("S14d_Task3A_IntraCD4", "Supplementary_Table_S14d_DREAM_GSE199324_Task3A_IntraCD4_31Sigs.tsv",
             "Task 3A Pure Intra-CD4 Substates (n=31: Treg, Memory CD4, Naive CD4) controlling for exact physical Total_CD4 RNA share"),
            ("S14e_Task3B_FineSub277", "Supplementary_Table_S14e_DREAM_GSE199324_Task3B_FineSublineages_277Sigs.tsv",
             "Task 3B Within-Broad Fine Sublineages (n=277; 274 matched to granularity-matched 6-gene fine markers; 187 AvgLink_J10 clusters) controlling for exact Broad Parent RNA share"),
            ("S14f_Grade_vs_SimpleR", "Supplementary_Table_S14f_FullGrading_vs_SimpleR_HeadToHead.tsv",
             "Head-to-head comparison of full multi-compartment grading vs simple enrichment R (within-lineage matched-k parity + cross-lineage R>=2 catches + Brain IF)"),
            ("S14g_ThreeTask_Master", "Supplementary_Table_S14g_ThreeTask_EqualDenominator_Master_Summary.tsv",
             "Equal-denominator Three-Task Master Summary across Presence (Task 1), Parent Abundance (Task 2), and Parent-Conditioned State (Task 3)"),
        ],
    )
    _write_formatted_workbook(
        NM_SD / "Supplementary_Data_14_NM_v2_Variance_All10Ecotypes_TCGA_LOD_BinProp.xlsx",
        [
            ("S15a_CrossSample_VarDecomp", "Supplementary_Table_S15a_CrossSample_Variance_Decomposition_46t_100t.tsv",
             "Cross-tumor standardized bulk score variance decomposition (2-way & 3-way LMG/Shapley R^2; pooled & within-cancer) across 46 discovery & 100 pan-cancer tumors"),
            ("S15b_IntactPrior_Shapley", "Supplementary_Table_S15b_IntactTissue_Prior_Exact_Canonical_Shapley.tsv",
             "Exact 64-coalition canonical Shapley ownership recomputed under 3 intact-tissue dissociation-corrected priors"),
            ("S15c_DREAM_OmittedTPM", "Supplementary_Table_S15c_DREAM_OmittedLineage_Marker_TPM_Verification.tsv",
             "Transcript-level verification of omitted neutrophil/mast/plasma canonical markers across 22 purified DREAM populations and 96 mixtures"),
            ("S15d_Task1_LOD_46t", "Supplementary_Table_S15d_Task1_LimitOfDetection_46t_SpikeIn.tsv",
             "Constructive Task 1 limit-of-detection curves (sensitivity at 95% specificity & AUROC) for concise 10-gene lineage markers across 46 ablated tumors"),
            ("S15e_Task1_LOD_DREAM", "Supplementary_Table_S15e_Task1_LimitOfDetection_DREAM_PhysicalMix.tsv",
             "Physical DREAM mixture detection-limit validation vs zero-parent purified populations"),
            ("S15f_All10_Ecotypes", "Supplementary_Table_S15f_All10_Carcinoma_Ecotypes_CE1_to_CE10_Audit.tsv",
             "Unified same-denominator audit across all 10 Carcinoma EcoTyper ecotypes (CE1-CE10): grades, DepMap within-lineage CN, TCGA within-cancer CN, CPTAC proteomics, and Xenium 5K"),
            ("S15g_All69_States_Master", "Supplementary_Table_S15g_All69_Carcinoma_States_DepMap_TCGA_CPTAC_Xenium.tsv",
             "All 69 Carcinoma EcoTyper states across DepMap (pooled & 24-lineage stratified), pan-TCGA (9,234 tumors, 28 cancers) and overlapping EcoTyper discovery set (5,804 tumors, 15/16 cancers), CPTAC, and Xenium 5K"),
            ("S15h_TCGA_CE7_PerCancer", "Supplementary_Table_S15h_TCGA_CE7_PerCancer_FocalAmplicon_CN.tsv",
             "Per-cancer TCGA within-cancer correlation of CE7 states with matched-gene cis-CN and focal 13q34, 12q13-15, and 3q26 amplicon CN"),
            ("S15i_VisiumHD_UMI_Ctrl", "Supplementary_Table_S15i_VisiumHD_ZeroAnchor_TotalUMI_DepthControl.tsv",
             "Visium HD P1CRC & P2CRC 56-um zero-anchor co-localization comparing raw Spearman vs partial Spearman controlling for log10(tile total UMI)"),
            ("S15j_NonCirc_MP_R2", "Supplementary_Table_S15j_NonCircular_scRNAOnly_GavishMP_R2_Audit.tsv",
             "Strictly non-circular Gavish 36 solid-tumor MP R^2 audit in DepMap grouped solely by 46-tumor scRNA ownership or a-priori pan-TME negative selection (zero DepMap inputs)"),
            ("S15k_Dataset_Role_Matrix", "Supplementary_Table_S15k_Complete_Dataset_Role_and_Leakage_Matrix.tsv",
             "Complete Dataset Role & Leakage Safeguard Matrix across all 13 public data resources"),
            ("S15l_Xenium_BinProp", "Supplementary_Table_S15l_Xenium5K_BinScore_vs_TrueCellProp_GeneThresh.tsv",
             "Xenium 5K (4 organs, 0% overlap) bin-level signature score vs true in-bin parent cell-count proportion across 16/32/56 um and retained-gene thresholds (>=1,>=3,>=5,>=10)"),
            ("S15m_Xenium_BinCoverage", "Supplementary_Table_S15m_Xenium5K_Classified_Bin_Coverage_by_Scale.tsv",
             "Exact classified cell/bin coverage and median cells per bin across SingleCell, 16, 32, and 56 um scales"),
            ("S15n_DesignClass_Provenance", "Supplementary_Table_S15n_DesignClass_Labels_and_Provenance_22Libs_13Studies.tsv",
             "Primary-source Methods provenance and design-class labels across all 22 catalog libraries (460 signatures) and 13 held-out 2020-2026 studies (124 signatures, 14 panels)"),
            ("S15o_DesignClass_WilsonCI", "Supplementary_Table_S15o_DesignClass_Pooled_Failure_and_WilsonCI.tsv",
             "Pooled failure rates and exact 95% Wilson confidence intervals by discovery data type, design class, positive-control tag, cross-tumor variance, and held-out studies"),
        ],
    )


def export_all_docs():
    main_map = {
        1: NM_FIG / "Fig1_Architecture_NegativeSelection_and_Variance.png",
        2: NM_FIG / "Fig2_Task1_Presence_Controls_and_LOD.png",
        3: NM_FIG / "Fig3_All10Ecotypes_and_CE7_TCGA_CN.png",
        4: NM_FIG / "Fig4_Task2_vs_Task3_IndependentCohorts_and_Bladder.png",
        5: NM_FIG / "Fig5_Proteomics_SpatialBinProp_and_Cortex.png",
    }
    ed_map = {
        1: NM_FIG / "ExtendedData_Fig1_Lymphoma_Sarcoma_Spatial2026.png",
        2: NM_FIG / "ExtendedData_Fig2_OverlapBootstrap_and_HeldOutDetails.png",
        3: NM_FIG / "ExtendedData_Fig3_Gavish2023_41MPs_and_Stripping.png",
        4: NM_FIG / "ExtendedData_Fig4_VisiumHD_ROI_and_EmptyTiles.png",
        5: NM_FIG / "ExtendedData_Fig5_Clinical_Confounding_TCGA_IMvigor210_TIDE.png",
        6: NM_FIG / "ExtendedData_Fig6_DREAM_GSE199324_Deep_Validation.png",
        7: NM_FIG / "ExtendedData_Fig7_Unseen54_and_Hierarchical_Fine12.png",
        8: NM_FIG / "ExtendedData_Fig8_GatedRecovery_LOCO_BayesPrism_ICB6.png",
        9: NM_FIG / "ExtendedData_Fig9_xCell_Spillover_and_FineSublineage_Spatial.png",
        10: NM_FIG / "ExtendedData_Fig10_Brain_DLPFC_Diagnostics.png",
    }
    for d in (main_map, ed_map):
        for k, p in d.items():
            assert p.exists() and p.with_suffix(".pdf").exists(), f"Missing figure {p}"

    exp.export_one(
        md_path=NM_DIR / "manuscript_main.md",
        docx_path=NM_DIR / "manuscript_main.docx",
        pdf_path=NM_DIR / "manuscript_main.pdf",
        fig_map=main_map,
        short_header="Liu & Peng — Separating presence, abundance, and state in signature projection",
        is_supp=False,
        double_space=True,
        line_numbers=True,
    )
    exp.export_one(
        md_path=NM_DIR / "supplementary_information.md",
        docx_path=NM_DIR / "supplementary_information.docx",
        pdf_path=NM_DIR / "supplementary_information.pdf",
        fig_map=ed_map,
        short_header="Liu & Peng — Extended Data & Supplementary Information",
        is_supp=True,
        double_space=False,
        line_numbers=False,
    )
    exp.export_one(
        md_path=NM_DIR / "Nature_Portfolio_Reporting_Summary.md",
        docx_path=NM_DIR / "Nature_Portfolio_Reporting_Summary.docx",
        pdf_path=NM_DIR / "Nature_Portfolio_Reporting_Summary.pdf",
        fig_map={},
        short_header="Nature Portfolio Reporting Summary — Liu & Peng (2026)",
        is_supp=True,
        double_space=False,
        line_numbers=False,
    )
    exp.export_one(
        md_path=NM_DIR / "Cover_Letter_Nature_Methods.md",
        docx_path=NM_DIR / "Cover_Letter_Nature_Methods.docx",
        pdf_path=NM_DIR / "Cover_Letter_Nature_Methods.pdf",
        fig_map={},
        short_header="Cover Letter — Nature Methods Analysis (Liu & Peng)",
        is_supp=True,
        double_space=False,
        line_numbers=False,
    )
    print("\n[ALL DONE] NMA v1.0 DOCX, PDF, and Supplementary Data 1–13 packages exported cleanly!")


if __name__ == "__main__":
    build_supplementary_data_13()
    export_all_docs()
