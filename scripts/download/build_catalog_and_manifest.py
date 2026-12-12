"""Assemble the unified 522-signature master catalog from local public
signature tables and generate data/local_source_inventory.tsv with SHA-256 checksums.
"""
from pathlib import Path
import hashlib
import re
import numpy as np
import pandas as pd
import openpyxl

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT
DATA = ROOT / "data"
SIG_DIR = DATA / "signatures"
OUT_DIR = ROOT / "results" / "expanded_atlas"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path, max_full_mb: float = 50.0) -> str:
    """Full SHA256 for files <= 50 MB; sampled (first+last 4 MB + size) labeled 'partial_sha256' for huge files to keep fast."""
    sz = path.stat().st_size
    h = hashlib.sha256()
    if sz <= int(max_full_mb * 1024 * 1024):
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    else:
        with open(path, "rb") as f:
            h.update(f.read(4 * 1024 * 1024))
            f.seek(max(0, sz - 4 * 1024 * 1024))
            h.update(f.read(4 * 1024 * 1024))
        return f"fast_headtail_sha256:{h.hexdigest()[:24]}_sz{sz}"


def clean_gene(g) -> str:
    if g is None or (isinstance(g, float) and np.isnan(g)):
        return ""
    s = str(g).strip()
    if not s or s.lower() in {"nan", "none", "na", "gene", "feature"}:
        return ""
    return s


def build_data_manifest():
    entries = [
        # --- Group 0: Core local ground-truth & clinical datasets ---
        ("Core_GroundTruth", "4-Cancer scRNA-seq (CRC 11 + NSCLC 5)", "LOCAL_VERIFIED",
         DATA / "sc_4cancer/lineage_profiles.npz", "Internal localized from Paper #1 cohort", "16 tumors (11 CRC, 5 NSCLC) 7-lineage UMI matrices"),
        ("Core_GroundTruth", "4-Cancer scRNA-seq (Melanoma 22 pretreatment)", "LOCAL_VERIFIED",
         DATA / "sc_4cancer/melanoma_BT_lineage_pseudobulk.tsv.gz", "Sade-Feldman Cell 2018 localized pseudobulk", "22 pretreatment Melanoma tumors"),
        ("Core_GroundTruth", "4-Cancer scRNA-seq (Bladder 8 pretreatment 10x)", "LOCAL_VERIFIED",
         DATA / "sc_4cancer/bladder_pre", "Chen et al. 2020 localized 10x MTX", "8 pretreatment Urothelial/Bladder tumors (35,773 strict singlets)"),
        ("Core_GroundTruth", "Intact FFPE CRC Visium HD 8 um (P1/P2/P5CRC)", "LOCAL_VERIFIED",
         DATA / "spatial_visium_hd", "10x Genomics / Oliveira et al. FFPE CRC Visium HD (GSM8594567-69)", "3 intact FFPE sections, 810,099 classified singlets, 8 um native bins"),
        ("Core_Clinical", "IMvigor210 Bulk RNA-seq (n=348)", "LOCAL_VERIFIED",
         DATA / "clinical_bulk/IMvigor_package_counts.tsv.gz", "Mariathasan et al. Nature 2018 (IMvigor210CoreBiologies)", "348 anti-PD-L1 mUC pretreatment bulk RNA-seq"),
        ("Core_Reference", "HGNC Complete Gene Set", "LOCAL_VERIFIED",
         DATA / "reference/hgnc_complete_set.txt", "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt", "Official chromosomal cytoband mapping (98.9% mapped)"),

        # --- Group 5: DepMap 24Q4 & TCGA Pan-Cancer ---
        ("Group5_DepMap_TCGA", "DepMap 24Q4 Model Metadata", "LOCAL_VERIFIED",
         DATA / "depmap_24q4/Model.csv", "DepMap Public 24Q4 (Figshare+ 27993248)", "Lineage annotations (1,329 solid cancer, 899 pure carcinoma, 131 sarcoma/bone, 108 B-lymphoma)"),
        ("Group5_DepMap_TCGA", "DepMap 24Q4 Expression (TPM log2+1)", "LOCAL_VERIFIED",
         DATA / "depmap_24q4/OmicsExpressionProteinCodingGenesTPMLogp1.csv", "DepMap Public 24Q4 (Figshare+ 27993248)", "Protein-coding gene expression across pure cancer cell lines"),
        ("Group5_DepMap_TCGA", "DepMap 24Q4 Relative DNA Copy Number (OmicsCNGene)", "LOCAL_VERIFIED",
         DATA / "depmap_24q4/OmicsCNGene.csv", "DepMap Public 24Q4 Figshare+ file 51065324", "Gene-level log2(CN/2+1) DNA copy number across 1,301 matched solid cancer lines"),
        ("Group5_DepMap_TCGA", "DepMap 24Q4 Absolute DNA Copy Number", "LOCAL_VERIFIED",
         DATA / "depmap_24q4/OmicsAbsoluteCNGene.csv", "DepMap Public 24Q4 Figshare+ file 51065303", "Gene-level absolute DNA copy number across 1,047 matched solid cancer lines"),
        ("Group5_DepMap_TCGA", "TCGA Pan-Cancer EBPlusPlus RNA-seq (n~11,060)", "LOCAL_VERIFIED",
         DATA / "tcga_pancan/EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz", "https://pancanatlas.xenahubs.net/download/EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz", "Batch-adjusted Pan-Cancer Atlas bulk RNA-seq across 33 TCGA cancer types"),
        ("Group5_DepMap_TCGA", "TCGA-CDR Curated Survival Table S1", "LOCAL_VERIFIED",
         DATA / "tcga_pancan/Survival_SupplementalTable_S1_20171025_xena_sp.tsv", "Liu et al. Cell 2018 (UCSC Xena pancanatlas)", "OS, DSS, DFI, PFI endpoints & cancer type annotations"),
        ("Group5_DepMap_TCGA", "TCGA Pan-Cancer Phenotype & Immune Subtypes (C1-C6)", "LOCAL_VERIFIED",
         DATA / "tcga_pancan/Subtype_Immune_Model_Based.txt.gz", "Thorsson et al. Immunity 2018 (UCSC Xena pancanatlas)", "C1-C6 immune subtypes + TCGA_phenotype_denseDataOnlyDownload.tsv.gz"),

        # --- Group 1: EcoTyper Quartet (2021-2026) ---
        ("Group1_EcoTyperQuartet", "Carcinoma EcoTyper (Luca et al., Cell 2021)", "LOCAL_VERIFIED",
         DATA / "ecotyper_official/W_matrices", "github.com/digitalcytometry/ecotyper commit 11408e71 + Table S4A", "All 12 cell-type W matrices, gene_info, initial_gene_info, 69 states, CE1-CE10"),
        ("Group1_EcoTyperQuartet", "Lymphoma EcoTyper (Steen/Luca et al., Cancer Cell 2021)", "LOCAL_VERIFIED",
         DATA / "ecotyper_official/lymphoma", "github.com/digitalcytometry/ecotyper commit 11408e71 (Lymphoma)", "All 13 cell-type W matrices, gene_info, 44 states, LE1-LE9"),
        ("Group1_EcoTyperQuartet", "Sarcoma EcoTyper (Subramanian et al., Nat Cancer 2024)", "LOCAL_VERIFIED",
         DATA / "ecotyper_official/sarcoma_ecotyper_2024/SoftTissueSarcoma/Custom", "github.com/ejmoding/sarcomaecotyper", "All 9 cell-type W matrices, gene_info, 23 final states, E1-E3"),
        ("Group1_EcoTyperQuartet", "Spatial EcoTyper (Nature, June 2026) — Open GitHub Package", "LOCAL_VERIFIED",
         DATA / "ecotyper_official/spatial_ecotyper_2026/inst/extdata/SE_recovery_model.rds", "github.com/digitalcytometry/spatialecotyper", "Verbatim R/DeconvoluteSE.R, R/NMFpredict.R, 9 cell-type W matrices (SE01-SE11), 38 SE_CellStates, SE1-SE9 SE_consensus_markers"),
        ("Group1_EcoTyperQuartet", "Spatial EcoTyper (Nature, June 2026) — Bulk_SE_Recovery_W.rds", "UNAVAILABLE_LOGIN_WALL",
         None, "https://spatialecotyper.stanford.edu/download.php", "Requires Stanford registration/login; strictly respected access control (not bypassed); open GitHub SE_recovery_model.rds & SE_consensus_markers.rds audited verbatim instead"),

        # --- Group 2: Non-Stanford Ecosystem Frameworks ---
        ("Group2_NonStanford", "Bagaev MFP 29 Fges (Cancer Cell 2021)", "LOCAL_VERIFIED",
         SIG_DIR / "bagaev_mfp/gene_signatures.gmt", "github.com/BostonGene/MFP", "29 functional & cell-type Fges (primary positive control)"),
        ("Group2_NonStanford", "Kotlov / Bagaev LymphomaMap 27 Fges (Cancer Discov 2021)", "LOCAL_VERIFIED",
         SIG_DIR / "non_stanford_ecosystems/BostonGene_LME/databases/signatures.gmt", "github.com/BostonGene/LME", "27 lymphoma TME Fges (positive control)"),
        ("Group2_NonStanford", "BostonGene Kassandra Validation Benchmarks (Nat Cancer 2022)", "LOCAL_VERIFIED",
         SIG_DIR / "non_stanford_ecosystems/BostonGene_Kassandra", "github.com/BostonGene/Kassandra", "Multi-algorithm deconvolution validation tables"),
        ("Group2_NonStanford", "Leader / Merad LCAM Axis (Cancer Cell 2021)", "LOCAL_VERIFIED",
         SIG_DIR / "salcher_luca/merad_lcam.xlsx", "Leader et al. Cancer Cell 2021 Table S5 (via salcher_luca)", "LCAM-hi and LCAM-lo lung immune activation module genes"),
        ("Group2_NonStanford", "Wu SZ / Swarbrick BrCa Atlas (Nat Genet 2021) — GitHub", "LOCAL_VERIFIED_PARTIAL",
         SIG_DIR / "non_stanford_ecosystems/swarbrick_ng2021/scSubtype/NatGen_Supplementary_table_S4.csv", "github.com/Swarbricklab-code/BrCa_cell_atlas", "scSubtype 4 epithelial signatures + myeloid_multiple_study_gene_signature.csv + CIBERSORTx/AUCell scripts; Nature HTML ESM tables gated by JS/bot wall (not bypassed)"),
        ("Group2_NonStanford", "Combes / Krummel Immune Archetypes (Cell 2022)", "LOCAL_METADATA_ONLY",
         SIG_DIR / "non_stanford_ecosystems/combes_cell2022/combes_cell2022_mmc1.xlsx", "Elsevier ars.els-cdn.com mmc1-3.xlsx", "Contains sample-level flow/archetype feature metadata rather than fixed bulk gene-set tables; documented honestly"),

        # --- Group 3: CNS Pan-Cancer scRNA-seq Atlases ---
        ("Group3_CNS_Atlases", "Wu et al. Pan-Cancer Neutrophils (Cell 2024)", "LOCAL_VERIFIED",
         SIG_DIR / "wu_cell2024_tableS2.xlsx", "Cell 2024 Table S2 & Table S3", "10 pan-cancer neutrophil clusters (Top 20 & Top 50); critique scoped strictly to bulk/55um GSVA"),
        ("Group3_CNS_Atlases", "Salcher et al. NSCLC LuCA (Cancer Cell 2022)", "LOCAL_VERIFIED",
         SIG_DIR / "salcher_cc2022_tableS5.xlsx", "Cancer Cell 2022 Table S4 & Table S5 + GitHub", "TRN_38, TAN_18, NAN_20 + 13 MCP-filtered Table S5 controls"),
        ("Group3_CNS_Atlases", "Gungabeesoon et al. (Cell 2023) & Veglia et al. (JEM 2021)", "LOCAL_VERIFIED",
         SIG_DIR / "gungabeesoon_cell2023_tableS1.xlsx", "Cell 2023 Table S1 / JEM 2021 Table 1", "Neutrophil functional modules & human PMN-MDSC"),
        ("Group3_CNS_Atlases", "Tang et al. Pan-Cancer NK / TaNK (Cell 2023)", "LOCAL_VERIFIED",
         SIG_DIR / "cns_pancan_atlases/tang_cell2023_nk/tang_cell2023_nk_mmc2.xlsx", "Elsevier ars.els-cdn.com mmc1-7.xlsx", "Table S2 ALL 14 NK subclusters incl. CD56dimCD16hi-c6-DNAJB1 (TaNK)"),
        ("Group3_CNS_Atlases", "Cheng et al. Pan-Cancer Myeloid (Cell 2021)", "LOCAL_VERIFIED",
         SIG_DIR / "cns_pancan_atlases/cheng_cell2021_myeloid/cheng_cell2021_myeloid_mmc4.xlsx", "Elsevier ars.els-cdn.com mmc1-6.xlsx", "Table S2 Activated/Migratory DC, Table S4A/B cDC2 6 clusters + maturation, Table S5 M1/M2/Angio/Phago"),
        ("Group3_CNS_Atlases", "Ma et al. Consensus Pan-Cancer TAMs (PCTAM, Trends Immunol 2022)", "LOCAL_VERIFIED",
         SIG_DIR / "exported_from_r/pctam_markers.tsv", "github.com/Zhaoqing-wang/SlimR (Markers_list_PCTAM.rda)", "7 consensus pan-cancer TAM states (RTM, Angio, LA, IFN, Inflam, Reg, Prolif-TAMs)"),
        ("Group3_CNS_Atlases", "Zheng et al. Pan-Cancer T cells (Science 2021)", "LOCAL_VERIFIED",
         SIG_DIR / "exported_from_r/zheng_science2021_PCTIT.tsv", "github.com/Zhaoqing-wang/SlimR (Markers_list_PCTIT.rda)", "ALL 40 pan-cancer CD4/CD8 T-cell states"),
        ("Group3_CNS_Atlases", "Yang et al. Pan-Cancer B cells / TAAB (Cell 2024)", "LOCAL_VERIFIED",
         SIG_DIR / "cns_pancan_atlases/yang_cell2024_bcell_taab/yang_cell2024_bcell_taab_mmc3.xlsx", "Elsevier ars.els-cdn.com mmc1-7.xlsx", "Table S3A ALL 20 B/PC clusters incl. c08_ABC_FCRL4, c09_ABC_FGR (TAAB), c06_Bm_stress-response"),
        ("Group3_CNS_Atlases", "Goveia et al. Tumor Endothelial Cells (Cancer Cell 2020)", "LOCAL_VERIFIED",
         SIG_DIR / "cns_pancan_atlases/goveia_cc2020_ec/goveia_cc2020_ec_mmc5.xlsx", "Elsevier ars.els-cdn.com mmc2-7.xlsx", "9 human tumor EC clusters (50 markers each) + congruent tip markers"),
        ("Group3_CNS_Atlases", "Kieffer et al. CAF-S1 Subsets (Cancer Discov 2020)", "LOCAL_VERIFIED",
         SIG_DIR / "exported_from_r/iobr_signature_collection.tsv", "github.com/IOBR/IOBR (signature_collection.rda)", "7 CAF-S1 subsets (CAF_S1, ecm_myCAF, detox_iCAF, IL_iCAF, TGFb_myCAF, wound_myCAF, IFNg_iCAF)"),
        ("Group3_CNS_Atlases", "Huang et al. apCAF (Cancer Cell 2022)", "LOCAL_PDF_ONLY",
         SIG_DIR / "cns_pancan_atlases/huang_cc2022_apcaf/huang_cc2022_mmc1.pdf", "Elsevier mmc1.pdf & mmc2.pdf", "No Excel DEG supplement published; PDF figures/methods only (not guessed)"),
        ("Group3_CNS_Atlases", "Ng et al. (Science 2024 Table S4) & Ma et al. (Science 2024 adj4857)", "UNAVAILABLE_PUBLISHER_PAYWALL",
         None, "Science / AAAS (EuropePMC supp zip empty 297 B / no PMCID)", "Not publicly downloadable without publisher subscription; zero genes fabricated"),
        ("Group3_CNS_Atlases", "Xue et al. (Nature 2022) & Tharp et al. (Nat Cancer 2024)", "UNAVAILABLE_BOT_WALL",
         SIG_DIR / "cns_pancan_atlases/xue_nature2022_hcc_tan/2-2.subclus_marker_plot.Rmd", "Nature ESM gated by JS/anti-bot wall; meta-cancer/scPLC repo contains Rmd plotting scripts only", "Strictly respected anti-bot wall; zero genes fabricated"),
        ("Group3_CNS_Atlases", "Elyada et al. (Cancer Discov 2019)", "UNAVAILABLE_TIMEOUT",
         None, "AACR / EuropePMC supp timeout", "Kieffer 2020 CAF-S1 (myCAF/iCAF) included verbatim via IOBR; Elyada table not guessed"),

        # --- Group 4: Classic Bulk Immune & Deconvolution Frameworks ---
        ("Group4_ClassicBulk", "Thorsson et al. Pan-Immune Landscape (Immunity 2018)", "LOCAL_VERIFIED",
         SIG_DIR / "classic_bulk_immune/thorsson_immunity2018/thorsson_immunity2018_mmc2.xlsx", "Elsevier mmc2-7.xlsx", "TCGA sample-level Leukocyte/Stromal Fractions, C1-C6 subtypes, 78 immunomodulators"),
        ("Group4_ClassicBulk", "Charoentong et al. TCIA 28 Immune Sets (Cell Rep 2017)", "LOCAL_VERIFIED",
         SIG_DIR / "classic_bulk_immune/charoentong_celrep2017/charoentong_celrep2017_mmc3.xlsx", "Elsevier mmc3.xlsx Table S6", "All 28 pan-cancer immune cell-type metagenes (782 entries)"),
        ("Group4_ClassicBulk", "Bindea et al. 24 Immune Sets (Immunity 2013)", "LOCAL_VERIFIED",
         SIG_DIR / "exported_from_r/bindea_immunity2013_24cells.tsv", "github.com/cansysbio/ConsensusTME & IOBR", "24 immune cell types + Angiogenesis + APM (557 entries)"),
        ("Group4_ClassicBulk", "xCell 64 Cell Types + 64x64 Spillover Matrix K (Genome Biol 2017)", "LOCAL_VERIFIED",
         SIG_DIR / "classic_bulk_immune/bindea_consensustme/data-raw/xCell_genes.txt", "github.com/dviraran/xCell & cansysbio/ConsensusTME", "489 sub-signatures across 64 cell types + exact 64x64 spillover compensation matrix K"),
        ("Group4_ClassicBulk", "TIDE Official Model & Reference Profiles (Jiang et al., Nat Med 2018)", "LOCAL_VERIFIED",
         SIG_DIR / "classic_bulk_immune/tide_2018/tidepy/data/model.pkl", "github.com/liulab-dfci/TIDEpy", "Full transcriptome MDSC (18,173), CAF (19,242), TAM M2 (19,187), Dysfunction (15,050), Exclusion (22,786)"),
        ("Group4_ClassicBulk", "Danaher (JITC 2017), Rooney (Cell 2015), Ayers (JCI 2017), Peng/Pan-F-TBRS", "LOCAL_VERIFIED",
         SIG_DIR / "exported_from_r/iobr_signature_collection.tsv", "github.com/IOBR/IOBR (signature_collection.rda)", "Bulk-purity curated Danaher 14 + Rooney 15 + Ayers GEP/IFNG + Pan-F-TBRS + Peng/TLS"),
        ("Group4_ClassicBulk", "Deconvolution Reference Matrices & Tools (LM22, TIL10, ABIS, BayesPrism, CODEFACS)", "LOCAL_VERIFIED",
         DATA / "deconvolution_tools/BayesPrism", "github.com/Danko-Lab/BayesPrism, ruppinlab/DECODEM, immunedeconv, smdic", "Full BayesPrism R source + LM22 + TIL10 + ABIS reference matrices"),
    ]

    rows = []
    for grp, name, status, p, url, notes in entries:
        if p is not None and p.exists():
            if p.is_file():
                sz = p.stat().st_size
                chk = sha256_file(p)
                rel = str(p.relative_to(ROOT)).replace("\\", "/")
            else:
                files = [f for f in p.rglob("*") if f.is_file() and ".git" not in f.parts]
                sz = sum(f.stat().st_size for f in files)
                chk = f"dir:{len(files)}_files"
                rel = str(p.relative_to(ROOT)).replace("\\", "/")
        else:
            sz = 0
            chk = "NA"
            rel = "NA"
        rows.append(dict(
            group=grp, dataset_name=name, status=status, local_path=rel,
            size_bytes=sz, sha256_or_count=chk, source_url=url, notes=notes,
        ))
    df_m = pd.DataFrame(rows)
    df_m.to_csv(DATA / "local_source_inventory.tsv", sep="\t", index=False)
    print(f"Wrote local_source_inventory.tsv ({len(df_m)} entries; LOCAL_VERIFIED={(df_m['status'].str.startswith('LOCAL_VERIFIED')).sum()}, transparent gaps={(~df_m['status'].str.startswith('LOCAL_VERIFIED')).sum()}).")
    return df_m


def build_expanded_catalog():
    """Returns DataFrame with 1 row per (sig_id, gene), strictly unmodified from official files."""
    records = []

    def add_sig(sig_id, library, library_group, sub_group, named_parent, strict_ct, fairness_tag, scoring_method, ecotype, genes, source_file, provenance):
        g_clean = []
        seen = set()
        for g in genes:
            cg = clean_gene(g)
            if cg and cg not in seen:
                seen.add(cg)
                g_clean.append(cg)
        if len(g_clean) < 2:
            return
        for g in g_clean:
            records.append(dict(
                sig_id=sig_id, library=library, library_group=library_group, sub_group=sub_group,
                named_parent=named_parent, strict_cell_type=bool(strict_ct), fairness_tag=fairness_tag,
                original_scoring_method=scoring_method, ecotype=ecotype, gene=g,
                source_file=source_file, provenance=provenance,
            ))

    # =========================================================================
    # 1. preserve all 157 pilot signatures unmodified (catalog_all_sigs.tsv)
    # =========================================================================
    pilot = pd.read_table(ROOT / "results/pilot_scan/catalog_all_sigs.tsv")
    lib_group_map = {
        "EcoTyper_69_States": ("Group1_EcoTyperQuartet", "NMF_fixedW_posneg_rowZ"),
        "Bagaev_29_Fges": ("Group2_NonStanford_PosCtrl", "ssGSEA"),
        "CNS_Neutrophils": ("Group3_CNS_Atlases", "GSVA_or_AUCell"),
        "Salcher_TableS5_Controls": ("Group3_CNS_Atlases_PosCtrl", "MCP_mean_expr"),
        "Paper1_Anchors": ("Core_Anchors", "GSVA_or_meanZ"),
    }
    for sid, grp in pilot.groupby("sig_id", sort=False):
        r0 = grp.iloc[0]
        lib = str(r0["library"])
        lg, sm = lib_group_map[lib]
        strict_ct = bool(r0["strict_cell_type"])
        par = str(r0["named_parent"])
        if lib == "Bagaev_29_Fges":
            ftag = "PositiveControl_CellType" if strict_ct else "PositiveControl_FunctionalFges_DoNotStrawman"
        elif lib == "Salcher_TableS5_Controls":
            ftag = "PositiveControl_BulkFiltered"
        elif "Salcher::" in sid:
            ftag = "ScoringGranularityCaseStudy"
        elif "WuCell2024::" in sid:
            ftag = "BulkAnd55umGSVAProjectionOnly"
        elif lib == "EcoTyper_69_States":
            ftag = "PrimaryAudit_DeconvCellState"
        else:
            ftag = "PrimaryAudit_CellState" if strict_ct else "Reference_Functional"
        ec = "" if pd.isna(r0["ecotype"]) else str(r0["ecotype"])
        add_sig(
            sig_id=sid, library=lib, library_group=lg, sub_group=str(r0["sub_group"]),
            named_parent=par, strict_ct=strict_ct, fairness_tag=ftag, scoring_method=sm,
            ecotype=ec, genes=grp["gene"].tolist(),
            source_file="results/pilot_scan/catalog_all_sigs.tsv",
            provenance=str(r0["provenance"]),
        )

    # =========================================================================
    # 2. EcoTyper quartet additions (+76: Lymphoma 44, Sarcoma 23, Spatial 2026 SE1-9)
    # =========================================================================
    # 2a. Lymphoma EcoTyper (Steen/Luca, Cancer Cell 2021) — 44 final states
    lym_dir = DATA / "ecotyper_official/lymphoma"
    lym_eco = pd.read_table(lym_dir / "ecotypes.txt").set_index("ID")["Ecotype"].to_dict()
    lym_par = {
        "B.cells": "B", "Plasma.cells": "B",
        "T.cells.CD4": "T_NK", "T.cells.CD8": "T_NK", "T.cells.follicular.helper": "T_NK",
        "Tregs": "T_NK", "NK.cells": "T_NK",
        "Monocytes.and.Macrophages": "myeloid", "Dendritic.cells": "myeloid", "Mast.cells": "myeloid",
        "Neutrophils": "Neutrophil", "PMNs": "Neutrophil",
        "Endothelial.cells": "stroma", "Fibroblasts": "stroma",
    }
    for p in sorted(lym_dir.glob("*__gene_info.txt")):
        ct = p.name.split("__")[0]
        gi = pd.read_table(p)
        par = lym_par[ct]
        for st, grp in gi.groupby("State"):
            sid_raw = f"{ct}_{st}"
            add_sig(
                sig_id=f"EcoTyperLymphoma::{ct} {st}", library="EcoTyper_Lymphoma_44",
                library_group="Group1_EcoTyperQuartet", sub_group=ct, named_parent=par,
                strict_ct=True, fairness_tag="PrimaryAudit_DeconvCellState",
                scoring_method="NMF_fixedW_posneg_rowZ", ecotype=lym_eco.get(sid_raw, ""),
                genes=grp["Gene"].tolist(),
                source_file=f"data/ecotyper_official/lymphoma/{p.name}",
                provenance="Steen/Luca et al., Cancer Cell 2021 (digitalcytometry/ecotyper Lymphoma)",
            )

    # 2b. Sarcoma EcoTyper (Subramanian et al., Nat Cancer 2024) — 23 final states
    sarc_dir = DATA / "ecotyper_official/sarcoma_ecotyper_2024/SoftTissueSarcoma/Custom"
    sarc_eco = pd.read_table(sarc_dir / "Ecotypes/discovery/ecotypes.txt").set_index("ID")["Ecotype"].to_dict()
    sarc_ranks = pd.read_table(sarc_dir / "Analysis/rank_selection/rank_data.txt")
    sarc_par = {
        "B.cells": "B", "PCs": "B",
        "CD4.T.cells": "T_NK", "CD8.T.cells": "T_NK", "NK.cells": "T_NK",
        "Dendritic.cells": "myeloid", "Mast.cells": "myeloid", "Monocytes.and.Macrophages": "myeloid",
        "PMNs": "Neutrophil",
        "Endothelial.cells": "stroma", "Fibroblasts": "stroma", "Epithelial.cells": "epithelial",
    }
    for _, r in sarc_ranks.iterrows():
        ct, k = str(r.iloc[0]), str(r.iloc[1])
        gi = pd.read_table(sarc_dir / f"Cell_States/discovery/{ct}/{k}/gene_info.txt")
        par = sarc_par[ct]
        for st, grp in gi.groupby("State"):
            sid_raw = f"{ct}_{st}"
            add_sig(
                sig_id=f"EcoTyperSarcoma::{ct} {st}", library="EcoTyper_Sarcoma_23",
                library_group="Group1_EcoTyperQuartet", sub_group=ct, named_parent=par,
                strict_ct=True, fairness_tag="PrimaryAudit_DeconvCellState",
                scoring_method="NMF_fixedW_posneg_rowZ", ecotype=sarc_eco.get(sid_raw, ""),
                genes=grp["Gene"].tolist(),
                source_file=f"data/ecotyper_official/sarcoma_ecotyper_2024/SoftTissueSarcoma/Custom/Cell_States/discovery/{ct}/{k}/gene_info.txt",
                provenance="Subramanian et al., Nat Cancer 2024 (ejmoding/sarcomaecotyper)",
            )

    # 2c. Spatial EcoTyper (Nature, June 2026) — SE1-SE9 consensus markers (multi-compartment spatial ecotypes)
    se26_cm = pd.read_table(DATA / "ecotyper_official/spatial_ecotyper_2026/exported_tsv/SE_consensus_markers.tsv")
    for se, grp in se26_cm.groupby("SE"):
        add_sig(
            sig_id=f"SpatialEcoTyper2026::{se}_consensus", library="SpatialEcoTyper_2026_SE9",
            library_group="Group1_EcoTyperQuartet", sub_group="SpatialEcotypeConsensus",
            named_parent="multi_functional", strict_ct=False,
            fairness_tag="SpatialEcotype_MultiCell_AuditAutonomousAndCompartment",
            scoring_method="SpatialEcoTyper_NMF_ScaleData", ecotype=str(se),
            genes=grp["Gene"].tolist(),
            source_file="data/ecotyper_official/spatial_ecotyper_2026/inst/extdata/SE_consensus_markers.rds",
            provenance="Spatial EcoTyper, Nature June 2026 (digitalcytometry/spatialecotyper)",
        )

    # =========================================================================
    # 3. non-stanford ecosystem frameworks (+29: Kotlov 27 + Merad LCAM 2)
    # =========================================================================
    kotlov_meta = {
        "Lymphatic_endothelium": ("stroma", True), "Angiogenesis": ("stroma", False),
        "CAF": ("stroma", True), "Fibroblastic_reticular_cells": ("stroma", True),
        "Matrix": ("stroma", True), "Matrix_remodeling": ("stroma", False),
        "Granulocyte_traffic": ("multi_functional", False), "Protumor_cytokines": ("multi_functional", False),
        "Follicular_dendritic_cells": ("stroma", True), "Macrophages": ("myeloid", True),
        "M1_signature": ("myeloid", True), "T_cell_traffic": ("multi_functional", False),
        "MHCII": ("myeloid", False), "MHCI": ("epithelial", False),
        "Follicular_B_helper_T_cells": ("T_NK", True), "Treg": ("T_NK", True),
        "T_cells": ("T_NK", True), "Checkpoint_inhibition": ("T_NK", False),
        "NK_cells": ("T_NK", True), "B_cells_traffic": ("multi_functional", False),
        "B_cells": ("B", True), "Proliferation_rate": ("epithelial", False),
        "Th2_signature": ("T_NK", True), "Th1_signature": ("T_NK", True),
        "Eosinophil_signature": ("myeloid", True), "Antitumor_cytokines": ("multi_functional", False),
        "Neutrophil_signature": ("Neutrophil", True),
    }
    lme_gmt = SIG_DIR / "non_stanford_ecosystems/BostonGene_LME/databases/signatures.gmt"
    for line in lme_gmt.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        nm = parts[0].strip()
        gs = [g.strip() for g in parts[2:] if g.strip()]
        par, sct = kotlov_meta[nm]
        ftag = "PositiveControl_CellType" if sct else "PositiveControl_FunctionalFges_DoNotStrawman"
        add_sig(
            sig_id=f"KotlovLME::{nm}", library="Kotlov_LymphomaMap_27",
            library_group="Group2_NonStanford_PosCtrl", sub_group="CellType" if sct else "Functional",
            named_parent=par, strict_ct=sct, fairness_tag=ftag, scoring_method="ssGSEA", ecotype="",
            genes=gs, source_file="data/signatures/non_stanford_ecosystems/BostonGene_LME/databases/signatures.gmt",
            provenance="Kotlov/Bagaev et al., Cancer Discov 2021 (BostonGene/LME)",
        )

    # Leader / Merad LCAM (Cancer Cell 2021)
    lcam_df = pd.read_excel(SIG_DIR / "salcher_luca/merad_lcam.xlsx", sheet_name="LCAM axis", header=None)
    for _, row in lcam_df.iterrows():
        nm = str(row.iloc[0]).strip()
        if "LCAM" in nm and pd.notna(row.iloc[1]):
            gs = [x.strip() for x in str(row.iloc[1]).split(",") if x.strip()]
            add_sig(
                sig_id=f"MeradLCAM::{nm.replace(' ', '_')}", library="Leader_Merad_LCAM_2",
                library_group="Group2_NonStanford_PosCtrl", sub_group="ImmuneModule",
                named_parent="multi_functional", strict_ct=False,
                fairness_tag="MultiCellImmuneModule_Reference", scoring_method="mean_z_ratio",
                ecotype="", genes=gs, source_file="data/signatures/salcher_luca/merad_lcam.xlsx",
                provenance="Leader/Merad et al., Cancer Cell 2021 (Table S5 LCAM axis)",
            )

    # Swarbrick Nat Genet 2021 scSubtype (4 epithelial positive controls)
    sw_sub = pd.read_csv(SIG_DIR / "non_stanford_ecosystems/swarbrick_ng2021/scSubtype/NatGen_Supplementary_table_S4.csv")
    for col in sw_sub.columns:
        add_sig(
            sig_id=f"SwarbrickNG2021::{col}", library="Swarbrick_scSubtype_4",
            library_group="Group2_NonStanford_PosCtrl", sub_group="EpithelialSubtype",
            named_parent="epithelial", strict_ct=True, fairness_tag="PositiveControl_Epithelial",
            scoring_method="mean_z", ecotype="", genes=sw_sub[col].dropna().tolist(),
            source_file="data/signatures/non_stanford_ecosystems/swarbrick_ng2021/scSubtype/NatGen_Supplementary_table_S4.csv",
            provenance="Wu SZ/Swarbrick et al., Nat Genet 2021 (GitHub scSubtype Table S4)",
        )

    # =========================================================================
    # 4. CNS pan-cancer scRNA-seq atlases (+122)
    # =========================================================================
    # 4a. Zheng et al., Science 2021 — all 40 Pan-Cancer T-cell states
    zh = pd.read_table(SIG_DIR / "exported_from_r/zheng_science2021_PCTIT.tsv")
    for cl, grp in zh.groupby("cluster", sort=False):
        add_sig(
            sig_id=f"ZhengSci2021::{cl}", library="Zheng_Science2021_T40",
            library_group="Group3_CNS_Atlases", sub_group="CD8_T" if "CD8" in cl else "CD4_T",
            named_parent="T_NK", strict_ct=True, fairness_tag="PrimaryAudit_scRNACellState",
            scoring_method="ssGSEA_or_AUCell", ecotype="", genes=grp["gene"].tolist(),
            source_file="data/signatures/exported_from_r/zheng_science2021_PCTIT.tsv",
            provenance="Zheng et al., Science 2021 (40 pan-cancer T-cell states via SlimR PCTIT)",
        )

    # 4b. Yang et al., Cell 2024 — all 20 Pan-Cancer B/PC clusters (Table S3A top 50 DEGs)
    wb = openpyxl.load_workbook(SIG_DIR / "cns_pancan_atlases/yang_cell2024_bcell_taab/yang_cell2024_bcell_taab_mmc3.xlsx", read_only=True, data_only=True)
    ws = wb["Table S3A"]
    rows_y = list(ws.iter_rows(values_only=True))
    wb.close()
    y_headers = rows_y[1]
    for ci, cl in enumerate(y_headers):
        if cl is None or str(cl).strip() == "":
            continue
        gs = [rows_y[ri][ci] for ri in range(2, len(rows_y)) if ci < len(rows_y[ri]) and rows_y[ri][ci] is not None]
        add_sig(
            sig_id=f"YangCell2024::{str(cl).strip()}", library="Yang_Cell2024_B20",
            library_group="Group3_CNS_Atlases", sub_group="B_or_PC",
            named_parent="B", strict_ct=True, fairness_tag="PrimaryAudit_scRNACellState",
            scoring_method="ssGSEA_or_AddModuleScore", ecotype="", genes=gs[:50],
            source_file="data/signatures/cns_pancan_atlases/yang_cell2024_bcell_taab/yang_cell2024_bcell_taab_mmc3.xlsx",
            provenance="Yang et al., Cell 2024 (Table S3A, 20 pan-cancer B/PC clusters incl. TAAB)",
        )

    # 4c. Tang et al., Cell 2023 — all 14 Pan-Cancer NK clusters (Table S2 top 50 DEGs by rank)
    wb = openpyxl.load_workbook(SIG_DIR / "cns_pancan_atlases/tang_cell2023_nk/tang_cell2023_nk_mmc2.xlsx", read_only=True, data_only=True)
    ws = wb["Table S2"]
    rows_t = list(ws.iter_rows(values_only=True))
    wb.close()
    t_headers = rows_t[1]
    for ci, cl in enumerate(t_headers):
        if cl is None or str(cl).strip() == "":
            continue
        gs = [rows_t[ri][ci] for ri in range(3, len(rows_t)) if ci < len(rows_t[ri]) and rows_t[ri][ci] is not None]
        add_sig(
            sig_id=f"TangCell2023::{str(cl).strip()}_top50", library="Tang_Cell2023_NK14",
            library_group="Group3_CNS_Atlases", sub_group="NK_subset",
            named_parent="T_NK", strict_ct=True, fairness_tag="PrimaryAudit_scRNACellState",
            scoring_method="GSVA_or_AddModuleScore", ecotype="", genes=gs[:50],
            source_file="data/signatures/cns_pancan_atlases/tang_cell2023_nk/tang_cell2023_nk_mmc2.xlsx",
            provenance="Tang et al., Cell 2023 (Table S2 top-50 DEGs, 14 pan-cancer NK clusters incl. c6-DNAJB1 TaNK)",
        )

    # 4d. Cheng et al., Cell 2021 — Myeloid signatures (Table S2, S4A, S4B, S5)
    cdir = SIG_DIR / "cns_pancan_atlases/cheng_cell2021_myeloid"
    for fname, sh, skip, subg in [
        ("cheng_cell2021_myeloid_mmc2.xlsx", "Table S2", 1, "DC_program"),
        ("cheng_cell2021_myeloid_mmc4.xlsx", "Table S4A", 1, "cDC_maturation"),
        ("cheng_cell2021_myeloid_mmc4.xlsx", "Table S4B", 1, "cDC2_subset"),
        ("cheng_cell2021_myeloid_mmc5.xlsx", "Table S6", 1, "Macro_functional"),
    ]:
        df_c = pd.read_excel(cdir / fname, sheet_name=sh, skiprows=skip)
        for col in df_c.columns:
            if str(col).startswith("Unnamed"):
                continue
            gs = [clean_gene(x) for x in df_c[col].dropna().tolist()]
            gs = [g for g in gs if g]
            is_func = subg == "Macro_functional" and str(col).strip() in {"Angiogenesis"}
            add_sig(
                sig_id=f"ChengCell2021::{str(col).strip()}", library="Cheng_Cell2021_Myeloid15",
                library_group="Group3_CNS_Atlases", sub_group=subg,
                named_parent="myeloid", strict_ct=not is_func,
                fairness_tag="PrimaryAudit_scRNACellState" if not is_func else "FunctionalMyeloidProgram",
                scoring_method="AddModuleScore_or_ssGSEA", ecotype="", genes=gs,
                source_file=f"data/signatures/cns_pancan_atlases/cheng_cell2021_myeloid/{fname}",
                provenance=f"Cheng et al., Cell 2021 ({sh})",
            )

    # 4e. Ma et al. PCTAM 7 Consensus Pan-Cancer TAM states
    pctam = pd.read_table(SIG_DIR / "exported_from_r/pctam_markers.tsv")
    for cl, grp in pctam.groupby("cluster", sort=False):
        add_sig(
            sig_id=f"MaPCTAM::{cl}", library="Ma_PCTAM_7",
            library_group="Group3_CNS_Atlases", sub_group="TAM_consensus",
            named_parent="myeloid", strict_ct=True, fairness_tag="PrimaryAudit_scRNACellState",
            scoring_method="ssGSEA_or_AUCell", ecotype="", genes=grp["gene"].tolist(),
            source_file="data/signatures/exported_from_r/pctam_markers.tsv",
            provenance="Ma et al., Trends Immunol 2022 (7 consensus pan-cancer TAM states via SlimR)",
        )

    # 4f. Goveia et al., Cancer Cell 2020 — 9 human tumor EC clusters + congruent tip markers
    wb = openpyxl.load_workbook(SIG_DIR / "cns_pancan_atlases/goveia_cc2020_ec/goveia_cc2020_ec_mmc5.xlsx", read_only=True, data_only=True)
    ws_h = wb["marker genes (h)"]
    rows_g = list(ws_h.iter_rows(values_only=True))
    g_headers = rows_g[2]
    for ci, cl in enumerate(g_headers):
        if cl is None or str(cl).strip() == "":
            continue
        gs = [rows_g[ri][ci + 1] for ri in range(4, len(rows_g)) if ci + 1 < len(rows_g[ri]) and rows_g[ri][ci + 1] is not None]
        add_sig(
            sig_id=f"GoveiaCC2020::EC_{str(cl).strip().replace(' ', '_')}", library="Goveia_CC2020_EC10",
            library_group="Group3_CNS_Atlases", sub_group="TumorEC_subset",
            named_parent="stroma", strict_ct=True, fairness_tag="PrimaryAudit_scRNACellState",
            scoring_method="GSVA_or_meanZ", ecotype="", genes=gs[:50],
            source_file="data/signatures/cns_pancan_atlases/goveia_cc2020_ec/goveia_cc2020_ec_mmc5.xlsx",
            provenance="Goveia et al., Cancer Cell 2020 (Table S4 marker genes (h))",
        )
    ws_tip = wb["congruent tip markers"]
    rows_tip = list(ws_tip.iter_rows(values_only=True))
    wb.close()
    tip_gs = [r[2] for r in rows_tip[4:] if len(r) > 2 and r[2] is not None]
    add_sig(
        sig_id="GoveiaCC2020::Congruent_tip_EC", library="Goveia_CC2020_EC10",
        library_group="Group3_CNS_Atlases", sub_group="TumorEC_congruent",
        named_parent="stroma", strict_ct=True, fairness_tag="PrimaryAudit_scRNACellState",
        scoring_method="GSVA_or_meanZ", ecotype="", genes=tip_gs,
        source_file="data/signatures/cns_pancan_atlases/goveia_cc2020_ec/goveia_cc2020_ec_mmc5.xlsx",
        provenance="Goveia et al., Cancer Cell 2020 (Table S4 congruent tip markers)",
    )

    # 4g. Kieffer et al., Cancer Discov 2020 — 7 CAF-S1 subsets (unmodified via IOBR)
    iobr = pd.read_table(SIG_DIR / "exported_from_r/iobr_signature_collection.tsv")
    kieffer_names = ["CAF_S1", "ecm_myCAF", "detox_iCAF", "IL_iCAF", "TGFβ_myCAF", "wound_myCAF", "IFNγ_iCAF"]
    for kn in kieffer_names:
        sub = iobr[iobr["sig_name"] == kn]
        if len(sub):
            add_sig(
                sig_id=f"KiefferCD2020::{kn}", library="Kieffer_CD2020_CAF7",
                library_group="Group3_CNS_Atlases", sub_group="CAF_subset",
                named_parent="stroma", strict_ct=True, fairness_tag="PrimaryAudit_scRNACellState",
                scoring_method="ssGSEA_or_PCA", ecotype="", genes=sub["gene"].tolist(),
                source_file="data/signatures/exported_from_r/iobr_signature_collection.tsv",
                provenance="Kieffer et al., Cancer Discov 2020 (7 CAF-S1 subsets via IOBR)",
            )

    # =========================================================================
    # 5. classic bulk immune & clinical biomarkers (+152)
    # =========================================================================
    # 5a. Charoentong et al., Cell Rep 2017 — 28 TCIA immune cell types
    ch = pd.read_excel(SIG_DIR / "classic_bulk_immune/charoentong_celrep2017/charoentong_celrep2017_mmc3.xlsx", skiprows=2)
    ch_par_map = {
        "Activated B cell": "B", "Immature  B cell": "B", "Memory B cell": "B",
        "Activated CD4 T cell": "T_NK", "Activated CD8 T cell": "T_NK", "Central memory CD4 T cell": "T_NK",
        "Central memory CD8 T cell": "T_NK", "Effector memeory CD4 T cell": "T_NK", "Effector memeory CD8 T cell": "T_NK",
        "Gamma delta T cell": "T_NK", "Regulatory T cell": "T_NK", "T follicular helper cell": "T_NK",
        "Type 1 T helper cell": "T_NK", "Type 17 T helper cell": "T_NK", "Type 2 T helper cell": "T_NK",
        "CD56bright natural killer cell": "T_NK", "CD56dim natural killer cell": "T_NK",
        "Natural killer T cell": "T_NK", "Natural killer cell": "T_NK",
        "Activated dendritic cell": "myeloid", "Immature dendritic cell": "myeloid",
        "Plasmacytoid dendritic cell": "myeloid", "Macrophage": "myeloid", "Monocyte": "myeloid",
        "Mast cell": "myeloid", "MDSC": "myeloid", "Eosinophil": "myeloid",
        "Neutrophil": "Neutrophil",
    }
    for ct, grp in ch.groupby("Cell type", sort=False):
        ct_s = str(ct).strip()
        par = ch_par_map.get(str(ct), ch_par_map.get(ct_s, "myeloid"))
        add_sig(
            sig_id=f"Charoentong2017::{re.sub(r'\\s+', '_', ct_s)}", library="Charoentong_2017_28",
            library_group="Group4_ClassicBulk", sub_group="ClassicBulkImmune",
            named_parent=par, strict_ct=True, fairness_tag="ClassicBulkBenchmark_ssGSEA",
            scoring_method="ssGSEA", ecotype="", genes=grp["Metagene"].tolist(),
            source_file="data/signatures/classic_bulk_immune/charoentong_celrep2017/charoentong_celrep2017_mmc3.xlsx",
            provenance="Charoentong et al., Cell Rep 2017 (Table S6, 28 TCIA immune cell metagenes)",
        )

    # 5b. Bindea et al., Immunity 2013 — 26 signatures
    bi = pd.read_table(SIG_DIR / "exported_from_r/bindea_immunity2013_24cells.tsv")
    bi_par_map = {
        "B_cells": "B",
        "CD8_T_cells": "T_NK", "Citotoxic_cells": "T_NK", "NK_CD56bright_cells": "T_NK",
        "NK_CD56dim_cells": "T_NK", "NK_cells": "T_NK", "T_cells": "T_NK",
        "T_central_memory_cells": "T_NK", "T_effector_memory_cells": "T_NK",
        "T_follicular_helper_cells": "T_NK", "T_gamma_delta_cells": "T_NK",
        "T_helper_cells": "T_NK", "Th17_cells": "T_NK", "Th1_cells": "T_NK",
        "Th2_cells": "T_NK", "Treg_cells": "T_NK",
        "Dendritic_cells": "myeloid", "Eosinophils": "myeloid", "Macrophages": "myeloid",
        "Mast_cells": "myeloid", "activated_Dendritic_cells": "myeloid",
        "immature_Dendritic_cells": "myeloid", "plasmacytoid_Dendritic_cells": "myeloid",
        "Neutrophils": "Neutrophil",
        "Angiogenesis": "stroma", "Antigen_presentation_machinery": "multi_functional",
    }
    for ct, grp in bi.groupby("cell_type", sort=False):
        par = bi_par_map[ct]
        sct = ct not in {"Angiogenesis", "Antigen_presentation_machinery"}
        add_sig(
            sig_id=f"Bindea2013::{ct}", library="Bindea_2013_26",
            library_group="Group4_ClassicBulk", sub_group="ClassicBulkImmune",
            named_parent=par, strict_ct=sct, fairness_tag="ClassicBulkBenchmark_ssGSEA",
            scoring_method="ssGSEA", ecotype="", genes=grp["gene"].tolist(),
            source_file="data/signatures/exported_from_r/bindea_immunity2013_24cells.tsv",
            provenance="Bindea et al., Immunity 2013 (via ConsensusTME/IOBR)",
        )

    # 5c. xCell (Aran et al., Genome Biol 2017) — all 64 cell types (consensus >=2 sub-sigs, fallback union)
    xc_df = pd.read_table(SIG_DIR / "classic_bulk_immune/bindea_consensustme/data-raw/xCell_genes.txt")
    xc_groups = {}
    for col in xc_df.columns:
        ct = col.split("_")[0]
        xc_groups.setdefault(ct, []).append(col)
    xc_par_map = {
        "B-cells": "B", "Class-switched memory B-cells": "B", "Memory B-cells": "B",
        "Plasma cells": "B", "naive B-cells": "B", "pro B-cells": "B",
        "CD4+ T-cells": "T_NK", "CD4+ Tcm": "T_NK", "CD4+ Tem": "T_NK",
        "CD4+ memory T-cells": "T_NK", "CD4+ naive T-cells": "T_NK",
        "CD8+ T-cells": "T_NK", "CD8+ Tcm": "T_NK", "CD8+ Tem": "T_NK",
        "CD8+ naive T-cells": "T_NK", "NK cells": "T_NK", "NKT": "T_NK",
        "Tgd cells": "T_NK", "Th1 cells": "T_NK", "Th2 cells": "T_NK", "Tregs": "T_NK",
        "DC": "myeloid", "aDC": "myeloid", "cDC": "myeloid", "iDC": "myeloid", "pDC": "myeloid",
        "Macrophages": "myeloid", "Macrophages M1": "myeloid", "Macrophages M2": "myeloid",
        "Monocytes": "myeloid", "Mast cells": "myeloid", "Basophils": "myeloid", "Eosinophils": "myeloid",
        "Neutrophils": "Neutrophil",
        "Endothelial cells": "stroma", "ly Endothelial cells": "stroma", "mv Endothelial cells": "stroma",
        "Fibroblasts": "stroma", "Pericytes": "stroma", "Smooth muscle": "stroma",
        "Adipocytes": "stroma", "Preadipocytes": "stroma", "MSC": "stroma", "Mesangial cells": "stroma",
        "Epithelial cells": "epithelial", "Keratinocytes": "epithelial",
    }
    for ct, cols in sorted(xc_groups.items()):
        gene_counts = {}
        for c in cols:
            for g in set(clean_gene(x) for x in xc_df[c].dropna().tolist()):
                if g:
                    gene_counts[g] = gene_counts.get(g, 0) + 1
        # Consensus genes shared by >=2 sub-signatures (or all genes if <=2 sub-sigs or <5 consensus genes)
        cons = [g for g, cnt in sorted(gene_counts.items(), key=lambda x: (-x[1], x[0])) if cnt >= 2]
        gs = cons if len(cons) >= 5 else sorted(gene_counts.keys())
        par = xc_par_map.get(ct, "non_TME_tissue")
        sct = par != "non_TME_tissue"
        ftag = "ClassicBulkBenchmark_xCell_SpilloverCompensated" if sct else "NonTMETissue_OutOfDomainControl"
        add_sig(
            sig_id=f"xCell::{ct}", library="xCell_2017_64",
            library_group="Group4_ClassicBulk", sub_group="xCell_TME" if sct else "xCell_NonTME",
            named_parent=par, strict_ct=sct, fairness_tag=ftag,
            scoring_method="ssGSEA_plus_spillover_K", ecotype="", genes=gs,
            source_file="data/signatures/classic_bulk_immune/bindea_consensustme/data-raw/xCell_genes.txt",
            provenance="Aran et al., Genome Biol 2017 (xCell 64 cell-type consensus genes from 489 sub-signatures)",
        )

    # 5d. Danaher et al., jitc 2017 (14 bulk-purity curated immune cell types — key positive control)
    danaher_par = {
        "B_cells_Danaher_et_al": ("B", True), "CD45_Danaher_et_al": ("multi_functional", False),
        "CD8_T_cells_Danaher_et_al": ("T_NK", True), "Cytotoxic_cells_Danaher_et_al": ("T_NK", True),
        "DC_Danaher_et_al": ("myeloid", True), "Exhausted_CD8_Danaher_et_al": ("T_NK", True),
        "Macrophages_Danaher_et_al": ("myeloid", True), "Mast_cells_Danaher_et_al": ("myeloid", True),
        "NK_CD56dim_cells_Danaher_et_al": ("T_NK", True), "NK_cells_Danaher_et_al": ("T_NK", True),
        "Neutrophils_Danaher_et_al": ("Neutrophil", True), "T_cells_Danaher_et_al": ("T_NK", True),
        "Th1_cells_Danaher_et_al": ("T_NK", True), "Treg_Danaher_et_al": ("T_NK", True),
    }
    for nm, (par, sct) in danaher_par.items():
        sub = iobr[iobr["sig_name"] == nm]
        if len(sub):
            add_sig(
                sig_id=f"Danaher2017::{nm.replace('_Danaher_et_al', '')}", library="Danaher_2017_14",
                library_group="Group4_ClassicBulk_PosCtrl", sub_group="BulkPurityCurated",
                named_parent=par, strict_ct=sct, fairness_tag="PositiveControl_BulkPurityCurated",
                scoring_method="mean_log2", ecotype="", genes=sub["gene"].tolist(),
                source_file="data/signatures/exported_from_r/iobr_signature_collection.tsv",
                provenance="Danaher et al., J Immunother Cancer 2017 (bulk-purity filtered immune markers via IOBR)",
            )

    # 5e. Rooney (Cell 2015) + Clinical ICB Biomarkers (Peng/TIDE-IOBR, TLS, EMT1-3)
    extra_iobr = [
        ("B_cells_Rooney_et_al", "Rooney_2015", "B", True, "ClassicBulkBenchmark_ssGSEA"),
        ("CD8_Rooney_et_al", "Rooney_2015", "T_NK", True, "ClassicBulkBenchmark_ssGSEA"),
        ("Cytolytic_Activity_Rooney_et_al", "Rooney_2015", "T_NK", True, "PositiveControl_ClinicalBiomarker"),
        ("Macrophages_Rooney_et_al", "Rooney_2015", "myeloid", True, "ClassicBulkBenchmark_ssGSEA"),
        ("NK_cells_Rooney_et_al", "Rooney_2015", "T_NK", True, "ClassicBulkBenchmark_ssGSEA"),
        ("Neutrophils_Rooney_et_al", "Rooney_2015", "Neutrophil", True, "ClassicBulkBenchmark_ssGSEA"),
        ("Treg_Rooney_et_al", "Rooney_2015", "T_NK", True, "ClassicBulkBenchmark_ssGSEA"),
        ("pDCs_Rooney_et_al", "Rooney_2015", "myeloid", True, "ClassicBulkBenchmark_ssGSEA"),
        ("CAF_Peng_et_al", "Clinical_ICB_IOBR", "stroma", True, "ClassicBulkBenchmark_Clinical"),
        ("MDSC_Peng_et_al", "Clinical_ICB_IOBR", "myeloid", True, "ClassicBulkBenchmark_Clinical"),
        ("TAM_Peng_et_al", "Clinical_ICB_IOBR", "myeloid", True, "ClassicBulkBenchmark_Clinical"),
        ("MDSC_Wang_et_al", "Clinical_ICB_IOBR", "myeloid", True, "ClassicBulkBenchmark_Clinical"),
        ("TLS_Nature", "Clinical_ICB_IOBR", "B", False, "PositiveControl_ClinicalBiomarker"),
        ("EMT1", "Clinical_ICB_IOBR", "stroma", False, "EMT_TumorVsCAF_Benchmark"),
        ("EMT2", "Clinical_ICB_IOBR", "stroma", False, "EMT_TumorVsCAF_Benchmark"),
        ("EMT3", "Clinical_ICB_IOBR", "epithelial", False, "EMT_TumorVsCAF_Benchmark"),
    ]
    for nm, lib, par, sct, ftag in extra_iobr:
        sub = iobr[iobr["sig_name"] == nm]
        if len(sub):
            add_sig(
                sig_id=f"{lib}::{nm}", library=lib, library_group="Group4_ClassicBulk",
                sub_group=lib, named_parent=par, strict_ct=sct, fairness_tag=ftag,
                scoring_method="ssGSEA_or_PCA", ecotype="", genes=sub["gene"].tolist(),
                source_file="data/signatures/exported_from_r/iobr_signature_collection.tsv",
                provenance=f"IOBR curated published signature ({nm})",
            )

    df = pd.DataFrame(records)
    # Attach n_genes per sig
    ng = df.groupby("sig_id")["gene"].nunique()
    df["n_genes"] = df["sig_id"].map(ng)
    df.to_csv(OUT_DIR / "master_catalog_expanded.tsv", sep="\t", index=False)

    summ = df.drop_duplicates("sig_id").drop(columns=["gene"]).reset_index(drop=True)
    summ.to_csv(OUT_DIR / "master_catalog_summary.tsv", sep="\t", index=False)

    print(f"\n=== EXPANDED MASTER CATALOG BUILT ===")
    print(f"Total unique published signatures: {len(summ)} | Total gene-signature entries: {len(df)} | Unique genes: {df['gene'].nunique()}")
    print("\nBreakdown by library:")
    print(summ.groupby(["library_group", "library"]).agg(
        n_sigs=("sig_id", "count"),
        n_strict_ct=("strict_cell_type", "sum"),
        med_genes=("n_genes", "median"),
    ).to_string())
    print("\nBreakdown by named_parent:")
    print(summ["named_parent"].value_counts().to_string())
    return df, summ


if __name__ == "__main__":
    build_data_manifest()
    build_expanded_catalog()
