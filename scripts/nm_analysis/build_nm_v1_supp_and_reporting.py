"""Nature Methods Analysis (v1.0) — Build Supplementary Information (with Extended Data Figs. 1–10)
and Nature Portfolio Reporting Summary inside manuscript_NM/ (100% isolated from manuscript_NC/).
Preserves the Generative AI disclosure byte-for-byte identical to manuscript_NC/.
"""
from __future__ import annotations

import re
from pathlib import Path

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT
NC_DIR = ROOT / "manuscript_NC"
NM_DIR = (ROOT / "manuscript_NM") if (ROOT / "manuscript_NM").exists() else (ROOT / "manuscript")


def build_reporting_summary():
    nc_rs = (NC_DIR / "Nature_Portfolio_Reporting_Summary.md").read_text(encoding="utf-8")
    # Extract verbatim Generative AI section from NC Reporting Summary so it is byte-for-byte identical!
    ai_block = nc_rs.split("## Use of Generative AI")[1].split("## Human Research Participants & Ethics")[0].strip()

    nm_rs = nc_rs
    nm_rs = nm_rs.replace(
        "**Manuscript Title:** Source fidelity of cell-state and ecosystem signatures in bulk and spatial transcriptomics",
        "**Manuscript Title:** Separating presence, abundance, and state when projecting cell-state signatures onto bulk and spatial transcriptomes",
    )
    # Add DREAM GSE199324 physical mixture benchmark & NM v2.0 analyses cleanly under Statistical analyses
    dream_bullet = (
        "  - Public physical RNA mixture benchmark (DREAM Tumor Deconvolution Challenge `GSE199324`; White et al., *Nat. Commun.* 15, 7362, 2024; 96 sequenced in-vitro mixtures [60 tumor-like 57–85% breast+CRC RNA + 36 random across independent human donor Cohorts A & B, n = 48 each] + 22 purified populations; final 13-population Stanford mixing recipes `MOESM4` S7–S8; neutrophils, naive CD8 T, and memory B omitted in ref. 25 Methods p. 15 leaving PMNs, mast cells, and plasma cells absent across all 96 mixtures, verified at transcript level across all 22 purified inputs and 96 mixtures in `S15c`): Signature-to-target mappings (`S14a`, kept separate from the downstream 22-population purified check `S14a2`) were assigned from published signature labels and the frozen oncology catalog prior to evaluating DREAM performance (`n = 390` represented non-epithelial for Task 2, `n = 52` neutrophil sets for Task 1 continuous leakage, `n = 31` intra-CD4 sublineages controlling for total CD4 RNA share for Task 3A, `n = 274` matched within-broad fine sublineages with 6-gene fine markers controlling for broad parent RNA share for Task 3B), reported separately for independent donor Cohorts A and B alongside tumor-like and all-96 subsets (`S14a–S14g`).\n"
        "  - Cross-sample variance decomposition (`S15a`, 46 discovery & 100 pan-cancer tumors across 7 cancers), intact-tissue prior canonical Shapley (`S15b`), Task 1 95%-specificity limit-of-detection curves (`S15d–S15e`), all-10 carcinoma ecotypes audit (`S15f–S15g`), direct TCGA PanCanAtlas discovery-cohort GISTIC2 copy-number coupling (`n = 9,234` primary solid tumors across 28 cancers, `S15g–S15h`), Visium HD total-UMI depth control (`S15i`), strictly non-circular scRNA-only Gavish 36-MP audit (`S15j`), complete Dataset Role Matrix (`S15k`), and Xenium 5K bin-level signature score versus true in-bin parent cell proportion with retained-gene threshold sensitivity (`S15l–S15m`) are consolidated in Supplementary Data 14.\n"
    )
    nm_rs = nm_rs.replace(
        "## Software and Code",
        dream_bullet + "\n## Software and Code",
    )
    nm_rs = nm_rs.replace(
        "all 110 machine-readable TSV tables are bundled across Supplementary Data 1–12 and in `manuscript/tables/`",
        "all 132 machine-readable TSV tables are bundled across Supplementary Data 1–14 and in `manuscript_NM/tables/`",
    )
    nm_rs = nm_rs.replace(
        "Non-oncology human prefrontal cortex (DLPFC) multi-assay validation (Huuki-Myers et al., *Genome Biol.* 26, 88, 2025): 215 verbatim published human brain signatures (35 cross-cell-type panels across BRETIGEA, PanglaoDB, Gerrits Broad, Descartes, Zhong PFC, Fan Cortex; 180 within-lineage state sets across Green 2024 *Nature*, Gerrits 2021, Zhong 2018, Fan 2018) evaluated via exact 128-coalition ($2^7$) UCell Shapley across 19 DLPFC blocks (56,447 annotated nuclei, 10 donors; 98.6% grade agreement excluding 3 pilot round-1 libraries; 94.9% 2-fold 5-vs-5 donor reproducibility), generalized $R > \\max(1, (1 - f)/f)$ boundary, and strict donor-level CV (10-fold LODO and 2-fold 5-vs-5) calling unmodified `echoaudit.probabilistic.compute_mass_action_posterior` (γ = 2, zero malignant envelope) against brain top-10 `GenericParentMarkers` ceilings across snRNA pseudobulk, nuclear real bulk (`polyA_Nuc` + `RiboZeroGold_Nuc`), whole-tissue real bulk, and cytoplasmic real bulk (`EH9625`) validated against snRNA proportions and orthogonal physical RNAScope/IF proportions (0% transcript overlap; NaN-safe donor-clustered paired bootstrap B = 1,000 and `AvgLink_J10` overlap bootstrap B = 2,000; Supplementary Data 12).",
        "Non-oncology human prefrontal cortex (DLPFC) multi-assay validation (Huuki-Myers et al., *Genome Biol.* 26, 88, 2025): 215 verbatim published human brain signatures (Gerrits Table S3 Seurat R duplicate-row suffixes resolved against DLPFC symbols; 0 zero-match sets; fail-closed NaN handling) evaluated using the identical canonical fixed-background monotonic $2^7$ Shapley attribution (`echoaudit.metrics.exact_shapley_shares`) used in oncology across 19 DLPFC blocks (56,447 annotated nuclei, 10 donors), alongside a full-genome coalition re-ranking sensitivity table (`S13d`) covering both 46 discovery tumors (62.2% canonical vs 36.5% re-ranking; 56.7% excluding 22 Pozniak pre-treatment melanoma biopsies) and 19 cortex blocks (81.9% canonical vs 19.1% re-ranking; exact $R > (1 - f)/f$ PPV = 32/32 = 100.0%). Strict donor-level CV (10-fold LODO and 2-fold 5-vs-5) called unmodified `echoaudit.probabilistic.compute_mass_action_posterior` (γ = 2, zero malignant envelope) against brain `GenericParentMarkers` across snRNA pseudobulk and six paired real-bulk protocols (`EH9625`) validated against snRNA proportions and orthogonal RNAScope/IF microscopy (0% transcript overlap; NaN-safe donor-clustered paired bootstrap B = 1,000 and `AvgLink_J10` overlap bootstrap B = 2,000; Supplementary Data 12: `S13a–S13d`).",
    )
    nm_rs = nm_rs.replace(
        "Single-cell RNA-seq (100 primary human solid tumors across 7 cancers): Discovery cohort (n = 46): CRC (Pelka et al., GSE178341, n = 11), NSCLC (Zilionis et al., GSE127465, n = 5), Melanoma (Pozniak et al., EGAD00001009291 / KU Leuven RDR doi:10.48804/GSAXBN, n = 22), Urothelial Bladder (Tran et al., *J. Exp. Med.* 2024, GSE267718, GSM8273655–GSM8273675, n = 8).",
        "Single-cell RNA-seq (100 human solid tumor biopsies across 7 cancers): Discovery cohort (n = 46): primary CRC (Pelka et al., GSE178341, n = 11), primary NSCLC (Zilionis et al., GSE127465, n = 5), pre-treatment Melanoma biopsies including cutaneous/subcutaneous/lymph-node metastases (Pozniak et al., EGAD00001009291 / KU Leuven RDR doi:10.48804/GSAXBN, n = 22), and primary Urothelial Bladder (Tran et al., *J. Exp. Med.* 2024, GSE267718, GSM8273655–GSM8273675, n = 8).",
    )
    nm_rs = nm_rs.replace(
        "6. Genomic annotation,",
        "6. Public physical RNA mixtures (DREAM `GSE199324`): White et al. (*Nat. Commun.* 15, 7362, 2024; `GSE199324_symbol_tpm.csv.gz` and `MOESM4` S7–S8 13-population mixing tables; 96 sequenced mixtures + 22 purified populations across independent human donor Cohorts A & B) and TCGA PanCanAtlas GISTIC2 gene-level copy number (`TCGA.PANCAN.sampleMap/Gistic2_CopyNumber_Gistic2_all_data_by_genes.gz`, n = 9,234 matched primary solid tumors across 28 cancers).\n7. Genomic annotation,",
    )
    # Verify Generative AI block remained byte-for-byte identical
    ai_nm = nm_rs.split("## Use of Generative AI")[1].split("## Human Research Participants & Ethics")[0].strip()
    assert ai_nm == ai_block, "Reporting Summary Generative AI block diverged!"
    (NM_DIR / "Nature_Portfolio_Reporting_Summary.md").write_text(nm_rs, encoding="utf-8")
    print("[OK] Wrote manuscript_NM/Nature_Portfolio_Reporting_Summary.md (Generative AI byte-for-byte identical!)")


def build_supplementary_information():
    nc_si = (NC_DIR / "supplementary_information.md").read_text(encoding="utf-8")
    # Preserve Supplementary Notes 1-4, Data Index, References, and Tables 1-3, upgrading to NM Analysis v1.0:
    # 1) Extended Data Figures 1-10 Legends (strictly <= 10 Extended Data items for Nature Methods!)
    # 2) Add DREAM GSE199324 + Full Grading vs Simple R to Note 4, Data Index (Data 13), Supplementary Refs (White 2024), & Tables 1 & 3!

    notes_onward = nc_si.split("## Supplementary Note 1 |")[1]

    ed_legends = """# Supplementary Information & Extended Data Figure Legends

**Separating presence, abundance, and state when projecting cell-state signatures onto bulk and spatial transcriptomes**

Minhao Liu<sup>1,\\*</sup> & Zhicheng Peng<sup>1,\\*</sup>

<sup>1</sup>Department of Chemistry and Biochemistry, Texas Tech University, Lubbock, TX, USA.  
<sup>\\*</sup>e-mail: minhliu@ttu.edu; zhpeng@ttu.edu

## Contents

1. Extended Data Figure Legends (Extended Data Figs. 1–10)
2. Supplementary Note 1: Analytical derivation of the molecular-majority boundary $(1 - f)/f$, canonical fixed-background Shapley attribution (`echoaudit.metrics.exact_shapley_shares`), and coarse/hierarchical posterior weighting (`EchoAudit-Prob`, $\\gamma = 2$)
3. Supplementary Note 2: Methods comparison — native algorithms (CRAN `NMF` v0.28, CRAN `nnls` v1.6, xCell 2.0, BayesPrism) versus audited implementations and end-to-end R 4.6.2 parity
4. Supplementary Note 3: EchoAudit software architecture, searchable 522-signature catalog, custom non-oncology references (validated in human DLPFC), and reproducible CLI guide
5. Supplementary Note 4: Scope of claims, cross-sample variance & dissociation sensitivity, DREAM `GSE199324` physical mixtures, all-10 carcinoma ecotypes & TCGA copy number, non-circular spatial verification, `GenericParentMarkers` ceiling, ambient decontamination, and normal-brain RNA compartment matching
6. Supplementary Data Index (14 consolidated multi-sheet Excel workbooks covering all 132 machine-readable TSV tables)
7. Supplementary References
8. Supplementary Table 1: Pan-atlas 522-signature, four-release EcoTyper (2021–2026), DREAM `GSE199324` physical mixtures, xCell 2.0, 13-study held-out cancer, and normal human DLPFC brain summary
9. Supplementary Table 2: Framework applicability matrix separating native intended task, unified mixed-tissue projection portability, and EchoAudit remediation
10. Supplementary Table 3: Unified cohort, signature denominator, and endpoint map across all manuscript benchmarks

## Extended Data Figure Legends

**Extended Data Figure 1 | Zero-TME source-fidelity audit across Lymphoma (2021), Sarcoma (2024), and Spatial EcoTyper (2026).**  
**a**, Median official 30-bootstrap recovery Z-scores per cell type for Lymphoma EcoTyper (44 states) in n = 108 pure mature B-cell lymphoma lines (DepMap 24Q4); absent non-B TME cell types (37/39 = 94.9% passing Z > 1.65) score comparably to native B cells.  
**b**, Median official recovery Z-scores per cell type for Sarcoma EcoTyper (23 states) in n = 131 pure sarcoma/bone lines (16/23 = 69.6% passing; 64.9% lines assigned to ecotypes).  
**c**, Out-of-distribution bulk projection of Spatial EcoTyper 2026 (`R/NMFpredict.R` on nine non-epithelial W matrices) onto n = 899 pure carcinoma lines, plotting median within-ecotype cross-cell-type NMF H Spearman ρ against cross-ecotype background (0.044).

**Extended Data Figure 2 | Gene-overlap-aware statistical inference and zero-retraining 13-study held-out stress test details (2020–2026).**  
**a**, Zero-retraining held-out evaluation of frozen `echoaudit` v1.3.0 (γ = 2.0) across 124 strict signatures from 13 independent 2020–2026 studies (screened from 39 candidates in `S12k`), showing monotonic Grade A–D separation across CPTAC proteomics, Xenium 5K, Wu 24 real bulk, and 54 unseen scRNA tumors (99.4% exact 64-coalition Shapley precision).  
**b**, Zero-retraining remediation across CPTAC6 failing C/D sets, Grade A controls (zero harm: 0.68 → 0.68), OOD GBM proteomics, Wu 24 real bulk, and Unseen 54 C/D sets.  
**c**, Paired dumbbell spotlight of nine representative unseen signatures comparing CPTAC6 parent protein ρ and four-organ Xenium 5K single-cell ownership before versus after `EchoAudit-Prob` (γ = 2).  
**d**, Gene-overlap-aware 95% confidence intervals (B = 2,000 resamples across the 460-signature overlap graph spanning 12,696 genes) comparing Naive i.i.d., `AvgLink_J10` (294 clusters), `J20` (342 clusters), `Lib×Par` (39 blocks), and strictly disjoint Jaccard < 0.05 point estimates across core contrasts.

**Extended Data Figure 3 | Quantitative mechanistic decomposition against 36 solid-tumor malignant meta-programs (Gavish et al., 2023) and held-out stripping.**  
**a**, Five-fold CV $R^2$ across all 36 solid-tumor malignant meta-programs (of 41 pan-cancer MPs in Gavish et al., *Nature* 2023 Table S2) in DepMap pure carcinoma lines (n = 899) across all 442 strict non-epithelial signatures by grade (Grade C/D 0.753 versus A/B 0.358, P = $6.28 \\times 10^{-28}$).  
**b**, Top ten Gavish solid-tumor MPs enriched (BH-FDR q < 0.05) across failing Grade C/D non-epithelial signatures by MP family (IFN/MHC-II, EMT/MES, Stress/Hypoxia, Secreted).  
**c**, Spatial EcoTyper 2026 consensus modules (`SE1–SE9`) and 69 non-epithelial W states ranked by overlap and correlation with the 36 solid-tumor MPs (`SE7` 75% `MP17 IFN` ρ = 0.92; `SE1` 65% `MP5 Stress` ρ = 0.86).  
**d**, Strictly out-of-sample malignant-MP stripping on 453 held-out carcinoma lines comparing Raw, `EchoAudit-Prob` (γ = 2, all 442 and gated $\\mathbb{E}[w] \\ge 0.50$), and discrete Hard Purify (cutting CV $R^2$ 4.6–5.4-fold).

**Extended Data Figure 4 | Intact colorectal Visium HD 8 µm tissue ROI, cross-lineage dominance, and 56 µm zero-anchor co-localization.**  
**a**, P1CRC Visium HD tissue ROI (25,408 native 8 µm RCTD singlets) colored by cell compartment.  
**b**, Identical P1CRC ROI aggregated to 1,303 56 µm tiles scored for CE1 `Monocytes/Macrophages S06`; black outlines mark top-quartile tiles (n = 14) lacking 8 µm myeloid singlets and disjoint myeloid-anchor UMIs.  
**c**, Unconfounded same-slide resolution coarsening on four Xenium Prime 5K slides alongside 8 µm Visium HD cross-lineage dominance (`S7a`, Grade A mean 11.8% conditional share, 82% dominated).  
**d**, 56 µm tile co-localization (Spearman ρ) across three CRC Visium HD sections (32,808 tiles) comparing all tiles against tiles lacking named singlets and disjoint anchor UMIs.

**Extended Data Figure 5 | Clinical confounding in TCGA and IMvigor210, and verbatim official TIDE audit.**  
**a**, Cancer-stratified OS hazard ratios per SD (95% CI) for 11 representative signatures in unified complete-case TCGA (n = 8,086, 30 solid cancers, 2,239 OS events), comparing univariate Model 0 (open) against non-parent RNA-adjusted Model 1 (filled; 39.6% of dominated hits attenuate/flip versus 13.6% parent-dominated, $P_{\\mathrm{J10}} = 0.001$).  
**b**, Representative hits from the top-20 raw IMvigor210 anti-PD-L1 objective response (BOR, n = 298) predictors (18/20 Grade C/D malignant leaks; 1/20 Grade A: Danaher NK), comparing unadjusted and TMB-adjusted OS −Wald Z on matched complete-case n = 272.  
**c**, Median within-cancer Spearman ρ of verbatim official TIDE profiles across four scRNA-seq cohorts against epithelial/proliferative, stromal, and T/NK fractions (`Dysfunction` +0.81 T/NK, `CAF` +0.54 stroma versus `MDSC` +0.51 and `TAM M2` +0.47 malignant/proliferative).  
**d**, Zero-retraining held-out validation summary across 13 independent 2020–2026 studies.

**Extended Data Figure 6 | Deep public physical RNA mixture validation on DREAM `GSE199324` (`S14a–S14e`).**  
**a**, Task 2 parent-abundance Spearman ρ across all 390 physically present non-epithelial signatures stratified by frozen oncology grade across independent human donor Cohort A (n = 48), Cohort B (n = 48), and random mixtures (`RM_36`, n = 36).  
**b**, Task 3A (pure intra-CD4 Clean Grade A/B, n = 12) and Task 3B (277 fine sublineages) partial Spearman ρ across `RM_36`, Cohort A, and Cohort B, confirming reproducible method-order reversal (`Generic` collapses while `Prob_F12` leads).  
**c**, Unmixed purified 22-population sanity check showing median $\\Delta\\log_2(\\mathrm{TPM}+1)$ of target versus sibling CD4, CD8, and cancer lines for `Treg` (11/14 target-top), `Naive_CD4` (3/4), and `Memory_CD4` (4/13, $\\Delta\\log_2$ vs CD8 = −0.41). Inset documents in-vitro DREAM myeloid polarization reversal (`Dendritic_cells` > `Macrophages` for `C1QB`, `C1QC`, `MRC1`, `CD163`).  
**d**, Paired dumbbell plot of all 14 mapped `Treg` signatures in the 60 tumor-like mixtures comparing Raw versus Hierarchical Fine-12 posterior weighting (`14/14` = 100% improved; dashed line marks `Generic_CD4` +0.127).

**Extended Data Figure 7 | Zero-shot 54-tumor unseen-cancer validation, equal-cancer-weight invariance, and Hierarchical Fine-12 leave-one-organ-out audit.**  
**a**, Zero-shot parent-fraction Spearman ρ across all 235 previously cross-lineage-dominated signatures in 54 unseen primary tumors spanning four external cohorts (Wu Breast n = 26, Kim External LUAD n = 11, Lu HCC n = 10, Zhang ccRCC n = 7; exact 64-coalition Shapley rank-1 precision 97.2% above 50% molecular share).  
**b**, Failure-rate invariance across design class (61.5% bulk-designed versus 63.4% scRNA) and equal-cancer weighting (4-cancer Shapley 97.8% agreement; 7-cancer 100-tumor linear-UMI rank-1 failure 71.1% versus 74.8% in 46 tumors, 97.3% agreement; intact-tissue canonical Shapley sensitivity 48.5–56.1% in `S15b`).  
**c**, Leave-one-organ-out Fine-12 audit across 45 three-organ primary tumors (357 fine-named signatures; 1,041 tests): Hierarchical Fine-12 (`P_broad × P_sib`, γ = 2) cuts sibling hijacking from 36.0% to 22.4% (30.3% → 17.5% Grade A+B) and lifts fine rank-1 ownership from 22.5% raw and 45.5% Coarse-6 to 56.0% (50.4% → 79.5% Grade A+B).  
**d**, Per-sublineage leave-one-organ-out Fine-12 rank-1 ownership across all 10 multi-sibling sublineages (9/10 improving or tying).

**Extended Data Figure 8 | Two-stage gated recovery, strict four-fold LOCO baselines, converged BayesPrism synergy, and exploratory six-trial ICB sensitivity.**  
**a**, Passing non-epithelial Carcinoma EcoTyper states across four negative controls and two positive controls, showing three-tier ambient RNA decontamination in strict-LOCO ablated tumors (7/18 → 2/18 singlet-only → 0/18 after SoupX-style subtraction while abstaining on 42–45/63 states).  
**b**, Head-to-head comparison of eight remediation strategies on matched strict outer-fold 4-fold LOCO surviving sets (n = 192).  
**c**, Additive combination of EchoAudit purification with converged native two-stage BayesPrism (6,000 MCMC iterations, $\\hat{R} = 1.02\\text{–}1.03$, MAP $\\psi_{\\mathrm{env}}$) across coarse LOCO and fine-12 bladder LOPO benchmarks (0.714 → 0.762).  
**d**, Exploratory six-trial clinical ICB leave-one-trial-out sensitivity (`n = 662`; strictly cancer-held-out references): T/NK survival consistency drops from +14.6 pp (including Jung PFS) to −1.8 pp across five OS-only trials (P = 0.65; LOO range 0–114 hits; patient-level bootstrap P = 0.43).

**Extended Data Figure 9 | Full xCell 1.0 spillover compensation, 11-fine-sublineage Visium HD 8 µm enrichment, and within-lineage collapse audit.**  
**a**, Head-to-head comparison across 32 cross-lineage-dominated non-epithelial xCell 1.0 types comparing raw gene sets, Aran et al. spillover-compensated scores ($K_{\\mathrm{adj}} = I + 0.5[K - I]$), and out-of-sample EchoAudit-purified surviving sets on fixed-truth pure-cell state ρ, parent-fraction ρ, and purity leakage.  
**b**, Paired dumbbell comparison of within-parent fine-cell-type fold enrichment across n = 171 surviving signatures spanning 11 fine sublineages in CRC Visium HD 8 µm singlets before (1.76×) versus after CRC-held-out purification (3.05×, +73%).  
**c**, Within-lineage pairwise score-correlation collapse audit across 35 same-library same-parent groups (637 pairs), flagging collapsed xCell B cells (80.0% gene overlap).

**Extended Data Figure 10 | Normal human prefrontal cortex (DLPFC; Huuki-Myers et al., 2025) detailed multi-assay diagnostics (`S13a–S13d`).**  
**a**, Brain Grade A/B/C distribution under canonical fixed-background Shapley (identical to oncology; Gerrits R duplicate suffixes resolved, `n = 215`, 0 zero-match; `81.9%` overall failure: `0/26` in dominant `Excit` [73.9% nuclear transcripts] versus `71–100%` across rarer glia and vasculature; full-genome re-ranking sensitivity `19.1%` documented in `S13d`).  
**b**, RNAScope/IF concordance across all six paired real-bulk extraction protocols (`polyA_Nuc`, `RiboZeroGold_Nuc`, `polyA_Bulk`, `RiboZeroGold_Bulk`, `polyA_Cyto`, `RiboZeroGold_Cyto`) comparing Raw, LODO `EchoAudit-Prob`, and brain `GenericParentMarkers`.  
**c**, Cross-signature alignment against Nuclear Bulk RNAScope/IF (`n = 215` clean brain signatures): expected mass-action fidelity $\\mathbb{E}[w]$ and molecular share outperform simple enrichment $R$ by an order of magnitude across >150-fold compartment mass differences.  
**d**, Adjacent-section same-donor snRNA versus RNAScope/IF baseline concordance across six imaging targets (`Inhib` +0.89 down to `Micro` +0.01 and `EndoMural` −0.37), alongside 5-versus-5 donor-split reproducibility and canonical-vs-reranking Shapley sensitivity (`S13d`).

## Supplementary Note 1 |"""

    full_si = ed_legends + notes_onward

    # Update references to Supplementary Data 13 (DREAM GSE199324 + Full Grading vs Simple R + 3-Task Master)
    full_si = full_si.replace(
        "All 110 audited result tables are consolidated into 12 thematic multi-sheet Excel workbooks in `manuscript/supplementary_data/` (each containing a formatted `Contents` index sheet), with identical machine-readable `.tsv` tables preserved in `manuscript/tables/`",
        "All 132 audited result tables are consolidated into 14 thematic multi-sheet Excel workbooks in `manuscript_NM/supplementary_data/` (each containing a formatted `Contents` index sheet), with identical machine-readable `.tsv` tables preserved in `manuscript_NM/tables/`",
    )
    data13_bullet = (
        "\n- **Supplementary Data 13** (`Supplementary_Data_13_DREAM_GSE199324_WetLab_and_ThreeTask_HeadToHead.xlsx`; 8 sheets: `S14a`, `S14a2`, `S14b–S14g`): "
        "Public physical mRNA mixture validation on DREAM `GSE199324` (White et al., *Nat. Commun.* 15, 7362, 2024; 96 sequenced mixtures across 60 tumor-like [57–85% breast+CRC RNA], 36 random, independent donor Cohorts A & B + 22 purified populations; final 13-population `S7–S8` ground truth), covering the raw signature-to-target mapping manifest (`S14a`), separate purified 22-population sanity check (`S14a2`), Task 1 native R CRAN `NMF` v0.28 + EcoTyper cohort-level 30-bootstrap recovery on omitted (`PMNs`, `Mast`, `PCs`) versus represented lineages (`S14b`), Task 2 parent-abundance benchmark across 390 signatures (`S14c`), Task 3A intra-CD4 sublineages (`S14d`), Task 3B within-broad fine sublineages including granularity-matched 6-gene fine markers (`S14e`), full multi-compartment grading versus simple enrichment $R$ head-to-head (`S14f`), and the equal-denominator three-task master summary (`S14g`).\n"
        "- **Supplementary Data 14** (`Supplementary_Data_14_NM_v2_Variance_All10Ecotypes_TCGA_LOD_BinProp.xlsx`; 13 sheets: `S15a–S15m`): "
        "NM v2.0 deep-audit extensions covering cross-sample standardized bulk variance decomposition across 46 discovery and 100 pan-cancer tumors (`S15a`), intact-tissue prior canonical 64-coalition Shapley recomputation (`S15b`), DREAM omitted-lineage transcript-level marker verification (`S15c`), constructive Task 1 95%-specificity limit-of-detection curves across 46 ablated tumors and DREAM physical mixtures (`S15d–S15e`), all-10 carcinoma ecotypes (`CE1–CE10`) unified audit table (`S15f`), all-69 carcinoma states DepMap within-lineage + direct TCGA discovery-cohort (`n = 9,234`, 28 cancers) GISTIC2 copy-number master audit (`S15g`), per-cancer TCGA CE7 focal amplicon correlations (`S15h`), Visium HD zero-anchor total-UMI depth control (`S15i`), strictly non-circular scRNA-only Gavish 36-MP audit (`S15j`), complete Dataset Role & Leakage Safeguard Matrix (`S15k`), and Xenium 5K bin-level score versus true in-bin parent cell proportion with retained-gene threshold sensitivity and classified bin coverage (`S15l–S15m`).\n"
    )
    full_si = full_si.replace("\n## Supplementary References", data13_bullet + "\n## Supplementary References")

    # Add DREAM wet-lab row, Full Grading vs Simple R row, and S13d sensitivity row to Supplementary Table 3
    extra_t3 = (
        "\n| DREAM `GSE199324` Task 1 (Wet-Lab) | 69 canonical EcoTyper (15 omitted-lineage / 48 represented non-epi) | Official CRAN `NMF` v0.28 + verbatim `lib/ecotyper.R` cohort-level 30-boot `Z > 1.65`; `PMNs/Mast/PCs` omitted | Omitted 10/15 (66.7%, 60 tumor-like) & 14/15 (93.3%, all 96) vs Represented 35–38/48 (73–79%); A/B gated abstains 73–80% | `S14b` (Data 13) |"
        "\n| DREAM `GSE199324` Task 2 (Wet-Lab) | 390 represented non-epithelial (235 dom, 155 clean) | Zero-retraining benchmark on 60 tumor-like (57–85% tumor RNA), all 96, 36 random, Cohort A/B | 60 tumor-like Raw 0.361 (A 0.589 → D 0.010), Resid 0.448 (All 96: 0.595 → 0.338), `Prob_C6` 0.582 (`DOM` 0.197 → 0.506), `Generic` 0.697 (0.864 all 96) | `S14c` (Data 13) |"
        "\n| DREAM `GSE199324` Task 3A & 3B (Wet-Lab) | 31 Intra-CD4 (ctrl `Total_CD4`) & 277 Fine Sublineages (274 matched to 6g fine markers, ctrl Broad) | Zero-retraining; dual sample (B=1,000) & `AvgLink_J10` cluster (B=2,000) bootstraps | Generic CD4 near zero; `Treg` 14/14 lifted over Raw (+0.18 → +0.54 all 96; +0.13 → +0.49 60-mix); T3B `FineGeneric6` (+0.284/+0.290, 6/7) leads abundance while `Prob_F12` (+0.154/+0.137) beats C6 & Raw | `S14a–S14a2`, `S14d–S14e` (Data 13) |"
        "\n| Full Grading vs Simple Enrichment $R$ | 442 catalog / 112 held-out projected / 215 brain IF | Matched-within-lineage top-$k$ parity + cross-lineage naive $R \\ge 2.0$ orthogonal catches | Within-lineage A/B ≈ top-$R$ (HO CPTAC 0.574 vs 0.577); across lineages $R \\ge 2$ catches 12–39% collapsing sets ($P \\le 0.001$); Brain IF $\\mathbb{E}[w] \\gg R$ | `S14f–S14g` (Data 13) |"
        "\n| Shapley Algorithm & Biopsy-Site Sensitivity | 460 strict oncology / 215 clean brain DLPFC | Canonical fixed-background monotonic Shapley vs full-genome re-ranking; 24 primary tumors excl. 22 Pozniak melanoma biopsies | Oncology 62.2% canonical (56.7% excl. melanoma) vs 36.5% re-ranking; DLPFC 81.9% canonical (PPV 32/32 = 100%) vs 19.1% re-ranking | `S13d` (Data 12) |\n"
    )
    full_si = full_si.rstrip() + extra_t3

    # Update Supplementary Fig. cross-refs in notes to Extended Data Fig. cleanly where appropriate
    full_si = full_si.replace("Main Fig. 6", "Main Fig. 5")

    # Apply NM v1.2 canonical Brain DLPFC, S13d, biopsy terminology, and CXCL9:SPP1 updates cleanly
    nm12_replacements = [
        (
            "When a single mega-compartment supplies more than half of all captured tissue transcripts ($f > 0.50$, such as excitatory neurons supplying $f = 73.9\\%$ of nuclear transcripts in normal human prefrontal cortex), $(1 - f)/f < 1$, allowing a de-enriched signature ($R < 1$) to retain $>50\\%$ linear UMI share while a competing compartment with higher per-transcript enrichment leads rank-based Shapley attribution. Across arbitrary compartment fractions $f \\in (0, 1)$, rank-based Shapley leadership therefore obeys the generalized physical boundary $R > \\max(1, (1 - f)/f)$ (reducing identically to $R > (1 - f)/f$ for all minority compartments $f < 0.50$, achieving 6/6 = 100% precision for non-dominant brain compartments and 18/20 = 90.0% overall across all 7 human brain compartments versus 24/32 = 75.0% when permitting $R < 1$ excitatory sets; Supplementary Data 12).",
            "Across arbitrary compartment fractions $f \\in (0, 1)$, $R > (1 - f)/f$ is the exact analytical condition for parent molecular share $S_{\\mathrm{mol}} > 0.50$. Evaluated empirically against the identical canonical fixed-background monotonic Shapley definition (`echoaudit.metrics.exact_shapley_shares`) across all 7 normal human prefrontal cortex compartments (215 curated brain signatures, 0 zero-matched after resolving Seurat duplicate suffixes), exceeding $R > (1 - f)/f$ predicts parent Shapley rank-1 leadership with **100.0% PPV (32/32 signatures; 554/556 = 99.6% block–signature pairs)** without requiring any ad-hoc floor (`S13a`, Supplementary Data 12). Under alternative full-genome re-ranking Shapley (`S13d`), mega-compartment rank shifts reduce PPV for $R < 1$ excitatory sets, confirming that reporting both the exact molecular boundary and the empirical Shapley PPV under a unified algorithm is essential."
        ),
        (
            "46 discovery primary tumors",
            "46 discovery pre-treatment tumor biopsies"
        ),
        (
            "paired `Prob − Generic` P = 2.1 × 10⁻⁴",
            "paired `Prob − Raw` P = 0.0305, `Prob − Generic` P = 2.1 × 10⁻⁴, vs `Resid` P = 0.905, vs `Hard` P = 0.956; 57 Grade C, 1 Grade D"
        ),
        (
            "confirmed that ratiometric polarity cancels shared malignant expression (CPTAC T/NK +0.514, epithelial −0.223)",
            "showed positive empirical myeloid/T-cell tracking at the cohort level (CPTAC T/NK +0.514, epithelial −0.223), although holding myeloid and malignant expression fixed while sweeping malignant RNA from 20% to 80% still shifts $\\log_2(\\mathrm{CXCL9/SPP1})$ by $\\ge 1$ in 10 of 19 melanoma biopsies"
        ),
        (
            "(`Supplementary_Data_12_Normal_Human_Brain_DLPFC_Validation.xlsx`; 3 sheets: `S13a–S13c`): Non-oncology multi-modal orthogonal validation in normal human prefrontal cortex (DLPFC; Huuki-Myers et al.[^37], Bioconductor `DeconvoBuddies` / `EH9625`): 215 verbatim published human brain signatures (McKenzie[^75], Franzén[^76], Zhong[^77], Fan[^78], Cao[^79], Gerrits[^80], Green[^81]) evaluated via exact 128-coalition Shapley across 56,447 annotated nuclei (19 blocks, 10 donors), generalized $R > \\max(1, (1 - f)/f)$ boundary, strict donor-level CV",
            "(`Supplementary_Data_12_Normal_Human_Brain_DLPFC_Validation.xlsx`; 4 sheets: `S13a–S13d`): Non-oncology multi-modal orthogonal validation in normal human prefrontal cortex (DLPFC; Huuki-Myers et al.[^37], Bioconductor `DeconvoBuddies` / `EH9625`) plus Shapley algorithm and biopsy-site sensitivity (`S13d`): 215 curated published human brain signatures (McKenzie[^75], Franzén[^76], Zhong[^77], Fan[^78], Cao[^79], Gerrits[^80] with Seurat duplicate-suffix resolution giving 0 zero-matched signatures, Green[^81]) evaluated via the identical canonical fixed-background 128-coalition Shapley (`echoaudit.metrics.exact_shapley_shares`) across 56,447 annotated nuclei (19 blocks, 10 donors), exact $R > (1 - f)/f$ boundary (32/32 = 100.0% PPV), strict donor-level CV"
        ),
        (
            "| Normal Human Brain DLPFC (Huuki-Myers 2025) | Non-oncology 7-compartment snRNA + real bulk (`EH9625`) + physical RNAScope/IF (215 verbatim brain sigs; 0 cancer cells) | 31.2% (67/215) fail bulk ownership (2.9% cross-cell-type panels vs 36.7% within-lineage state atlases; 94.9% 5v5 donor reproducibility) | Generalized $R > \\max(1, (1 - f)/f)$ achieves 100% (6/6) precision for $f < 50\\%$ & 90.0% (18/20) overall; rare glia/vascular (`Micro` $f = 0.48\\%$, `Astro` 47.1% fail) hijacked by `Excit` ($f = 73.9\\%$) | Strict donor-LODO `EchoAudit-Prob` (γ = 2, 0 tumor term) lifts snRNA-PB Grade C (0.253 → 0.447 nuc%, donor P = 0.026; 0.177 → 0.595 tx $f$, P = 0.002) & nuclear real bulk RNAScope/IF all 215 (+0.018 → +0.139, overlap P = 0.001, donor P = 0.076) without harming Grade A, while exposing nuclear-to-cytoplasmic mismatch in whole-tissue/cyto bulk (P ≥ 0.15) |",
            "| Normal Human Brain DLPFC (Huuki-Myers 2025) | Non-oncology 7-compartment snRNA + real bulk (`EH9625`) + physical RNAScope/IF (215 curated brain sigs, 0 zero-match; 0 cancer cells) | 81.9% (176/215) fail under canonical fixed-background Shapley (71.4% cross-CT vs 83.9% within-lineage; 96.7% 5v5 donor reproducibility; 19.1% under full-genome re-ranking `S13d`) | Exact $R > (1 - f)/f$ achieves 100.0% (32/32; 554/556 pairs) canonical Shapley rank-1 PPV; rare glia/vascular (`Micro` $f = 0.48\\%$, 87–100% fail) dominated by `Excit` ($f = 73.9\\%$, 0/26 fail) | Strict donor-LODO `EchoAudit-Prob` (γ = 2, 0 tumor term) lifts snRNA-PB all 215 (0.460 → 0.579 nuc%, donor P = 0.046; 0.623 → 0.891 tx $f$, P = 0.002) & matched nuclear real-bulk RNAScope/IF (Grade A +0.314 vs Grade C −0.190, cluster P = 0.001; all 215 −0.085 → +0.124, donor P = 0.048; Grade C −0.190 → +0.042, donor P = 0.046; $\\mathbb{E}[w]$ +0.661 vs simple $R$ +0.147) while leaving Grade A intact (+0.314 → +0.309) |"
        ),
        (
            "| Normal Human Brain DLPFC (Huuki-Myers 2025) | 215 published human brain (35 cross-CT + 180 within-lineage) | 19 snRNA blocks (10 donors), 110 real bulk (`EH9625`, 6 protocols), 14 RNAScope/IF blocks (9 donors, 0% overlap) | 31.2% fail; snRNA-PB C 0.253 → 0.447 (P = 0.026); NucBulk IF all 215 +0.018 → +0.139 (overlap P = 0.001); WholeBulk IF −0.014 → +0.009 (P = 0.65) | `S13a–S13c` (Data 12) |",
            "| Normal Human Brain DLPFC (Huuki-Myers 2025) | 215 curated human brain (35 cross-CT + 180 within-lineage; 0 zero-match) | 19 snRNA blocks (10 donors), 110 real bulk (`EH9625`, 6 protocols), 14 RNAScope/IF blocks (9 donors, 0% overlap) | 81.9% canonical fail (32/32 = 100% PPV); snRNA-PB all 215 0.460 → 0.579 nuc% (P = 0.046) & 0.623 → 0.891 tx $f$ (P = 0.002); NucBulk IF all 215 −0.085 → +0.124 (donor P = 0.048), Grade C −0.190 → +0.042 (donor P = 0.046) | `S13a–S13d` (Data 12) |"
        ),
        (
            "Directly tests full spillover compensation (Supplementary Fig. 2a, Supplementary Data 6)",
            "Directly tests full spillover compensation (Extended Data Fig. 9a, Supplementary Data 6)"
        ),
        (
            "Separates filter-aligned sanity checks from selection-independent primary endpoints (Supplementary Fig. 11b, Supplementary Fig. 7a, Supplementary Data 7 and 9)",
            "Separates filter-aligned sanity checks from selection-independent primary endpoints (Extended Data Fig. 8b, Extended Data Fig. 7a, Supplementary Data 7 and 9)"
        ),
        (
            "All 32/32 unit and integration tests (including exact 522/522 catalog grading parity, regularized mass-action counterexample, and custom non-oncology tissue tests) pass in under 3 s via `pytest -v`. Quickstart commands:",
            "Automated unit and integration tests (including 522/522 catalog grading parity, regularized weight boundary counterexample, and custom non-oncology tissue tests) verify installation via `pytest -v`. Quickstart commands:"
        ),
        (
            "focal cytoband clustering (7q21, 13q34, 12q14–15), zero focal SCNA amplicons in Spatial EcoTyper 2026, and controlled causal intervention inside sliding-window NNLS bulk expression imputation feeding directly through official EcoTyper KL-NMF discovery[^6], 30-bootstrap recovery (Z > 1.65), and Jaccard/hypergeometric (P ≤ 0.01) ecotype clustering across five seeds (Fig. 2c, Supplementary Data 3)",
            "focal cytoband clustering (13q34, 12q13–15, 3q26), direct TCGA discovery-cohort GISTIC2 copy-number validation across 9,234 primary solid tumors (CE7 states ranking #1–#3 of 69; `S15f–S15h`, Supplementary Data 14), zero focal SCNA amplicons in Spatial EcoTyper 2026, and controlled intervention inside sliding-window NNLS bulk expression imputation feeding through EcoTyper KL-NMF discovery[^6], 30-bootstrap recovery (Z > 1.65), and ecotype clustering across five seeds (Supplementary Data 3)"
        ),
        (
            "Similarly, on spatial Xenium 5K data (`S7g–S7h`), same-slide resolution coarsening isolates a pure threefold decline in Grade A ownership from single cells (55.9%) to 56 µm bins (18.3%), while zero-anchor 56 µm bins still miss 1.4–18.8% of sparse classified cells, meaning empty-tile tests should be interpreted as undetected target signal rather than absolute physical absence.",
            "Similarly, on spatial Xenium 5K data, same-slide resolution coarsening reduces single-label Grade A assignment 3.1-fold before marker stripping (`S7g`: 55.9% to 18.3%) and 3.5-fold under strictly 0%-gating-marker-overlap scoring (`S7j`: 51.1% to 14.7%), while directly correlating bin scores against true in-bin parent cell proportions (`S15l`, >=5 retained genes) preserves Grade A/B tracking (+0.22 to +0.32) as Grade C/D collapse (−0.06 to +0.11). In Visium HD P1CRC 56 µm zero-anchor tiles (`S15i`), raw CE7 co-localization (0.51) attenuates to 0.10 after controlling for log10(tile total UMI) (versus Bagaev T–B 0.54 across all tiles), underscoring the necessity of capture-depth adjustment alongside zero-anchor screening."
        ),
        (
            "bladder PDOs 27–29/63 (43–46%; common 21-state 7/21)",
            "bladder PDOs 27/63 (42.9%; common 21-state 7/21)"
        ),
        (
            "Gavish *Nature* 2023[^30] 41 Cancer MPs quantitative mechanistic decomposition across all 460 strict signatures and Spatial EcoTyper 2026",
            "Gavish *Nature* 2023[^30] 36 solid-tumor MPs (from 41 pan-cancer MPs) quantitative decomposition across all 442 non-epithelial strict signatures (plus non-circular scRNA-only split in `S15j`) and Spatial EcoTyper 2026"
        ),
    ]
    for old, new in nm12_replacements:
        assert old in full_si, f"Missing expected SI block: {old[:80]}"
        full_si = full_si.replace(old, new)

    (NM_DIR / "supplementary_information.md").write_text(full_si, encoding="utf-8")
    print("[OK] Wrote manuscript_NM/supplementary_information.md (Extended Data Figs. 1–10 + Notes 1–4 + Data 1–13 + Tables 1–3!)")


if __name__ == "__main__":
    build_reporting_summary()
    build_supplementary_information()
