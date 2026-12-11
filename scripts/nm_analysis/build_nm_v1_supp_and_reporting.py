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
        "**Manuscript Title:** Source fidelity of cell-state signatures across bulk and spatial transcriptomics",
    )
    # Add DREAM GSE199324 wet-lab benchmark & Full Grading vs Simple R bullets cleanly under Statistical analyses
    dream_bullet = (
        "  - Wet-lab physical RNA mixture benchmark (DREAM Tumor Deconvolution Challenge `GSE199324`; White et al., *Nat. Commun.* 15, 7362, 2024; 96 physically pipetted & Illumina-sequenced in-vitro mixtures [`BM1–BM60` tumor-like 57–85% breast+CRC tumor RNA + `RM1–RM36` random across independent donor Cohorts A & B] + 22 purified populations; final 13-population Stanford wet-lab mixing tables `MOESM4` S7–S8 verified against canonical markers to ρ = 0.66–0.92; neutrophils, naive CD8 T, and memory B omitted in ref. 25 Methods p. 15 leaving PMNs, mast cells, and plasma cells absent across all 96 mixtures): Signature-to-target mappings (`S14a`, kept separate from the downstream 22-population purified check `S14a2`) were assigned from published signature labels and the frozen oncology reference prior to evaluating DREAM performance (`n = 390` represented non-epithelial for Task 2, `n = 52` neutrophil sets for Task 1 continuous leakage, `n = 31` intra-CD4 substates controlling for exact `Total_CD4` RNA share for Task 3A, `n = 277` within-broad fine sublineages controlling for exact broad parent RNA share for Task 3B). For Task 1 (`S14b`), official R CRAN `NMF` v0.28 + verbatim `lib/ecotyper.R` cohort-level 30-bootstrap recovery (`Z > 1.65`) was executed across all 12 Carcinoma EcoTyper cell types comparing states from three omitted lineages (`PMNs`, `Mast.cells`, `PCs`, `n = 15`) versus states from eight represented non-epithelial lineages (`n = 48`) alongside static Grade A/B gating. Within each evaluated mixture subset, `log2(TPM + 1)` expression was standardized gene-by-gene and purity-plus-proliferation OLS residualization was fit strictly within that subset; all oncology weights (`Prob_C6`, `Prob_F12`), discrete purification masks, and `GenericParentMarkers` were frozen with zero retraining on DREAM; statistical inference used both paired sample-level bootstrapping (B = 1,000) and `AvgLink_J10` signature-overlap cluster bootstrapping (B = 2,000) (`S14a–S14e`).\n"
        "  - Full multi-compartment grading versus simple parent enrichment $R$ head-to-head (`S14f`) and equal-denominator three-task master benchmark (`S14g`): Matched-count within-lineage Grade A/B versus top-$R$ selection and cross-lineage naive $R \\ge 2.0$ failure catches (one-sided Mann–Whitney U tests across CPTAC6 proteomics, DREAM 60 tumor-like wet-lab mixtures, 0%-overlap Xenium 5K, Wu 24 real bulk, and normal human DLPFC nuclear bulk RNAScope/IF).\n"
    )
    nm_rs = nm_rs.replace(
        "## Software and Code",
        dream_bullet + "\n## Software and Code",
    )
    nm_rs = nm_rs.replace(
        "all 110 machine-readable TSV tables are bundled across Supplementary Data 1–12 and in `manuscript/tables/`",
        "all 119 machine-readable TSV tables are bundled across Supplementary Data 1–13 and in `manuscript_NM/tables/`",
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
        "6. Wet-lab physical mRNA mixtures (DREAM `GSE199324`): White et al. (*Nat. Commun.* 15, 7362, 2024; `GSE199324_symbol_tpm.csv.gz` and `MOESM4` S7–S8 13-population Stanford wet-lab mixing tables; 96 sequenced mixtures + 22 purified populations across independent human donor Cohorts A & B).\n7. Genomic annotation,",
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

**Source fidelity of cell-state signatures across bulk and spatial transcriptomics**

Minhao Liu<sup>1,\\*</sup> & Zhicheng Peng<sup>1,\\*</sup>

<sup>1</sup>Department of Chemistry and Biochemistry, Texas Tech University, Lubbock, TX, USA.  
<sup>\\*</sup>e-mail: minhliu@ttu.edu; zhpeng@ttu.edu

## Contents

1. Extended Data Figure Legends (Extended Data Figs. 1–10; strictly ≤ 10 Extended Data items)
2. Supplementary Note 1: Analytical derivation of the exact molecular-majority boundary $(1 - f)/f$, canonical fixed-background Shapley attribution (`echoaudit.metrics.exact_shapley_shares`), and unified coarse and hierarchical fine-12 posterior weighting (`EchoAudit-Prob`, $\\gamma = 2$)
3. Supplementary Note 2: Methods comparison — official native algorithms (CRAN `NMF` v0.28, CRAN `nnls` v1.6, xCell 2.0, BayesPrism) versus audited implementations and end-to-end R 4.6.2 parity
4. Supplementary Note 3: EchoAudit software architecture (`v1.3.0`), searchable 522-signature catalog, custom non-oncology references (validated in human DLPFC), and reproducible CLI guide
5. Supplementary Note 4: Scope of claims, dissociation-bias sensitivity, DREAM `GSE199324` wet-lab physical benchmark, full grading versus simple $R$, non-circular spatial verification, `GenericParentMarkers` ceiling, three-tier ambient decontamination, and normal-brain RNA compartment matching
6. Supplementary Data Index (13 consolidated multi-sheet Excel workbooks covering all 119 machine-readable TSV tables)
7. Supplementary References
8. Supplementary Table 1: Pan-atlas 522-signature, four-release EcoTyper (2021–2026), DREAM `GSE199324` wet-lab mixtures, xCell 2.0, 13-study held-out cancer, and normal human DLPFC brain summary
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

**Extended Data Figure 6 | Deep wet-lab physical RNA mixture validation on DREAM `GSE199324` (`S14a–S14e`).**  
**a**, Task 2 parent-abundance Spearman ρ across all 390 physically present non-epithelial signatures stratified by frozen oncology grade across independent human donor Cohort A (n = 48), Cohort B (n = 48), and random mixtures (`RM_36`, n = 36).  
**b**, Task 3A (pure intra-CD4 Clean Grade A/B, n = 12) and Task 3B (277 fine sublineages) partial Spearman ρ across `RM_36`, Cohort A, and Cohort B, confirming reproducible method-order reversal (`Generic` collapses while `Prob_F12` leads).  
**c**, Unmixed purified 22-population sanity check showing median $\\Delta\\log_2(\\mathrm{TPM}+1)$ of target versus sibling CD4, CD8, and cancer lines for `Treg` (11/14 target-top), `Naive_CD4` (3/4), and `Memory_CD4` (4/13, $\\Delta\\log_2$ vs CD8 = −0.41). Inset documents in-vitro DREAM myeloid polarization reversal (`Dendritic_cells` > `Macrophages` for `C1QB`, `C1QC`, `MRC1`, `CD163`).  
**d**, Paired dumbbell plot of all 14 mapped `Treg` signatures in the 60 tumor-like mixtures comparing Raw versus Hierarchical Fine-12 posterior weighting (`14/14` = 100% improved; dashed line marks `Generic_CD4` +0.127).

**Extended Data Figure 7 | Zero-shot 54-tumor unseen-cancer validation, equal-cancer-weight invariance, and Hierarchical Fine-12 leave-one-organ-out audit.**  
**a**, Zero-shot parent-fraction Spearman ρ across all 235 previously cross-lineage-dominated signatures in 54 unseen primary tumors spanning four external cohorts (Wu Breast n = 26, Kim External LUAD n = 11, Lu HCC n = 10, Zhang ccRCC n = 7; exact 64-coalition Shapley rank-1 precision 97.2% above 50% molecular share).  
**b**, Failure-rate invariance across design class (61.5% bulk-designed versus 63.4% scRNA) and equal-cancer weighting (4-cancer 97.8% agreement; 7-cancer 100-tumor 97.3%; intact-tissue linear-UMI priors 60.8–68.6%).  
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
        "All 119 audited result tables are consolidated into 13 thematic multi-sheet Excel workbooks in `manuscript_NM/supplementary_data/` (each containing a formatted `Contents` index sheet), with identical machine-readable `.tsv` tables preserved in `manuscript_NM/tables/`",
    )
    data13_bullet = (
        "\n- **Supplementary Data 13** (`Supplementary_Data_13_DREAM_GSE199324_WetLab_and_ThreeTask_HeadToHead.xlsx`; 8 sheets: `S14a`, `S14a2`, `S14b–S14g`): "
        "Wet-lab physical mRNA mixture validation on DREAM `GSE199324` (White et al., *Nat. Commun.* 15, 7362, 2024; 96 sequenced mixtures across 60 tumor-like [57–85% breast+CRC tumor RNA], 36 random, Cohort A, Cohort B + 22 purified populations; final 13-population Stanford wet-lab `S7–S8` ground truth), covering the raw signature-to-target mapping manifest (`S14a`), separate purified 22-population sanity check (`S14a2`), Task 1 official R CRAN `NMF` v0.28 + verbatim EcoTyper cohort-level 30-bootstrap recovery on omitted (`PMNs`, `Mast`, `PCs`) versus represented lineages (`S14b`), Task 2 parent-abundance benchmark across 390 signatures (`S14c`), Task 3A pure intra-CD4 substates (`S14d`), Task 3B within-broad fine sublineages including granularity-matched 6-gene fine markers (`S14e`), full multi-compartment grading versus simple enrichment $R$ head-to-head across catalog, held-out, DREAM, and brain DLPFC (`S14f`), and the equal-denominator three-task master summary (`S14g`).\n"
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
    ]
    for old, new in nm12_replacements:
        assert old in full_si, f"Missing expected SI block: {old[:80]}"
        full_si = full_si.replace(old, new)

    (NM_DIR / "supplementary_information.md").write_text(full_si, encoding="utf-8")
    print("[OK] Wrote manuscript_NM/supplementary_information.md (Extended Data Figs. 1–10 + Notes 1–4 + Data 1–13 + Tables 1–3!)")


if __name__ == "__main__":
    build_reporting_summary()
    build_supplementary_information()
