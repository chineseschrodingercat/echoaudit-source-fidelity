# EchoAudit

**Official Python package, 522-signature graded catalog, and reproducible analysis code for:**  
*Separating presence, abundance, and state when projecting cell-state signatures onto bulk and spatial transcriptomes*  
Minhao Liu & Zhicheng Peng — Department of Chemistry and Biochemistry, Texas Tech University

---

## Analysis v3.3

A score can track abundance across samples yet fail to detect the same lineage in an individual sample. In 30 PaMIX pancreatic tumor mixtures, the T/NK marker score correlated with T-cell input (Spearman ρ = 0.808). All 30 measurements remained below a cutoff transferred from purified DREAM controls. For B cells and monocytes, response classifiers applied to reconstructed mixtures from six donors gave perfect separation within every donor. Neither classifier had a common separating threshold across donors.

The new materials distinguish the observed separation of scores from performance at a fixed threshold. The comparisons use public data. Physical cell mixtures test known cell inputs. The interferon experiments use measured sorted or single-cell profiles to construct combinations of responding lineages. These combinations share donors and do not establish patient-level diagnostic accuracy.

- [Supplementary Data 16](manuscript/supplementary_data/Supplementary_Data_16_External_Detection_and_Response_Attribution.xlsx) contains the physical inputs and paired scores, threshold intervals, independent study comparisons and exploratory time course.
- [Supplementary Code 1](manuscript/supplementary_code/Supplementary_Code_1.zip) contains the primary calculations, aggregate inputs and generators for Figs. 2 and 4 and Extended Data Fig. 6.
- [Supplementary Code 2](manuscript/supplementary_code/Supplementary_Code_2.zip) contains the external sensitivity analyses, held-out study tests and a standalone research scorer with six example profiles. The scorer uses one sample or a paired baseline and has no established clinical cutoff.
- [The external study register](manuscript/tables/Supplementary_Table_S17t_study_key.tsv) links each analysis identifier to the original study and experimental unit.

The analysis version is separate from the installable echoaudit package, which remains at v1.3.0. The catalog in that library contains 522 signatures. The broader audit includes another 140 held-out oncology signatures and 215 brain signatures.

### Offline reproduction

From the repository root, the first command verifies all 180 tables, 16 workbooks and two archives. The second command runs the two archives in a new directory. Install the pinned dependencies from the archives' requirements.txt files before the numerical run. Use Python 3.13 with the versions in Supplementary Code 2. No remote data access is required for this replay.

    python scripts/nm_analysis/verify_analysis.py
    python scripts/nm_analysis/verify_analysis.py --rerun replication_v33

Supplementary Code 1 checks 35 outputs. Supplementary Code 2 checks the 19 computed tables S17a–s and the study key S17t. Primary data retain their original terms. Checksums for TSVs use LF line endings.

To regenerate the new panels directly from the manuscript tables, use Arial and Matplotlib 3.10 and run

    python scripts/nm_analysis/generate_nm_v33_panels.py
    python scripts/nm_analysis/generate_nm_v33_ed6.py

The current panel scripts supersede the earlier plots for these three figures. S15d,e now name the empirical negative-control quantile explicitly. An empirical 95th percentile is a calibration rule, with specificity measured separately on held-out negatives.

---

## Overview

**EchoAudit** provides an equal-denominator source-fidelity Analysis framework and Python toolkit for separating three biological inference claims in bulk RNA-seq and spatial transcriptomics: **physical lineage presence (Task 1)**, **parent-lineage abundance (Task 2)**, and **parent-conditioned intra-lineage cell state (Task 3)**.

This repository accompanies the manuscript and includes:

- **Installable Python package & CLI (`echoaudit` v1.3.0, MIT license)** — searchable 522-signature reference catalog across 18 frameworks, deterministic four-axis Grades A–D, discrete gene-level purification, threshold-free physical mass-action posterior weighting (`EchoAudit-Prob`, unified default `γ = 2.0`) for **Coarse-6** compartments, **Hierarchical Fine-12** sublineages (`P_broad × P_sibling`), and **non-oncology custom-tissue references** (validated in normal human brain cortex), two-stage gated NMF state recovery, exact cooperative Shapley attribution, and vectorized stratified Breslow Cox re-attribution.
- **Analysis and figure scripts (`scripts/`)** — covering:
  - **Wet-lab physical RNA mixtures (`DREAM GSE199324`)**: 96 Illumina-sequenced in-vitro mixtures (60 tumor-like 57–85% breast+CRC RNA + 36 random, with distinct immune inputs and shared tumor, fibroblast and endothelial materials across panels A and B) plus 22 unmixed purified populations evaluated across Task 1 (official CRAN `NMF` v0.28 + verbatim `lib/ecotyper.R` cohort-level recovery on omitted vs represented lineages), Task 2 (parent abundance across 390 signatures), Task 3A (31 intra-CD4 substates controlling for total CD4 RNA), and Task 3B (277 within-broad fine sublineages, including granularity-matched 6-gene fine markers across 274 matched sets).
  - **Oncology pan-atlas & held-out validation**: 100 scRNA-seq tumor biopsies across 7 solid cancers (plus biopsy-site and Shapley-algorithm sensitivity in `S13d`), 13 independent 2020–2026 held-out studies (140 verbatim signatures; screened from 39 candidates), 5-organ intact FFPE spatial transcriptomics (Visium HD 8 µm + 4-organ Xenium Prime 5K with 0%-overlap same-slide resolution coarsening), four microenvironment-free controls (DepMap 24Q4, PDX, real-bulk bladder PDOs, and three-tier ambient-RNA-decontaminated LOCO lineage ablation), 5-seed causal SCNA imputation simulations, 7 CPTAC proteomics cohorts (*n* = 770 incl. OOD CNS GBM with signed parent & proliferation correlations), TCGA Pan-Cancer (*n* = 8,086), 6 clinical ICB trials (*n* = 662), and official `xCell 1.0` / `xCell 2.0` / `TIDE` / `BayesPrism` audits.
  - **Non-neoplastic normal human brain validation (`Huuki-Myers et al., 2025`)**: 215 curated published human brain signatures (0 zero-matched after resolving Seurat duplicate suffixes) evaluated under the identical canonical fixed-background 128-coalition Shapley framework across 19 postmortem DLPFC blocks (10 donors, 56,447 nuclei, 110 paired real bulk libraries across six extraction protocols, and orthogonal RNAScope/immunofluorescence microscopy).
- **180 result tables** in 16 indexed Excel workbooks and matched TSV files. The early dataset manifest and supplemental study key document the study inputs.

---

## Repository structure

```text
echoaudit-source-fidelity/
├── README.md
├── LICENSE                          # MIT License
├── config.example.yaml              # Optional custom root / Rscript path configuration
├── data/
│   └── DATA_MANIFEST.tsv            # Public dataset registry (accessions & checksums)
├── echoaudit_pkg/                   # Installable Python package `echoaudit` (v1.3.0)
│   ├── pyproject.toml
│   ├── src/echoaudit/               # Core library, CLI & bundled reference tables
│   ├── examples/                    # Out-of-sample LOCO gene reference table
│   └── tests/                       # 32 automated unit & integration tests (pytest)
├── manuscript/
│   ├── supplementary_data/          # 16 multi-sheet Excel workbooks (Supplementary Data 1–16)
│   ├── supplementary_code/          # Two offline reproduction archives
│   └── tables/                      # All 180 machine-readable supplementary TSV tables (S1–S17t)
└── scripts/
    ├── paths.py                     # Centralized path resolution (ECHOAUDIT_ROOT / config.yaml)
    ├── download/                    # Public resource retrieval & reference export scripts
    ├── analysis/                    # Core oncology, DREAM GSE199324 & DLPFC brain scripts
    ├── nm_analysis/                 # Nature Methods Analysis figure, table & export scripts
    ├── figures/                     # Additional publication figure & workbook builders
    └── manuscript/                  # Manuscript DOCX/PDF export utilities
```

---

## Installation

Python 3.9 or newer is required (tested on Python 3.13; core runtime dependencies: `numpy>=1.23`, `pandas>=1.5`, `scipy>=1.10`; optional test dependencies: `pytest>=7.0`, `statsmodels>=0.14`).

```bash
git clone https://github.com/chineseschrodingercat/echoaudit-source-fidelity.git
cd echoaudit-source-fidelity
pip install -e ./echoaudit_pkg
```

Verify the installation with the automated test suite (32 tests, ~2.5 s) and self-contained offline demo:

```bash
pytest echoaudit_pkg/tests
echoaudit demo
```

---

## Quickstart

### 1. Query the bundled 522-signature graded catalog

```bash
echoaudit lookup --summary
echoaudit lookup CD8 --grade A
echoaudit lookup S06 --library EcoTyper --grade D --out ce7_flagged.tsv
```

### 2. Run the offline synthetic audit & purification demo

```bash
echoaudit demo
```

### 3. Purify custom gene signatures (`echoaudit purify`)

Prepare a tab-delimited file (`signatures.tsv`) with columns `sig_id`, `gene`, and `named_parent` (`Neutrophil`, `myeloid`, `epithelial`, `T_NK`, `B`, or `stroma`):

```bash
echoaudit purify \
  --signatures signatures.tsv \
  --reference echoaudit_pkg/examples/echopurge_reference_table_loco.tsv.gz \
  --out purified_signatures.tsv
```

### 4. Grade a custom audit metrics table (`echoaudit grade`)

```bash
echoaudit grade --input metrics.tsv --out grade_card.tsv
```

### 5. Threshold-free Coarse-6, Hierarchical Fine-12, and non-oncology posterior weighting (`echoaudit weight`)

Compute continuous source-origin weights $w_g(p) \in [0, 1]$ with zero discrete gene cutoffs for **Coarse-6** (`T_NK`, `myeloid`, `stroma`, `B`, `Neutrophil`) or **Hierarchical Fine-12** (`CD8_T`, `CD4_T`, `NK`, `Macrophage`, `DC`, `Mast`, `Fibroblast`, `Endothelial`, `B_cell`, `Plasma`) parents:

```bash
echoaudit weight \
  --signatures signatures.tsv \
  --reference echoaudit_pkg/examples/echopurge_reference_table_loco.tsv.gz \
  --gamma 2 \
  --out posterior_weights.tsv
```

> **Non-oncology tissues:** Because `EchoAudit-Prob` depends only on compartment expression rates ($\mu_{g,k}$) and empirical transcript mass fractions ($f_k$), users working outside solid tumors (e.g., normal human cortex snRNA-seq in `scripts/analysis/v9_brain_dlpfc_source_fidelity.py`) can pass any custom single-cell compartment-CPM reference table to `compute_mass_action_posterior(..., use_depmap_envelope=False)` with no code changes.

### 6. Python API

```python
import pandas as pd
from echoaudit import (
    catalog_summary,
    compute_hierarchical_fine12_posterior,
    compute_mass_action_posterior,
    grade_signature_table,
    load_catalog,
    lookup_signature,
    purify_catalog,
    score_hierarchical_fine12_signature,
    score_probabilistic_catalog,
)
from echoaudit.io_utils import load_reference_table, load_signatures_tsv

cat_df = load_catalog()
cd8_grade_a = lookup_signature("CD8", grade="A")

sig_genes, sig_parents = load_signatures_tsv("signatures.tsv")
ref_df = load_reference_table("echoaudit_pkg/examples/echopurge_reference_table_loco.tsv.gz")
summary_df, purified_map, collapse_df = purify_catalog(sig_genes, sig_parents, ref_df)
graded_df = grade_signature_table(pd.read_table("metrics.tsv"), strict=True)
```

---

## Supplementary Data workbooks (180 tables across 16 workbooks)

All 180 audited result tables (numbered `S1` through `S17t`, backing **Main Figs. 1–5**, **Table 1**, and **Extended Data Figs. 1–10**) are consolidated into 16 thematic multi-sheet Excel workbooks in [`manuscript/supplementary_data/`](manuscript/supplementary_data/), with identical machine-readable `.tsv` tables in [`manuscript/tables/`](manuscript/tables/):

| Workbook | Sheets | Contents |
| :--- | :---: | :--- |
| `Supplementary_Data_1_Data_Manifest_and_Catalog.xlsx` | 5 | Public dataset registry (`S1`), 4-release EcoTyper summary (`S1a`), 22-library benchmark (`S1b`), 522-signature catalog & genes (`S2a–S2b`) |
| `Supplementary_Data_2_Negative_Controls_PDO_PDX_Gating.xlsx` | 15 | DepMap, PDX (`GSE183187`), real-bulk bladder PDOs (`GSE103990`), block-permutation nulls, spike-ins, gated recovery & 3-tier LOCO ambient RNA decontamination (`S3a–S3o`) |
| `Supplementary_Data_3_SCNA_Cytobands_and_Causal_NNLS.xlsx` | 10 | DepMap cis DNA-CN, focal cytobands, independent 5-seed causal NNLS → EcoTyper KL-NMF closed loop (`S4f–S4g`), Gavish 41 Cancer MPs decomposition (`S4h–S4i`), and 30%-shared stress test (`S4j`) |
| `Supplementary_Data_4_PanAtlas_522_GradeCard_and_Robustness.xlsx` | 10 | Within-lineage rank, complete 522-signature Grade Card, 4- & 7-cancer equal-weight robustness, `B = 2,000` gene-overlap-aware inference (`S6d–S6e`), grade sensitivity (`S6f`), UMI vs Shapley (`S6g`), and intact-tissue dissociation-bias priors (`S6h`) |
| `Supplementary_Data_5_FiveOrgan_Spatial_VisiumHD_and_Xenium5K.xlsx` | 10 | CRC Visium HD 8 µm & 56 µm disjoint empty-tile co-localization (`S7a–S7c`), 4-organ Xenium Prime 5K (`S7d–S7h`), and strictly 0%-overlap non-circular Xenium gating & same-slide resolution coarsening (`S7i–S7j`) |
| `Supplementary_Data_6_TIDE_and_xCell_Audits.xlsx` | 9 | Official TIDE audit, full `xCell 1.0` spillover audit (`S8a–S8c`), and official `xCell 2.0` multi-modal audit across `PanCancer`, `TMECompendium`, and `BlueprintEncode` (`S8d–S8i`) |
| `Supplementary_Data_7_TCGA_IMvigor210_and_6Trial_ICB.xlsx` | 11 | Unified TCGA Cox (*n* = 8,086), IMvigor210 CD8 IHC / BOR / TMB-OS (`S9k`), strict cancer-holdout 6-trial & 5-OS-only ICB sensitivity (`S9e–S9h, S9j`), and patient-level bootstrap (`S9l`) |
| `Supplementary_Data_8_CPTAC_7Cohorts_770Tumors_Proteomics.xlsx` | 2 | 7-cohort CPTAC paired RNA-seq + TMT mass-spectrometry proteomics validation (*n* = 770 incl. OOD CNS GBM with signed parent & proliferation correlations; `S9i`) and unified `GenericParentMarkers` ceiling & Grade D split (`S9m`) |
| `Supplementary_Data_9_LOCO_Titration_Unseen54_RealBulk_Fine12.xlsx` | 18 | Strict outer-fold LOCO head-to-head baselines, 60-configuration Pareto grid, 6-way ablation, within-lineage collapse audit, Visium HD 11-fine enrichment, non-circular bladder state titration (`157` signatures), `EchoAudit-Prob` (`γ = 2` and `γ = 3`) across LOCO, IMvigor210 CD8 IHC, 54 unseen scRNA tumors + exact 64-coalition Shapley (`S10p`), Wu 24 real matched bulk RNA-seq, 45-tumor Hierarchical Fine-12 LOO, strict 2-fold cross-donor bladder titration with generic parent controls (`S10q`), and MP-stratified abundance vs conditioned state trade-off (`S10a–S10r`) |
| `Supplementary_Data_10_Native_BayesPrism_MCMC_and_R_Parity.xlsx` | 6 | Converged native two-stage BayesPrism (6,000/3,000/5, MAP $\sigma = 2$) coarse & Fine-12 proportions, $\hat{R}$/ESS, and official R 4.6.2 CRAN `NMF` v0.28 / `nnls` v1.6 parity (`S11a–S11f`) |
| `Supplementary_Data_11_HeldOut_2020_2026_13Papers_StressTest.xlsx` | 11 | PRISMA 39-candidate screening manifest (`S12k`) and zero-leakage held-out validation of frozen `echoaudit` v1.3.0 across 13 independent 2020–2026 studies (`S12a–S12j`) |
| `Supplementary_Data_12_Normal_Human_Brain_DLPFC_Validation.xlsx` | 4 | Non-neoplastic normal human prefrontal cortex validation (Huuki-Myers et al., *Genome Biol.* 2025; 215 curated brain signatures, unified canonical $2^7$ Shapley, donor-level CV, paired real bulk & RNAScope/IF; `S13a–S13c`) plus Shapley algorithm & biopsy-site sensitivity (`S13d`) |
| `Supplementary_Data_13_DREAM_GSE199324_WetLab_and_ThreeTask_HeadToHead.xlsx` | 8 | Public physical RNA mixture benchmark (`DREAM GSE199324`): raw target mapping (`S14a`), purified 22-population check (`S14a2`), Task 1 official CRAN `NMF` EcoTyper recovery (`S14b`), Task 2 parent abundance (`S14c`), Task 3A intra-CD4 (`S14d`), Task 3B 277 fine sublineages with 6-gene fine marker baseline (`S14e`), full grading vs simple enrichment $R$ (`S14f`), and 3-task master summary (`S14g`) |
| `Supplementary_Data_14_NM_v2_Variance_All10Ecotypes_TCGA_LOD_BinProp.xlsx` | 15 | Cross-tumor standardized bulk variance decomposition across 46 & 100 tumors (`S15a`), intact-prior canonical Shapley (`S15b`), DREAM omitted-lineage marker verification (`S15c`), Task 1 sensitivity at the empirical negative-control 95th percentile (`S15d–S15e`), all-10 carcinoma ecotypes & pan-TCGA 9,234-tumor + overlapping 5,804-tumor EcoTyper discovery GISTIC2 CN (`S15f–S15h`), Visium HD total-UMI control (`S15i`), non-circular scRNA-only MP audit (`S15j`), Dataset Role Matrix (`S15k`), Xenium 5K bin score vs true cell proportion & classified coverage (`S15l–S15m`), and primary-source design-class provenance labels plus pooled failure rates with 95% Wilson CIs across all 22 catalog libraries and 13 held-out studies (`S15n–S15o`) |
| `Supplementary_Data_15_State_Attribution_and_Detection_Calibration.xlsx` | 26 | IFN source substitution, training and external donors, sensitivity to abundance and negative-control calibration (S16a–z) |
| `Supplementary_Data_16_External_Detection_and_Response_Attribution.xlsx` | 20 | PaMIX, GeoMx, study holdouts, donor threshold intervals, exposure time and model coefficients (S17a–t) |

---

## Reproducing the manuscript

### Data acquisition

The repository supplies processed inputs for the documented analyses. Original data remain available from the respective providers under their terms. Consult the [dataset manifest](data/DATA_MANIFEST.tsv), the sample records in Supplementary Code 1 and [S17t](manuscript/tables/Supplementary_Table_S17t_study_key.tsv).

Key retrieval and benchmarking scripts include:

- **DREAM `GSE199324` wet-lab physical RNA mixtures**: `scripts/download/download_dream_gse199324.py`, `scripts/analysis/v10_dream_preregister_map.py`, `scripts/analysis/v10_dream_task1_official_ecotyper.py`, `scripts/analysis/v10_dream_gse199324_validation.py`
- **Normal human prefrontal cortex (DLPFC; Huuki-Myers et al. 2025) & Shapley/biopsy sensitivity**: `scripts/download/fetch_dlpfc_huukimyers2025.R`, `scripts/download/aggregate_dlpfc_h5_fast.py`, `scripts/analysis/v9_curate_brain_signatures.py`, `scripts/analysis/v9_brain_dlpfc_source_fidelity.py`, `scripts/analysis/v10_shapley_and_biopsy_sensitivity.py`
- **Official R CRAN `NMF` v0.28 / `xCell 2.0` parity, non-circular 0%-overlap Xenium 5K coarsening, `GenericParentMarkers` ceiling & PRISMA audit**: `scripts/analysis/v8_official_r_ecotyper_xcell2_parity.py`, `scripts/analysis/v8_xenium5k_noncircular_audit.py`, `scripts/analysis/v8_generic_baseline_and_graded_audit.py`, `scripts/analysis/v8_dissociation_and_prisma_audit.py`, `scripts/analysis/v8_heldout_prisma_exact.py`
- **Variance decomposition, all-10 ecotypes, TCGA 9,234-tumor GISTIC2 CN, Task 1 calibration, non-circular MP audit & Xenium bin-proportion**: `scripts/analysis/v11_m1_variance_and_m3_intact_shapley.py`, `scripts/analysis/v11_m5_m6_dream_purity_lod_and_cohorts.py`, `scripts/analysis/v11_m7_all10_ecotypes_tcga_depmap_vhd.py`, `scripts/analysis/v11_m8_noncircular_and_m11_xenium_binprop.py`
- **Figures and supporting analyses.** The main generator at `scripts/nm_analysis/generate_nm_v3_main_figs.py` uses the v3.3 replacements for Figs. 2 and 4. The Extended Data generator uses the updated Fig. 6. Some legacy panels require separately retrieved sources. Use the v3.3 programs above for the directly reproducible figures. Earlier package-building utilities are retained for provenance.

### Path configuration

All core scripts resolve directories through `scripts/paths.py`. By default they use the repository root and detect `Rscript` from `PATH`. Copy `config.example.yaml` to `config.yaml` or set `ECHOAUDIT_ROOT` / `ECHOAUDIT_RSCRIPT` to point to a custom data workspace.

---

## Citation

For analyses using the v3.3 data, cite the repository version and the original data providers listed in the supplement.


Liu, M. & Peng, Z. EchoAudit. Analysis v3.3 (2026). [Source code and data](https://github.com/chineseschrodingercat/echoaudit-source-fidelity).


## License

MIT License. See [LICENSE](LICENSE).
