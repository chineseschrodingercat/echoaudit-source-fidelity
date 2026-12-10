# EchoAudit

**Official Python package, 522-signature graded catalog, and reproducible analysis code for:**  
*Source fidelity of cell-state and ecosystem signatures in bulk and spatial transcriptomics*  
Minhao Liu & Zhicheng Peng — Department of Chemistry and Biochemistry, Texas Tech University

---

## Overview

**EchoAudit** provides a pre-deployment standard for testing whether bulk RNA-seq and multi-cell spatial gene signatures genuinely originate from their named parent cell lineage rather than abundant bystander compartments, shared malignant transcriptional programs, or somatic copy-number dosage.

This repository accompanies the manuscript and includes:

- **Installable Python package & CLI (`echoaudit` v1.3.0, MIT license)** — searchable 522-signature reference catalog across 18 frameworks, deterministic four-axis Grades A–D, discrete gene-level purification, threshold-free physical mass-action posterior weighting (`EchoAudit-Prob`, unified default `γ = 2.0`) for both **Coarse-6** compartments and **Hierarchical Fine-12** sublineages (`P_broad × P_sibling`), two-stage gated NMF state recovery, exact 128-coalition Shapley attribution, and vectorized stratified Breslow Cox re-attribution.
- **Complete reproducible analysis & figure pipeline (`scripts/`)** — covering 100 primary scRNA-seq tumors across 7 solid cancers, 5-organ intact FFPE spatial transcriptomics (Visium HD 8 µm + 4-organ Xenium Prime 5K), four zero-TME negative controls (DepMap 24Q4, PDX, real-bulk bladder PDOs, and three-tier ambient-RNA-decontaminated LOCO lineage ablation), 5-seed causal SCNA imputation simulations, 7 CPTAC proteomics cohorts (*n* = 770 incl. OOD CNS GBM), TCGA Pan-Cancer (*n* = 8,086), 6 clinical ICB trials (*n* = 662), official `xCell 1.0` / `xCell 2.0` / `TIDE` / `BayesPrism` audits, and a zero-leakage held-out validation across 13 independent 2020–2026 studies (140 verbatim signatures).
- **All 102 audited result tables** — packaged both as 11 consolidated multi-sheet Excel workbooks (`manuscript/supplementary_data/`) and as machine-readable TSV files (`manuscript/tables/`), together with a complete public dataset manifest with accessions and SHA-256 checksums (`data/DATA_MANIFEST.tsv`).

---

## Repository structure

```text
echoaudit-source-fidelity/
├── README.md
├── LICENSE                          # MIT License
├── config.example.yaml              # Optional custom root / Rscript path configuration
├── data/
│   └── DATA_MANIFEST.tsv            # Public dataset registry (58 entries, accessions & checksums)
├── echoaudit_pkg/                   # Installable Python package `echoaudit` (v1.3.0)
│   ├── pyproject.toml
│   ├── src/echoaudit/               # Core library, CLI & bundled reference tables
│   ├── examples/                    # Out-of-sample LOCO gene reference table
│   └── tests/                       # 31 automated unit & integration tests (pytest)
├── manuscript/
│   ├── supplementary_data/          # 11 multi-sheet Excel workbooks (Supplementary Data 1–11)
│   └── tables/                      # All 102 machine-readable supplementary TSV tables
└── scripts/
    ├── paths.py                     # Centralized path resolution (ECHOAUDIT_ROOT / config.yaml)
    ├── download/                    # Public resource retrieval & reference export scripts
    ├── analysis/                    # Core auditing, benchmarking & statistical scripts
    ├── figures/                     # Publication figure & supplementary workbook builders
    └── manuscript/                  # Manuscript DOCX/PDF export utilities
```

---

## Installation

Python 3.9 or newer is required.

```bash
git clone https://github.com/chineseschrodingercat/echoaudit-source-fidelity.git
cd echoaudit-source-fidelity
pip install -e ./echoaudit_pkg
```

Verify the installation with the automated test suite (31 tests, ~2.5 s) and self-contained offline demo:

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

`echoaudit demo` runs without external downloads on four synthetic signatures covering Grade A positive controls, a mixed myeloid–stromal signature rescued by purification, and an unrescuable copy-number-linked signature:

```bash
echoaudit demo
```

### 3. Purify custom gene signatures (`echoaudit purify`)

Prepare a tab-delimited file (`signatures.tsv`) with columns `sig_id`, `gene`, and `named_parent` (`Neutrophil`, `myeloid`, `epithelial`, `T_NK`, `B`, or `stroma`):

```tsv
sig_id	gene	named_parent
My_CD8_Panel	CD3D	T_NK
My_CD8_Panel	CD3E	T_NK
My_CD8_Panel	CD8A	T_NK
My_CD8_Panel	CD8B	T_NK
My_CD8_Panel	GZMB	T_NK
My_CD8_Panel	EPCAM	T_NK
My_CD8_Panel	KRT19	T_NK
```

Run out-of-sample gene-level purification using the bundled leave-one-cancer-out reference:

```bash
echoaudit purify \
  --signatures signatures.tsv \
  --reference echoaudit_pkg/examples/echopurge_reference_table_loco.tsv.gz \
  --out purified_signatures.tsv
```

In this example, `EPCAM` and `KRT19` are removed by the pure-cancer expression ceiling (`dropped_depmap_expr = 2`) while the five T-cell markers are retained (`RESCUED_PURIFIED`). Output columns report per-signature status (`RETAINED_CLEAN`, `RESCUED_PURIFIED`, `FLAGGED_UNRESCUABLE`, or `EXEMPT_EPITHELIAL_NATIVE`), per-filter drop counts, within-lineage collapse warnings, and `purified_genes`.

### 4. Grade a custom audit metrics table (`echoaudit grade`)

Provide a tab-delimited metrics table containing `sig_id`, `named_parent`, `strict_cell_type`, `cross_lineage_dominated`, `med_parent_shap_pct`, and `med_parent_R` (plus optional `DepMap_899_med_log2TPM` and `DepMap_med_cis_DNA_CN_rho`):

```bash
echoaudit grade --input metrics.tsv --out grade_card.tsv
```

### 5. Threshold-free Coarse-6 and Hierarchical Fine-12 posterior weighting (`echoaudit weight`)

Compute continuous source-origin weights $w_g(p) \in [0, 1]$ with zero discrete gene cutoffs for either **Coarse-6** (`T_NK`, `myeloid`, `stroma`, `B`, `Neutrophil`) or **Hierarchical Fine-12** (`CD8_T`, `CD4_T`, `NK`, `Macrophage`, `DC`, `Mast`, `Fibroblast`, `Endothelial`, `B_cell`, `Plasma`) parents:

```bash
echoaudit weight \
  --signatures signatures.tsv \
  --reference echoaudit_pkg/examples/echopurge_reference_table_loco.tsv.gz \
  --gamma 2 \
  --out posterior_weights.tsv
```

> **Non-oncology tissues:** Because `EchoAudit-Prob` depends only on compartment expression rates ($\mu_{g,k}$) and empirical transcript mass fractions ($f_k$), users working outside solid tumors (e.g., brain snRNA-seq, plasma cell-free RNA, or fibrotic tissues) can supply any custom single-cell compartment-CPM reference table to `compute_mass_action_posterior` with no code changes.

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

# Query the bundled 522-signature graded catalog
cat_df = load_catalog()
cd8_grade_a = lookup_signature("CD8", grade="A")

# Purify custom signatures and grade metrics
sig_genes, sig_parents = load_signatures_tsv("signatures.tsv")
ref_df = load_reference_table("echoaudit_pkg/examples/echopurge_reference_table_loco.tsv.gz")
summary_df, purified_map, collapse_df = purify_catalog(sig_genes, sig_parents, ref_df)

graded_df = grade_signature_table(pd.read_table("metrics.tsv"), strict=True)
```

---

## Supplementary Data workbooks (102 tables)

All 102 audited result tables are consolidated into 11 thematic multi-sheet Excel workbooks in [`manuscript/supplementary_data/`](manuscript/supplementary_data/), with identical machine-readable `.tsv` tables in [`manuscript/tables/`](manuscript/tables/):

| Workbook | Sheets | Contents |
| :--- | :---: | :--- |
| `Supplementary_Data_1_Data_Manifest_and_Catalog.xlsx` | 5 | Public dataset registry (`S1`), 4-release EcoTyper summary (`S1a`), 22-library benchmark (`S1b`), 522-signature catalog & genes (`S2a–S2b`) |
| `Supplementary_Data_2_Negative_Controls_PDO_PDX_Gating.xlsx` | 15 | DepMap, PDX (`GSE183187`), real-bulk bladder PDOs (`GSE103990`), block-permutation nulls, spike-ins, gated recovery & 3-tier LOCO ambient RNA decontamination (`S3a–S3o`) |
| `Supplementary_Data_3_SCNA_Cytobands_and_Causal_NNLS.xlsx` | 10 | DepMap cis DNA-CN, focal cytobands, independent 5-seed causal NNLS → EcoTyper KL-NMF closed loop (`S4f–S4g`), Gavish 41 Cancer MPs decomposition (`S4h–S4i`), and 30%-shared stress test (`S4j`) |
| `Supplementary_Data_4_PanAtlas_522_GradeCard_and_Robustness.xlsx` | 9 | Within-lineage rank, complete 522-signature Grade Card, 4- & 7-cancer equal-weight robustness, `B = 2,000` gene-overlap-aware inference (`S6d–S6e`), frozen vs strict-tier grade sensitivity (`S6f`), and discovery same-6 UMI vs Shapley reconciliation (`S6g`) |
| `Supplementary_Data_5_FiveOrgan_Spatial_VisiumHD_and_Xenium5K.xlsx` | 8 | CRC Visium HD 8 µm unconditional P/O/U bounds, 56 µm disjoint empty-tile co-localization, 4-organ Xenium Prime 5K (`S7d–S7f`), unconfounded same-slide resolution coarsening (`S7g`), and 56 µm zero-anchor miss-rate (`S7h`) |
| `Supplementary_Data_6_TIDE_and_xCell_Audits.xlsx` | 9 | Official TIDE audit, full `xCell 1.0` spillover audit (`S8a–S8c`), and official `xCell 2.0` multi-modal audit across `PanCancer`, `TMECompendium`, and `BlueprintEncode` (`S8d–S8i`) |
| `Supplementary_Data_7_TCGA_IMvigor210_and_6Trial_ICB.xlsx` | 11 | Unified TCGA Cox (*n* = 8,086), IMvigor210 CD8 IHC / BOR / matched complete-case `n = 272` TMB-OS (`S9k`), strict cancer-holdout 6-trial & 5-OS-only ICB sensitivity (`S9e–S9h, S9j`), and `B = 1,000` paired patient-level bootstrap (`S9l`) |
| `Supplementary_Data_8_CPTAC_7Cohorts_770Tumors_Proteomics.xlsx` | 1 | 7-cohort CPTAC paired RNA-seq + TMT mass-spectrometry proteomics validation (*n* = 770 incl. OOD CNS GBM; `S9i`) |
| `Supplementary_Data_9_LOCO_Titration_Unseen54_RealBulk_Fine12.xlsx` | 18 | Strict-LOCO baselines, 60-config Pareto grid, 6-way ablation, non-circular & strict 2-fold donor-split titration (`S10q`), 54 unseen scRNA tumors + exact 64-coalition Shapley (`S10p`), Wu 24 real bulk, MP-stratified PF vs Part trade-off (`S10r`), and 45-tumor Hierarchical Fine-12 |
| `Supplementary_Data_10_Native_BayesPrism_MCMC_and_R_Parity.xlsx` | 6 | Converged native two-stage BayesPrism (6,000/3,000/5, MAP $\sigma = 2$) coarse & Fine-12 proportions, $\hat{R}$/ESS & R 4.6.2 parity (`S11a–S11f`) |
| `Supplementary_Data_11_HeldOut_2020_2026_13Papers_StressTest.xlsx` | 10 | Zero-leakage held-out validation of frozen `echoaudit` v1.3.0 across 13 independent 2020–2026 studies (140 verbatim signatures) including unseen 54-tumor exact 64-coalition Shapley (`S12a–S12j`) |

---

## Reproducing the manuscript

### Data acquisition

Raw single-cell, spatial, DepMap, CPTAC, TCGA, and clinical bulk cohorts are not redistributed here due to size and third-party licensing. Every public dataset, accession/URL, expected local path, and SHA-256 checksum is documented in [`data/DATA_MANIFEST.tsv`](data/DATA_MANIFEST.tsv).

Scripts in `scripts/download/` retrieve public signature repositories, supplementary tables, DepMap 24Q4, and TCGA Pan-Cancer Atlas resources and build the 522-signature catalog:

```bash
python scripts/download/download_ecotyper_and_ecosystems.py
python scripts/download/download_cns_and_bulk_signatures.py
python scripts/download/download_depmap_and_tcga.py
python scripts/download/download_additional_repos.py
python scripts/download/download_supplementary_tables.py
Rscript scripts/download/export_rda_signatures.R
Rscript scripts/download/export_spatial_ecotyper.R
Rscript scripts/download/export_xcell2_refs.R
python scripts/download/build_catalog_and_manifest.py
```

Place primary external cohorts at the paths specified in `data/DATA_MANIFEST.tsv`:

- **Discovery scRNA-seq (46 tumors):** Pelka CRC (`GSE178341`), Zilionis NSCLC (`GSE127465`), Pozniak melanoma (`EGAD00001009291` / `doi:10.48804/GSAXBN`), Tran bladder (`GSE267718`)
- **Unseen scRNA-seq & matched real bulk (54 tumors):** Wu breast (`GSE176078`, incl. 24 matched real bulk), Kim LUAD (`GSE131907`), Lu HCC (`GSE149614`), Zhang ccRCC (`GSE159115`)
- **Intact spatial transcriptomics (5 organs):** de Oliveira FFPE CRC Visium HD (`GSE280318`), 10x Genomics public Xenium Prime 5K FFPE Lung, Breast, Ovarian, and Prostate datasets
- **Negative controls & pre-trained references:** DepMap 24Q4, Petrosyan BCM breast PDX (`GSE183187`), Lee human bladder PDOs (`GSE103990`), official `xCell 2.0` references (`dviraran/xCell2refs`)
- **Proteomics & clinical cohorts:** 7 CPTAC cohorts via cBioPortal (`brca_cptac_2020`, `luad_cptac_2020`, `lusc_cptac_2021`, `coad_cptac_2019`, `ucec_cptac_2020`, `paad_cptac_2021`, `gbm_cptac_2021`), TCGA Pan-Cancer Atlas, and 6 ICB trials (`IMvigor210CoreBiologies`, Rose `GSE176307`, Liu 2019, Riaz `GSE91061`, Hugo `GSE78220`, Jung `GSE135222`)

### Path configuration

All scripts resolve directories through `scripts/paths.py`. By default they use the repository root and detect `Rscript` from `PATH`. To point scripts at an external data directory or specific R executable, copy `config.example.yaml` to `config.yaml` or set environment variables:

```bash
export ECHOAUDIT_ROOT=/path/to/workspace
export ECHOAUDIT_RSCRIPT=/usr/bin/Rscript
```

### Mapping of manuscript display items to scripts

| Manuscript item | Primary script(s) |
| :--- | :--- |
| **Manifest & 522-signature catalog** (`S1`, `S2a–S2b`) | `scripts/download/build_catalog_and_manifest.py` |
| **Fig. 1; ED Fig. 1, 6b; ED Table 1** (`S1a–b`, `S3a–d`, `S3j–k`, `S6`) | `pan_atlas_46tumors_audit.py`, `echoaudit_benchmark.py`, `ecotyper_*_depmap.py`, `bayesprism_native_and_controls.py`, `pdo_real_bulk_negative_control.py`, `v5_unified_gamma2_and_equalweight_audit.py` |
| **Fig. 2; ED Figs. 6a, 9** (`S4a–S4j`, `S5a–S5b`: within-lineage, cis DNA-CN, independent 5-seed causal NNLS/EcoTyper loop, Gavish 41 MPs) | `within_lineage_expression.py`, `depmap_dna_copynumber.py`, `cytoband_scna_enrichment.py`, `lymphoma_cytoband_enrichment.py`, `scna_causal_intervention_sim.py`, `v7_m04_scna_independent_5seed.py`, `gavish_mp41_mechanistic_decomp.py` |
| **Fig. 3; ED Figs. 2b, 7c–d** (`S7a–S7h`, `S10g`: 5-organ Visium HD & Xenium Prime 5K + same-slide resolution coarsening) | `visium_hd_spatial_audit.py`, `fixed_truth_baselines_spatial_cox.py`, `xenium5k_4cancers_spatial.py`, `v7_m06_xenium_same_slide_resolution.py`, `v5_unified_gamma2_and_equalweight_audit.py` |
| **Fig. 4; ED Fig. 3** (`S8a–S8b`, `S9a`, `S9d–e`, `S9g–h`, `S9j–l`: TCGA Cox, TIDE, IMvigor210 & strict-LOCO 6-trial ICB + patient-level bootstrap) | `tcga_cox_reattribution.py`, `tcga_nonparent_cox.py`, `fixed_truth_baselines_spatial_cox.py`, `tide_stratified_and_r_parity.py`, `dual_gated_nmf_fine_subtypes_ihc.py`, `icb_6cohort_reproducibility.py`, `v7_m08_m11_icb_strict_loco_and_bootstrap.py` |
| **Fig. 5; ED Figs. 2a, 2c, 4, 5, 6b–c** (`S3e–o`, `S8c–i`, `S10a–f`, `S10j`, `S11a–f`: gated recovery, 3-tier ambient decontamination, `xCell 1.0/2.0`, LOCO baselines, BayesPrism, R parity) | `echopurge_loco_ablation.py`, `loco_ambient_decontamination_audit.py`, `xcell2_source_fidelity_audit.py`, `xcell2_realbulk_cptac_pdo_audit.py`, `fixed_truth_baselines_spatial_cox.py`, `bayesprism_native_and_controls.py`, `dual_gated_nmf_fine_subtypes_ihc.py`, `probabilistic_source_weighting.py`, `pdo_real_bulk_negative_control.py` |
| **Fig. 6; ED Figs. 6c, 7a–b** (`S9b–c`, `S9f`, `S9i`, `S10h–i`, `S10k–l`, `S10n`, `S10q–r`: 7 CPTAC cohorts, Wu 24 real bulk, CD8 IHC, strict 2-fold donor-split titration) | `cptac_7cohorts_proteomics.py`, `unseen54_zeroshot_and_realbulk.py`, `dual_gated_nmf_fine_subtypes_ihc.py`, `noncircular_state_titration_and_controls.py`, `v7_m05_donor_split_state_validation.py`, `probabilistic_source_weighting.py`, `v5_unified_gamma2_and_equalweight_audit.py` |
| **ED Fig. 8** (`S6b–c`, `S6f–g`, `S10m`, `S10o–p`: 54 unseen tumors + exact 64-coalition Shapley, equal-cancer weights, 45-tumor Hierarchical Fine-12) | `build_unseen54_scrna_cache.py`, `unseen54_zeroshot_and_realbulk.py`, `v7_m02_unseen_true_shapley.py`, `hierarchical_fine12_posterior.py`, `v5_unified_gamma2_and_equalweight_audit.py` |
| **ED Fig. 10** (`S6d–e`, `S12a–j`: 13-study 2020–2026 held-out validation, unseen 64-coalition Shapley & overlap-aware `B = 2,000` inference) | `heldout_lit_2020_2026_extract.py`, `heldout_lit_2020_2026_stress_test.py`, `v7_m02_unseen_true_shapley.py`, `gene_overlap_aware_inference.py` |
| **All Figures (Figs. 1–6 & ED Figs. 1–10)** | `scripts/figures/generate_publication_figures.py` |
| **All 102 Tables & 11 Excel Workbooks** | `scripts/figures/build_manuscript_tables.py`, `scripts/figures/build_supplementary_data_workbooks.py` |

*(All analysis scripts listed without a directory prefix reside in `scripts/analysis/`.)*

---

## Citation

If you use EchoAudit or the 522-signature graded catalog in your work, please cite:

```bibtex
@article{liu_echoaudit_2026,
  title   = {Source fidelity of cell-state and ecosystem signatures in bulk and spatial transcriptomics},
  author  = {Liu, Minhao and Peng, Zhicheng},
  journal = {Manuscript submitted},
  year    = {2026},
  url     = {https://github.com/chineseschrodingercat/echoaudit-source-fidelity}
}
```

## License

MIT License. See [LICENSE](LICENSE).
