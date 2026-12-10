# EchoAudit

**Official code, Python toolkit, and 522-signature graded catalog for:**  
*Source fidelity of cell-state and ecosystem signatures in bulk and spatial transcriptomics*  
Minhao Liu & Zhicheng Peng — Department of Chemistry and Biochemistry, Texas Tech University

EchoAudit evaluates whether bulk or multi-cell spatial gene signatures originate from their named parent cell lineage rather than abundant bystander lineages or tumor copy-number variation. It bundles a searchable graded catalog of 522 published signatures across 18 frameworks, provides both discrete gene-level purification and discrete-threshold-free physical mass-action posterior weighting (`EchoAudit-Prob`) across both Coarse-6 compartments and Hierarchical Fine-12 sublineages (`P_broad × P_sibling`), and adds a two-stage lineage-presence and expression-floor gate for NMF state recovery.

This repository contains the installable Python package (`echoaudit_pkg/`, v1.3.0; unified default `gamma = 2.0`), all analysis and figure-generation scripts for the manuscript (`scripts/`), the dataset manifest with accessions and SHA-256 checksums (`data/DATA_MANIFEST.tsv`), 11 consolidated multi-sheet Supplementary Data Excel workbooks (`manuscript/supplementary_data/`), and all 80 machine-readable supplementary TSV tables (`manuscript/tables/`).

## Installation

Python 3.9 or newer is required.

```bash
git clone https://github.com/chineseschrodingercat/echoaudit-source-fidelity.git
cd echoaudit-source-fidelity
pip install -e ./echoaudit_pkg
```

Run the automated test suite (29 unit and integration tests) and built-in synthetic check to verify installation:

```bash
pytest echoaudit_pkg/tests
echoaudit demo
```

## Quickstart examples

### 1. Querying the bundled 522-signature graded catalog

```bash
echoaudit lookup --summary
echoaudit lookup CD8 --grade A
echoaudit lookup S06 --library EcoTyper --grade D --out ce7_flagged.tsv
```

### 2. Running the self-contained synthetic audit and purification demo

`echoaudit demo` runs without external downloads on four synthetic signatures covering Grade A controls, a mixed myeloid-stromal signature rescued by purification, and an unrescuable copy-number-linked signature:

```bash
echoaudit demo
```

### 3. Purifying custom gene signatures

Prepare a tab-delimited file (`signatures.tsv`) with columns `sig_id`, `gene`, and `named_parent` (one of `Neutrophil`, `myeloid`, `epithelial`, `T_NK`, `B`, `stroma`):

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

Run `echoaudit purify` using the bundled out-of-sample gene reference table (`echoaudit_pkg/examples/echopurge_reference_table_loco.tsv.gz`):

```bash
echoaudit purify \
  --signatures signatures.tsv \
  --reference echoaudit_pkg/examples/echopurge_reference_table_loco.tsv.gz \
  --out purified_signatures.tsv
```

In this example, `EPCAM` and `KRT19` are removed by the pure-cancer expression filter (`dropped_depmap_expr = 2`), and the five T-cell genes are retained (`RESCUED_PURIFIED`, `purified_genes = CD3D,CD3E,CD8A,CD8B,GZMB`). The output TSV reports per-signature status (`RETAINED_CLEAN`, `RESCUED_PURIFIED`, `FLAGGED_UNRESCUABLE`, or `EXEMPT_EPITHELIAL_NATIVE`), raw and retained gene counts, per-filter drop counts (`dropped_depmap_expr`, `dropped_cis_dnacn`, `dropped_sc_specificity`, `dropped_missing_ref`), a `within_lineage_collapse_warning` flag, and `purified_genes`.

### 4. Grading an audit metrics table

Prepare a tab-delimited metrics table (`metrics.tsv`) containing `sig_id`, `named_parent`, `strict_cell_type`, `cross_lineage_dominated`, `med_parent_shap_pct`, `med_parent_R`, and optional columns `med_parent_f`, `top_med_lineage`, `top_med_shap_pct`, `DepMap_899_med_log2TPM`, and `DepMap_med_cis_DNA_CN_rho`, then run:

```bash
echoaudit grade --input metrics.tsv --out grade_card.tsv
```

### 5. Discrete-threshold-free coarse and hierarchical Fine-12 posterior weighting (`EchoAudit-Prob`)

Compute continuous source-origin weights $w_g(p) \in [0, 1]$ with no discrete gene-filtering cutoffs for either Coarse-6 (`T_NK`, `myeloid`, `stroma`, `B`, `Neutrophil`) or Hierarchical Fine-12 (`CD8_T`, `CD4_T`, `NK`, `Macrophage`, `DC`, `Mast`, `Fibroblast`, `Endothelial`, `B_cell`, `Plasma`) parent labels:

```bash
echoaudit weight \
  --signatures signatures.tsv \
  --reference echoaudit_pkg/examples/echopurge_reference_table_loco.tsv.gz \
  --gamma 2 \
  --out posterior_weights.tsv
```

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

## Reproducing the manuscript

### Data acquisition

Raw expression matrices, scRNA-seq cohorts, Visium HD counts, DepMap files, TCGA matrices, and IMvigor210 data are not redistributed in this repository because of file size and third-party data licenses. Every public dataset, accession or URL, expected local path, and SHA-256 checksum is listed in [data/DATA_MANIFEST.tsv](data/DATA_MANIFEST.tsv).

Scripts in `scripts/download/` retrieve public signature repositories, supplementary tables, DepMap 24Q4, and TCGA Pan-Cancer Atlas files and build the unified 522-signature catalog:

```bash
python scripts/download/download_ecotyper_and_ecosystems.py
python scripts/download/download_cns_and_bulk_signatures.py
python scripts/download/download_depmap_and_tcga.py
python scripts/download/download_additional_repos.py
python scripts/download/download_supplementary_tables.py
Rscript scripts/download/export_rda_signatures.R
Rscript scripts/download/export_spatial_ecotyper.R
python scripts/download/build_catalog_and_manifest.py
```

Primary scRNA-seq cohorts (GSE178341, GSE127465, EGAD00001009291 / doi:10.48804/GSAXBN, GSE267718), FFPE CRC Visium HD sections (GSE280318), breast PDX RNA-seq (GSE183187), human bladder PDO RNA-seq (GSE103990), and the six clinical ICB cohorts (IMvigor210, GSE176307, Liu 2019, GSE91061, GSE78220, GSE135222) should be placed at the paths documented in `data/DATA_MANIFEST.tsv`.

### Path configuration

All scripts resolve directories through `scripts/paths.py`. By default they use the repository root and discover `Rscript` from `PATH`. To point scripts at an external data directory or a specific R installation, copy `config.example.yaml` to `config.yaml` and edit it, or set environment variables:

```bash
export ECHOAUDIT_ROOT=/path/to/workspace
export ECHOAUDIT_RSCRIPT=/usr/bin/Rscript
```

### Mapping of manuscript display items to scripts

| Manuscript item | Primary analysis script(s) |
| --- | --- |
| Tables S1, S2a–S2b (manifest and 522-signature catalog) | `scripts/download/build_catalog_and_manifest.py` |
| Fig. 1a–d; Extended Data Fig. 1, 6b; Extended Data Table 1; Tables S1a–b, S3a–d, S3j–k, S6, S6b–c | `scripts/analysis/pan_atlas_46tumors_audit.py`, `echoaudit_benchmark.py`, `ecotyper_carcinoma_depmap.py`, `ecotyper_lymphoma_depmap.py`, `ecotyper_sarcoma_depmap.py`, `ecotyper_spatial2026_depmap.py`, `bayesprism_native_and_controls.py`, `pdo_real_bulk_negative_control.py`, `v5_unified_gamma2_and_equalweight_audit.py` |
| Fig. 2a–d; Extended Data Figs. 6a, 9; Tables S4a–S4i, S5a–S5b (within-lineage rank, cis DNA-CN, causal sliding-window NNLS + official EcoTyper NMF/ecotype 5-seed closed loop, Gavish 36 solid-tumor MPs [of 41 pan-cancer MPs], focal cytobands, `(1 − f)/f`) | `scripts/analysis/within_lineage_expression.py`, `depmap_dna_copynumber.py`, `cytoband_scna_enrichment.py`, `lymphoma_cytoband_enrichment.py`, `scna_causal_intervention_sim.py`, `scna_ecotyper_nmf_closed_loop.py`, `gavish_mp41_mechanistic_decomp.py` |
| Fig. 3a–d; Extended Data Figs. 2b, 7c–d; Tables S7a–S7f, S10g (5-organ spatial: CRC Visium HD 8 µm vs 4-organ Xenium Prime 5K single cells and 56 µm zero-anchor co-localization) | `scripts/analysis/visium_hd_spatial_audit.py`, `fixed_truth_baselines_spatial_cox.py`, `xenium5k_4cancers_spatial.py`, `v5_unified_gamma2_and_equalweight_audit.py` |
| Fig. 4a–d; Extended Data Fig. 3; Tables S8a–S8b, S9a, S9d–e, S9g–h (TCGA Cox, IMvigor210 top-20 BOR, TIDE audit, six-trial ICB reproducibility) | `scripts/analysis/tcga_cox_reattribution.py`, `tcga_nonparent_cox.py`, `fixed_truth_baselines_spatial_cox.py`, `tide_stratified_and_r_parity.py`, `dual_gated_nmf_fine_subtypes_ihc.py`, `icb_6cohort_reproducibility.py` |
| Fig. 5a–d; Extended Data Figs. 2a, 2c, 4, 5, 6b–c; Tables S3e–k, S8c, S10a–f, S10j, S11a–f (gated recovery incl. PDOs, strict-LOCO baselines, unified `γ = 2` `EchoAudit-Prob`, BayesPrism, R parity) | `scripts/analysis/echopurge_loco_ablation.py`, `fixed_truth_baselines_spatial_cox.py`, `bayesprism_native_and_controls.py`, `dual_gated_nmf_fine_subtypes_ihc.py`, `state_titration_and_residual_baseline.py`, `noncircular_state_titration_and_controls.py`, `probabilistic_source_weighting.py`, `pdo_real_bulk_negative_control.py` |
| Fig. 6a–d; Extended Data Figs. 6c, 7a–b; Tables S9b–c, S9f, S9i, S10h–i, S10k–l, S10n (7 CPTAC mass-spec proteomics cohorts incl. GBM, Wu Breast n = 24 real matched bulk RNA-seq, IMvigor210 CD8 IHC, non-circular bladder state titration) | `scripts/analysis/cptac_7cohorts_proteomics.py`, `unseen54_zeroshot_and_realbulk.py`, `dual_gated_nmf_fine_subtypes_ihc.py`, `noncircular_state_titration_and_controls.py`, `probabilistic_source_weighting.py`, `v5_unified_gamma2_and_equalweight_audit.py` |
| Extended Data Fig. 8a–d; Tables S6b–c, S10m, S10o (54 unseen primary scRNA tumors, bulk-vs-scRNA & equal-cancer-weight robustness, and 45-tumor Hierarchical Fine-12 Bayesian posterior) | `scripts/analysis/build_unseen54_scrna_cache.py`, `unseen54_zeroshot_and_realbulk.py`, `hierarchical_fine12_posterior.py`, `v5_unified_gamma2_and_equalweight_audit.py` |
| Extended Data Fig. 10a–d; Tables S6d–e, S12a–i (zero-leakage held-out 13-study 2020–2026 external literature stress test [140 verbatim signatures] and gene-overlap-aware statistical robustness inference [B = 2,000]) | `scripts/analysis/heldout_lit_2020_2026_extract.py`, `heldout_lit_2020_2026_stress_test.py`, `gene_overlap_aware_inference.py` |
| All Main Figures 1–6 and Extended Data Figures 1–10 | `scripts/figures/generate_publication_figures.py` |
| All 80 Supplementary Tables & 11 Consolidated Excel Workbooks (`Supplementary Data 1–11`) | `scripts/figures/build_manuscript_tables.py`, `scripts/figures/build_supplementary_data_workbooks.py` |

## Citation

If you use EchoAudit or the 522-signature source-fidelity catalog, please cite:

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
