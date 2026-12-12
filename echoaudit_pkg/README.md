# echoaudit

Use the library to look up source grades, inspect gene contributions or calculate a weighted score from a reference. The grade describes the reference mixture. To evaluate cell presence in a new assay, use blanks and positive controls from that assay.

Input tables must have nonempty identifiers, one parent per signature and one reference row per gene. The weight command warns when all genes receive zero mass and falls back to uniform weights.

## Installation

Python 3.9 or newer is required.

```bash
pip install -e .
```

Optional development dependencies for running tests and Cox cross-checks against `statsmodels`:

```bash
pip install -e ".[dev]"
pytest
```

## Command-line usage

Query the bundled 522-signature graded catalog directly:

```bash
echoaudit lookup --summary
echoaudit lookup CD8 --grade A
echoaudit lookup S06 --library EcoTyper --grade D --out ce7_flagged.tsv
```

Verify the installation with the self-contained synthetic example:

```bash
echoaudit demo
```

Run the three-task benchmark (sample-level presence, parent-lineage abundance and parent-adjusted sublineage composition) on any user-supplied gene set against downloaded DREAM physical RNA mixtures (`--dream-dir`, prepared by `scripts/download/download_dream_gse199324.py`) alongside concise marker baselines and the bundled published benchmark reference:

```bash
echoaudit test \
  --genes FOXP3,IL2RA,CTLA4,TIGIT,IKZF2,TNFRSF4 \
  --parent T_NK \
  --sublineage Treg \
  --dream-dir /path/to/dream_gse199324 \
  --out treg_three_tests.tsv
```

Use `--genes-file` in place of `--genes` to supply one gene symbol per line. Supported `--parent` targets are `T_NK`, `myeloid`, `stroma`, `B`, `Neutrophil`, `Mast` and `Plasma`.

Purify a long-format signature TSV (`sig_id`, `gene`, `named_parent`) using the bundled leave-one-cancer-out reference table (`purify` and legacy alias `purge` are both supported):

```bash
echoaudit purify \
  --signatures signatures.tsv \
  --reference examples/echopurge_reference_table_loco.tsv.gz \
  --out purified_signatures.tsv
```

Assign source grades (Grades A–D) to a metrics table:

```bash
echoaudit grade \
  --input metrics.tsv \
  --out grade_card.tsv
```

Compute reference-based gene weights (`EchoAudit-Prob`) for either Coarse-6 compartments (`T_NK`, `myeloid`, `stroma`, `B`, `Neutrophil`) or Hierarchical Fine-12 sublineages (`CD8_T`, `CD4_T`, `NK`, `Macrophage`, `DC`, `Mast`, `Fibroblast`, `Endothelial`, `B_cell`, `Plasma`):

```bash
echoaudit weight \
  --signatures signatures.tsv \
  --reference examples/echopurge_reference_table_loco.tsv.gz \
  --gamma 2 \
  --out posterior_weights.tsv
```

In `strict=True` mode (the default), missing required columns raise `ValueError` and missing gene-level reference values are excluded (`dropped_missing_ref`). Rows missing required grading metrics are assigned `UNASSESSED_MISSING_METRICS`.

## Python API

Key entry points exported from `echoaudit`:

- `load_catalog()`, `lookup_signature(query=None, library=None, parent=None, grade=None, exact=False)`, and `catalog_summary()` query the bundled 522-signature graded catalog across 18 frameworks.
- `exact_shapley_shares(counts, gene_indices)` and `audit_signature_on_pseudobulk(...)` compute lineage ownership shares and parent enrichment ratios across tumor pseudobulks.
- `grade_signature_row(...)` and `grade_signature_table(df, thresholds=EchoAuditThresholds(), strict=True)` assign Grades A–D (`GRADE_A_BULK_READY`, `GRADE_B_CAUTION_CONDITIONED`, `GRADE_C_CROSS_LINEAGE_DOMINATED`, `GRADE_C_CANCER_AUTONOMOUS_LEAK`, `GRADE_D_SCNA_DOSAGE_ARTIFACT`, `EXEMPT_FUNCTIONAL_OR_NONTME`, `UNASSESSED_MISSING_METRICS`).
- `purify_signature(...)` / `purify_catalog(...)` (backwards-compatible aliases `echopurge_signature` / `echopurge_signature_catalog`) filter cancer-expressed and non-specific genes (`RETAINED_CLEAN`, `RESCUED_PURIFIED`, `FLAGGED_UNRESCUABLE`, `EXEMPT_EPITHELIAL_NATIVE`) and flag within-lineage collapse pairs (`flag_within_lineage_collapse`).
- `compute_mass_action_posterior(...)`, `score_probabilistic_signature(...)`, and `score_probabilistic_catalog(...)` compute discrete-threshold-free physical mass-action posterior source weights and continuous weighted signature scores (`EchoAudit-Prob`), and accept any custom single-cell compartment-CPM reference table for non-oncology tissues.
- `load_fine12_sibling_posteriors()`, `compute_hierarchical_fine12_posterior(...)`, and `score_hierarchical_fine12_signature(...)` (unified default `gamma=2.0`) implement hierarchical factorized Bayesian Fine-12 weighting (`P_broad × P_sibling`) to suppress within-compartment sibling hijacking without losing broad-compartment specificity.
- `floor_aware_nmf_recovery_qc(...)`, `lineage_presence_gate(...)`, and `gated_nmf_recovery(...)` (alias `dual_gated_nmf_recovery_qc`) implement cohort lineage-presence gating and expression-floor NMF recovery QC.
- `stratified_breslow_cox(...)` and `non_parent_donor_cox_reattribution(...)` fit stratified Cox PH models adjusted on non-parent lineage anchors.
- `echoaudit.benchmark` (`load_dream(...)`, `presence_test(...)`, `abundance_test(...)`, `sublineage_test(...)`, `run_three_tests(...)`, `published_reference()`) implements the three-task physical RNA mixture benchmark exposed via `echoaudit test`.

## Bundled reference data

- `src/echoaudit/data/echoaudit_catalog_522.tsv.gz`: complete 522-signature graded catalog with 46-tumor Shapley ownership, parent enrichment, DepMap expression and cis DNA copy-number statistics, Visium HD metrics, and Grades A–D.
- `src/echoaudit/data/gene_fine12_sibling_posteriors.tsv.gz`: multi-cancer Fine-12 within-compartment sibling conditional posterior table across 25,097 genes and 10 multi-sibling sublineages built from 45 primary tumors across 3 organs (Breast, LUAD, Bladder).
- `src/echoaudit/data/dream_published_reference.tsv.gz`: published DREAM abundance and parent-adjusted sublineage benchmark reference table used by `echoaudit test` to contextualize user gene sets against published signatures and concise marker baselines.
- `examples/echopurge_reference_table_loco.tsv.gz`: gene-level reference across six broad compartments (`Neutrophil`, `myeloid`, `epithelial`, `T_NK`, `B`, `stroma`).

## License

MIT License. See [LICENSE](LICENSE).
