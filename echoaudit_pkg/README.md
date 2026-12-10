# echoaudit

Open-source Python package (`v1.3.0`) for source-fidelity auditing, searchable signature-catalog lookup, gene-level purification, discrete-threshold-free mass-action posterior weighting (`EchoAudit-Prob`) across both Coarse-6 compartments and Hierarchical Fine-12 sublineages (`P_broad × P_sibling`), gated NMF recovery, multi-lineage Shapley attribution, and vectorized Breslow stratified Cox re-attribution in bulk and spatial tumor transcriptomics.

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

Purify a long-format signature TSV (`sig_id`, `gene`, `named_parent`) using the bundled leave-one-cancer-out reference table (`purify` and legacy alias `purge` are both supported):

```bash
echoaudit purify \
  --signatures signatures.tsv \
  --reference examples/echopurge_reference_table_loco.tsv.gz \
  --out purified_signatures.tsv
```

Assign deterministic four-axis EchoAudit deployment grades (Grades A–D) to a metrics table:

```bash
echoaudit grade \
  --input metrics.tsv \
  --out grade_card.tsv
```

Compute discrete-threshold-free mass-action posterior gene weights (`EchoAudit-Prob`) for either Coarse-6 compartments (`T_NK`, `myeloid`, `stroma`, `B`, `Neutrophil`) or Hierarchical Fine-12 sublineages (`CD8_T`, `CD4_T`, `NK`, `Macrophage`, `DC`, `Mast`, `Fibroblast`, `Endothelial`, `B_cell`, `Plasma`):

```bash
echoaudit weight \
  --signatures signatures.tsv \
  --reference examples/echopurge_reference_table_loco.tsv.gz \
  --gamma 2 \
  --out posterior_weights.tsv
```

In `strict=True` mode (the default), missing required columns raise `ValueError` and missing gene-level reference values are excluded (`dropped_missing_ref`) rather than imputed to zero. Rows missing required grading metrics are assigned `UNASSESSED_MISSING_METRICS`.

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

## Bundled reference data

- `src/echoaudit/data/echoaudit_catalog_522.tsv.gz`: complete 522-signature graded catalog with 46-tumor Shapley ownership, parent enrichment, DepMap expression and cis DNA copy-number statistics, Visium HD metrics, and Grades A–D.
- `src/echoaudit/data/gene_fine12_sibling_posteriors.tsv.gz`: multi-cancer Fine-12 within-compartment sibling conditional posterior table across 25,097 genes and 10 multi-sibling sublineages built from 45 primary tumors across 3 organs (Breast, LUAD, Bladder).
- `examples/echopurge_reference_table_loco.tsv.gz`: gene-level reference across six broad compartments (`Neutrophil`, `myeloid`, `epithelial`, `T_NK`, `B`, `stroma`).

## License

MIT License. See [LICENSE](LICENSE).
