# External inputs and analysis scope

Start with the [table index](data/source_tables.tsv). A row labeled **Source register** records metadata, sample selection or literature coding. A **Combined results** row draws on several analyses. The named programs identify related analyses, including intermediate files. Only the entries marked **Offline replay** are part of the two numerical archives.

The examples below assume a working copy that contains the released `manuscript/tables`. The external project tree must supply the additional data, reference weights, marker lists and intermediate products indicated in S1, S12a, S15k and the individual scripts. Use a separate writable data tree for external reconstruction. Controlled material is obtained from the original custodian. Individual-level expression and clinical matrices are not part of this repository.

## Signature collections

The 522-entry library is available through `echoaudit`. Reconstructing it from original marker releases also requires the source spreadsheets or package exports. `scripts/download/build_catalog_and_manifest.py` inventories those local inputs separately. Keep a record of the release and identifier mapping when substituting a different reference.

For the literature series, set `ECHOAUDIT_LITERATURE` to the directory containing the publication manifest and the original supplementary files. Use the original manifest layout described by `scripts/paths.py`. The scripts expect the four discovery cohorts, DepMap and the external expression, protein, spatial and treatment datasets.

    python scripts/analysis/heldout_lit_2020_2026_extract.py
    python scripts/analysis/heldout_lit_2020_2026_stress_test.py
    python scripts/analysis/heldout_lit_2020_2026_stress_test.py --restricted-reference

The default grades the external sets on all 46 biopsies. The restricted calculation omits melanoma for neutrophils and uses a restricted denominator for the RNA fractions. Both keep the 446-line training split. The two directories under `results` are `external_catalog_reference` and `external_restricted_reference`. See S12l for the side-by-side estimates and S12m for the design groups. S12j and S12n use the separate tumor series without neutrophil annotation.

## Recalculate sensitivity analyses

These examples use the study directory structure. Replace the uppercase path arguments with local paths. Set `ECHOAUDIT_ROOT` to the external data root before starting these scripts.

| Command under `scripts/analysis` | Further inputs | Quantities |
| --- | --- | --- |
| `python rank_resampling.py OUT` | Four discovery cohorts and single-cell caches | Fixed-background rank contributions, equal cancer weights and 2,000 resamples (S6b,i,j) |
| `python copy_number_subsets.py ROOT OUT` | TCGA RNA, GISTIC, survival annotations and EcoTyper discovery assignments | State ranks with discovery patients or tumor types excluded (S4k,l) |
| `python program_sensitivity.py ROOT OUT` | Gavish programs, DepMap expression and lineage metadata | Training-fold scaling, disjoint genes and blocked folds (S4m) |
| `python bladder_partitions.py` then `python summarize_partitions.py PARTITIONS` | Bladder matrices, discovery caches, S10h,l,q and training reference files. PARTITIONS is `results/all_partitions` under the data root | All 35 partitions of the eight patients (S10t,u,w) |
| `python v9_brain_dlpfc_source_fidelity.py` then `python cortex_donor_intervals.py BRAIN` | Processed DLPFC counts, signature lists, donor IDs and microscopy. BRAIN is `results/v9_brain_dlpfc` | S13a–c and S13f. The donor-level score cache belongs in the local data tree |
| `python physical_controls.py ROOT OUT CONTROLS CODE1` | DREAM files, a controls directory with the original PaMIX and GeoMx files under `input` and GEO records under `metadata`, extracted Supplementary Code 1 and Rscript | Raw score comparisons and omission of individual purified controls (S17w) |
| `python survival_inputs.py ROOT PRIVATE` then `Rscript survival_check.R PRIVATE` | TCGA survival and expression files, the Thorsson covariates, TIDE scores, and the R survival package | Independent M0 and M1 estimates and event-time tests (S9a). The private directory contains patient-level matrices |
| `python ../nm_analysis/scoring_methods_benchmark.py` | DREAM (`GSE199324`), CPTAC6 cBioPortal archives, Supplementary Code 1/2 derived IFN profiles and `gseapy>=1.3.2` | Multi-method scoring benchmark across 6 canonical + 6 extended methods, pairwise signature selection, presence calibration, rank truncation and automated parity checks (`S18a–S18h`, `S18c2`, `Supplementary_Data_17`) |

For survival, the score test in `ph_diagnostic.py` uses the event time of the risk set. The five TIDE components are reported separately from the 522 graded or exempt catalog entries. The table retains distinct fields for changes in sign, loss of nominal significance and smaller absolute coefficients.

## Measurement conventions

- A signature can share its marker set with another entry. Tabulate both source entries and distinct sets when studying the effect of panel design.
- In S14b, select the published states and omit epithelial targets before tabulating the two recipe groups. A missing statistic and an ineligible state have separate flags.
- For S14h–j, keep the 274 signatures with matched markers in both panels. A positive change means that the correlation increased. The donor splits in S10t–w reuse the same eight patients.
- Reconstructed IFN mixtures are compared within donor. The study plans in Supplementary Code 1 record the initial comparisons. The amplitude and unlabeled calibration controls in Supplementary Code 2 are exploratory.
- The R comparisons in S11f test selected numerical calculations. Use S11c and S11g for sample-specific sampling diagnostics.