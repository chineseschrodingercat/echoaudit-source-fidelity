# EchoAudit

EchoAudit estimates which compartments contribute to a signature score in a mixed transcriptome. The Python package includes 522 oncology entries. This repository also contains 140 literature entries, 215 human cortex entries and the analysis for *Separating presence, abundance, and state when projecting cell-state signatures onto bulk and spatial transcriptomes*.

| Question | Comparison | Tables |
| --- | --- | --- |
| Is the population detectable? | Omitted RNA inputs, local blanks, low positive inputs and scale calibration | S14b, S15c–e, S16m–z, S17a–c, S17w–x, S18f–g |
| Does the score track abundance? | Physical mixtures, cell fractions and multi-method disjoint protein panels | S14c, S9i, S15p, S18a, S18d |
| Can a change be assigned to a population? | Changes in sublineage share, pairwise selection, titrations and multi-method stimulus substitutions | S10q,t–w, S14d–e,h–j, S16a–l, S16aa–af, S17d–v,y–ab, S18a–c2, S18e |

A source grade depends on the reference composition. Detection needs a cutoff evaluated in the relevant assay. The [marker membership table](manuscript/tables/Supplementary_Table_S2c_Gene_Set_Identity.tsv) identifies repeated sets. There are 866 distinct sets among 877 entries.

## Look up a signature

From a checkout in a virtual environment, install the library and run the example.

    python -m pip install -e "./echoaudit_pkg[dev]"
    echoaudit lookup --summary
    echoaudit lookup S06 --library EcoTyper --grade D
    echoaudit demo
    echoaudit test --genes FOXP3,IL2RA,CTLA4,TIGIT,IKZF2,TNFRSF4 --parent T_NK --sublineage Treg --dream-dir /path/to/dream_gse199324

The demo uses synthetic data. `echoaudit test` evaluates any user-supplied gene set on downloaded DREAM physical RNA mixtures (`GSE199324` + `MOESM4` S7–S8 via `scripts/download/download_dream_gse199324.py`) for sample-level detection, parent-lineage abundance and parent-adjusted sublineage composition alongside concise marker baselines and the bundled published benchmark reference. The [library documentation](echoaudit_pkg/README.md) describes the reference format, benchmark command and weighting functions. When comparing patients, record the cohort used to standardize each gene. A cohort-standardized score can change when a sample is added.

## Work with the published tables

Analysis 4.0 uses library 1.4.0 (retaining all 223 locked v3.5 data tables and numerical replay outputs byte-for-byte, and adding the 9 multi-method benchmark tables `S18a–S18h` + `S18c2` in `Supplementary_Data_17_MultiMethod_Scoring_Benchmark.xlsx`). The [table index](data/source_tables.tsv) lists all 232 tables, their workbook numbers, related code and external inputs. [S1](data/DATA_MANIFEST.tsv) describes the analysis files and the scope of individual hashes. Original data are subject to the terms of each provider.

    python scripts/nm_analysis/verify_analysis.py
    python scripts/nm_analysis/verify_tables.py
    python scripts/nm_analysis/recovery_counts.py
    python scripts/nm_analysis/task_pairs.py paired_results
    python scripts/nm_analysis/comparisons.py joint_results
    python scripts/nm_analysis/cortex_ranks.py cortex_results
    python -m pytest echoaudit_pkg/tests tests

The first command checks the [SHA-256 manifest](data/analysis_v3.5_sha256.json) for 232 tab-separated files, 17 workbooks and two archives. The next two check study quantities, eligibility, finite recovery statistics and S18 multi-method benchmarks. The remaining analyses write to new directories. To regenerate `S18a–S18h`, `S18c2` and `Supplementary_Data_17` from the local DREAM, CPTAC and IFN caches (requires `gseapy>=1.3.2`), run `python scripts/nm_analysis/scoring_methods_benchmark.py`. The DREAM comparisons join on signature and recipe subset. The two 48-mixture panels share four non-immune inputs. The cortex calculation averages protocol correlations before ranking and also centers global ranks within each parent.

## Replay the two supplementary analyses

Use a separate environment with Python 3.13.9 and the [pinned numerical libraries](requirements-replay.txt). Choose an output directory that does not exist.

    python -m pip install -r requirements-replay.txt
    python scripts/nm_analysis/verify_analysis.py --rerun replication

[Supplementary Code 1](manuscript/supplementary_code/Supplementary_Code_1.zip) checks 41 output files for response attribution and detection. [Supplementary Code 2](manuscript/supplementary_code/Supplementary_Code_2.zip) checks 25 computed tables plus a study register. Both workflows start from supplied processed inputs and write a validation report. The source registers and external analyses require the additional materials described below.

## Draw the figures

The five commands below use only the distributed tables. The reference render used Python 3.13.5, Matplotlib 3.10.0, Arial and the Agg backend. Each command writes PDF, 600 dpi PNG and editable SVG to `manuscript/figures`. Set `NM_FIG_OUT` to choose another directory.

    python scripts/nm_analysis/generate_panels.py
    python scripts/nm_analysis/generate_synthesis.py
    python scripts/nm_analysis/generate_overview.py
    python scripts/nm_analysis/generate_dream.py
    python scripts/nm_analysis/generate_extended.py

The first command draws Figures 1 and 2, the second draws Figures 3 and 4, the third draws Figure 5 and Supplementary Figure 1, the fourth draws Extended Data Fig. 6, and the fifth draws the other nine extended figures. All share the plotting rules in [plot_details.py](scripts/nm_analysis/plot_details.py). Spacing within categories is graphical. The tabulated measurements retain their original precision.

## Rebuild from external measurements

The [analysis guide](ANALYSIS.md) identifies the required inputs and the scope of each calculation. For a different data root use `ECHOAUDIT_ROOT` or the [configuration example](config.example.yaml). Keep a writable analysis copy of the source inputs and cached products. Several source pipelines write derived tables into their configured project tree. The offline commands above can be run on a checkout without those caches.

## Citation and license

Minhao Liu and Zhicheng Peng. *Separating presence, abundance, and state when projecting cell-state signatures onto bulk and spatial transcriptomes*. Cite the software version and commit together with the original data providers. See [CITATION.cff](CITATION.cff) and the [MIT license](LICENSE).