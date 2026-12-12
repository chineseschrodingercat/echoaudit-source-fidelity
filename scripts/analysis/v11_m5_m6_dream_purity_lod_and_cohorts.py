"""Calculate DREAM marker scores and empirical detection rates after RNA addition."""

from __future__ import annotations

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

from state_titration_and_residual_baseline import GENERIC_PARENT_MARKERS
from pan_atlas_46tumors_audit import load_46_tumors

T_NM = (
    (ROOT / "manuscript_NM" / "tables")
    if (ROOT / "manuscript_NM" / "tables").exists()
    else (ROOT / "manuscript" / "tables")
)
DREAM_DIR = ROOT / "temp" / "data" / "dream_gse199324"
OUT_DIR = ROOT / "results" / "v11_nm2_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_m5_omitted_expression_check(tpm: pd.DataFrame, props: pd.DataFrame):
    print("\nMarker expression when the target input is omitted")
    mix_cols = list(props["Mixture"])
    pure_cols = [c for c in tpm.columns if c not in mix_cols]
    print(f"Purified columns ({len(pure_cols)}): {pure_cols}")

    markers = {
        "Neutrophil": [
            "FCGR3B",
            "CSF3R",
            "CXCR2",
            "CEACAM8",
            "S100A8",
            "S100A9",
            "ELANE",
            "MPO",
            "CXCR1",
            "PROK2",
        ],
        "Mast": ["TPSAB1", "TPSB2", "CPA3", "KIT", "MS4A2", "HDC", "HPGDS", "CMA1"],
        "Plasma": ["JCHAIN", "MZB1", "SDC1", "TNFRSF17", "IGKC", "IGHG1", "IGHA1", "XBP1", "DERL3"],
    }

    rows = []
    for lin, glist in markers.items():
        for g in glist:
            if g not in tpm.index:
                continue
            s = tpm.loc[g]
            if isinstance(s, pd.DataFrame):
                s = s.iloc[0]
            # Key purified populations
            neut_val = float(s.get("Neutrophils_2", np.nan))
            mono_cols = [c for c in pure_cols if c.startswith("Monocytes")]
            mac_cols = [c for c in pure_cols if c.startswith("Macrophages")]
            dc_cols = [c for c in pure_cols if c.startswith("Dendritic")]
            b_cols = [c for c in pure_cols if "B_cells" in c]
            t_cols = [c for c in pure_cols if "CD4" in c or "CD8" in c or "Treg" in c or "NK" in c]
            can_cols = [c for c in pure_cols if c in ("Breast", "CRC")]
            str_cols = [c for c in pure_cols if c in ("Fibroblasts", "Endothelial_cells")]

            mix_vals = s[mix_cols].to_numpy(dtype=float)
            bm_cols = [c for c in mix_cols if c.startswith("BM")]
            rm_cols = [c for c in mix_cols if c.startswith("RM")]
            # Correlation in mixtures with Myeloid (Mono+Mac+DC) and B and Cancer
            mye_f = (props["Monocytes"] + props["Macrophages"] + props["Dendritic_cells"]).to_numpy(
                dtype=float
            )
            b_f = props["Naive_B_cells"].to_numpy(dtype=float)
            can_f = (props["breast"] + props["CRC"]).to_numpy(dtype=float)
            rho_mye = (
                float(spearmanr(mix_vals, mye_f).statistic) if np.std(mix_vals) > 0 else np.nan
            )
            rho_b = float(spearmanr(mix_vals, b_f).statistic) if np.std(mix_vals) > 0 else np.nan
            rho_can = (
                float(spearmanr(mix_vals, can_f).statistic) if np.std(mix_vals) > 0 else np.nan
            )

            rows.append(
                {
                    "Omitted_Lineage": lin,
                    "Gene": g,
                    "Pure_Neutrophils_2_TPM": round(neut_val, 2)
                    if np.isfinite(neut_val)
                    else np.nan,
                    "Pure_Monocytes_mean_TPM": round(float(s[mono_cols].mean()), 2),
                    "Pure_Macrophages_mean_TPM": round(float(s[mac_cols].mean()), 2),
                    "Pure_DC_mean_TPM": round(float(s[dc_cols].mean()), 2),
                    "Pure_NaiveB_mean_TPM": round(float(s[b_cols].mean()), 2),
                    "Pure_TNK_mean_TPM": round(float(s[t_cols].mean()), 2),
                    "Pure_Cancer_mean_TPM": round(float(s[can_cols].mean()), 2),
                    "Pure_Stroma_mean_TPM": round(float(s[str_cols].mean()), 2),
                    "Mix96_median_TPM": round(float(np.median(mix_vals)), 3),
                    "Mix96_max_TPM": round(float(np.max(mix_vals)), 2),
                    "BM60_median_TPM": round(float(np.median(s[bm_cols])), 3),
                    "Mix96_pct_gt1TPM": round(100.0 * float(np.mean(mix_vals >= 1.0)), 1),
                    "Mix96_rho_Myeloid": round(rho_mye, 3) if np.isfinite(rho_mye) else np.nan,
                    "Mix96_rho_NaiveB": round(rho_b, 3) if np.isfinite(rho_b) else np.nan,
                    "Mix96_rho_Cancer": round(rho_can, 3) if np.isfinite(rho_can) else np.nan,
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "M5_DREAM_omitted_lineage_marker_TPM.tsv", sep="\t", index=False)
    print(
        df[
            [
                "Omitted_Lineage",
                "Gene",
                "Pure_Neutrophils_2_TPM",
                "Pure_Monocytes_mean_TPM",
                "Pure_Macrophages_mean_TPM",
                "Pure_NaiveB_mean_TPM",
                "Pure_Cancer_mean_TPM",
                "Mix96_median_TPM",
                "Mix96_max_TPM",
                "Mix96_rho_Myeloid",
            ]
        ].to_string(index=False)
    )
    return df


def run_m5_lod_curves(tpm: pd.DataFrame, props: pd.DataFrame):
    """Positive Task 1 Limit-of-Detection (LOD) using concise generic lineage markers."""
    print("\nSensitivity at cutoffs from negative controls")
    # 1) On 46 discovery tumors: exact lineage-ablated (0%) vs graded true-lineage spike-ins (0.25%, 0.5%, 1%, 2%, 5%, 10%, 20%)
    samples46 = load_46_tumors()
    keys46 = sorted(samples46.keys())
    common_g = sorted(set.intersection(*(set(v[0]) for v in samples46.values())))
    g2i = {g: i for i, g in enumerate(common_g)}
    idx_c = pd.Index(common_g)

    LIN6 = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
    n_t = len(keys46)
    cpm6 = np.zeros((n_t, 6, len(common_g)), dtype=np.float64)
    has_lin = np.zeros((n_t, 6), dtype=bool)
    nonpar_cpm = np.zeros((n_t, 6, len(common_g)), dtype=np.float64)

    for ti, k in enumerate(keys46):
        gi_s, mat, _ = samples46[k]
        m6 = mat[:6, gi_s.get_indexer(idx_c)].astype(np.float64)
        libs = m6.sum(axis=1)
        for li in range(6):
            if libs[li] >= 500:  # require at least 500 UMIs for a real compartment profile
                cpm6[ti, li] = m6[li] / libs[li] * 1e6
                has_lin[ti, li] = True
            non_m = m6.sum(axis=0) - m6[li]
            nl = non_m.sum()
            if nl > 0:
                nonpar_cpm[ti, li] = non_m / nl * 1e6

    # Map concise canonical markers (existing GENERIC_PARENT_MARKERS for broad lineages)
    broad_markers = {
        "T_NK": ["CD3D", "CD3E", "CD2", "TRAC", "CD3G", "IL7R", "NKG7", "GNLY", "CD8A", "GZMA"],
        "myeloid": [
            "CD68",
            "CD14",
            "CSF1R",
            "LYZ",
            "C1QA",
            "C1QB",
            "TYROBP",
            "FCER1G",
            "AIF1",
            "MS4A6A",
        ],
        "B": ["MS4A1", "CD79A", "CD79B", "CD19", "BANK1", "BLK", "CD22", "FCRL5", "PAX5", "IGKC"],
        "stroma": [
            "COL1A1",
            "COL1A2",
            "DCN",
            "LUM",
            "FAP",
            "PDGFRB",
            "PECAM1",
            "VWF",
            "CLDN5",
            "CDH5",
        ],
        "Neutrophil": [
            "FCGR3B",
            "CXCR2",
            "CXCR1",
            "PROK2",
            "CMTM2",
            "ADGRG3",
            "MGAM",
            "GLT1D1",
            "TNFRSF10C",
            "CEACAM3",
        ],
    }

    spike_grid = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
    lod_rows = []
    for li, ln in enumerate(LIN6):
        if ln == "epithelial":
            continue
        gs = [g for g in broad_markers[ln] if g in g2i]
        ix = np.array([g2i[g] for g in gs], dtype=int)
        # Null scores on all 46 ablated tumors (0% target lineage)
        null_scores = np.log2(nonpar_cpm[:, li, :][:, ix] + 1.0).mean(axis=1)
        thr_95 = float(np.quantile(null_scores, 0.95))
        valid_t = np.where(has_lin[:, li])[0]
        for sp in spike_grid:
            # Mix (1 - sp) * ablated_bulk + sp * pure_target_compartment
            mix_c = (1.0 - sp) * nonpar_cpm[valid_t, li, :][:, ix] + sp * cpm6[valid_t, li, :][
                :, ix
            ]
            pos_scores = np.log2(mix_c + 1.0).mean(axis=1)
            y_true = np.concatenate([np.zeros(len(null_scores)), np.ones(len(pos_scores))])
            y_sc = np.concatenate([null_scores, pos_scores])
            auroc = float(roc_auc_score(y_true, y_sc))
            sens95 = float(np.mean(pos_scores > thr_95))
            lod_rows.append(
                {
                    "Domain": "scRNA_46t_Ablated_vs_SpikeIn",
                    "Lineage": ln,
                    "n_markers": len(gs),
                    "n_null": len(null_scores),
                    "n_pos": len(pos_scores),
                    "Spike_pct": round(sp * 100.0, 2),
                    "Null_q95_log2CPM": round(thr_95, 3),
                    "Pos_median_log2CPM": round(float(np.median(pos_scores)), 3),
                    "AUROC": round(auroc, 4),
                    "Sensitivity_at_null_q95_pct": round(sens95 * 100.0, 1),
                }
            )

    # 2) Also check DREAM physical mixtures: non-parent purified populations (0%) vs mixtures stratified by true parent RNA %
    mix_cols = list(props["Mixture"])
    pure_cols = [c for c in tpm.columns if c not in mix_cols]
    dream_map = {
        "T_NK": (
            ["Tregs", "Naive_CD4_T_cells", "Memory_CD4_T_cells", "Memory_CD8_T_cells", "NK_cells"],
            [c for c in pure_cols if not any(k in c for k in ("CD4", "CD8", "Treg", "NK"))],
        ),
        "myeloid": (
            ["Monocytes", "Macrophages", "Dendritic_cells"],
            [
                c
                for c in pure_cols
                if not any(k in c for k in ("Mono", "Macro", "Dendritic", "Neutro"))
            ],
        ),
        "B": (["Naive_B_cells"], [c for c in pure_cols if "B_cells" not in c]),
        "stroma": (
            ["Fibroblasts", "Endothelial_cells"],
            [c for c in pure_cols if c not in ("Fibroblasts", "Endothelial_cells")],
        ),
    }
    dream_lod_rows = []
    for ln, (pcols, null_pure) in dream_map.items():
        gs = [g for g in broad_markers[ln] if g in tpm.index]
        log_tpm = np.log2(tpm.loc[gs].astype(float) + 1.0)
        null_sc = log_tpm[null_pure].mean(axis=0).to_numpy()
        thr_95 = float(np.quantile(null_sc, 0.95))
        mix_sc = log_tpm[mix_cols].mean(axis=0).to_numpy()
        true_f = props[pcols].sum(axis=1).to_numpy(dtype=float)
        for lo, hi, lbl in [
            (0.0001, 0.02, "0-2%"),
            (0.02, 0.05, "2-5%"),
            (0.05, 0.10, "5-10%"),
            (0.10, 0.20, "10-20%"),
            (0.20, 1.0, ">=20%"),
        ]:
            m = (true_f >= lo) & (true_f < hi)
            if m.sum() < 3:
                continue
            pos_sc = mix_sc[m]
            auroc = float(
                roc_auc_score(
                    np.concatenate([np.zeros(len(null_sc)), np.ones(len(pos_sc))]),
                    np.concatenate([null_sc, pos_sc]),
                )
            )
            sens95 = float(np.mean(pos_sc > thr_95)) * 100.0
            dream_lod_rows.append(
                {
                    "Domain": "DREAM_PhysicalMix_vs_ZeroParentPure",
                    "Lineage": ln,
                    "n_markers": len(gs),
                    "n_null": len(null_sc),
                    "n_pos": int(m.sum()),
                    "True_RNA_Bin": lbl,
                    "Null_q95_log2TPM": round(thr_95, 3),
                    "Pos_median_log2TPM": round(float(np.median(pos_sc)), 3),
                    "AUROC": round(auroc, 4),
                    "Sensitivity_at_null_q95_pct": round(sens95, 1),
                }
            )

    df_lod = pd.DataFrame(lod_rows)
    df_dlod = pd.DataFrame(dream_lod_rows)
    df_lod.to_csv(OUT_DIR / "M5_Task1_LOD_46t_spikein.tsv", sep="\t", index=False)
    df_dlod.to_csv(OUT_DIR / "M5_Task1_LOD_DREAM_physical.tsv", sep="\t", index=False)

    print("  [scRNA 46-tumor ablated vs spike-in: Sensitivity@null-q95 (AUROC)]")
    piv = df_lod.pivot(index="Lineage", columns="Spike_pct", values="Sensitivity_at_null_q95_pct")
    print(piv.to_string())
    print("\n  [DREAM physical mixtures vs zero-parent purified controls: Sensitivity@null-q95]")
    print(df_dlod.to_string(index=False))


def run_m6_independent_donor_cohorts():
    """Part C (M6): Report DREAM Task 2, 3A, 3B cleanly by independent Donor Cohort A vs Cohort B + Treg overlap clusters."""
    print("\nComparison of the two DREAM panels")
    t2 = pd.read_table(
        T_NM / "Supplementary_Table_S14c_DREAM_GSE199324_Task2_ParentAbundance_390Sigs.tsv"
    )
    t3a = pd.read_table(
        T_NM / "Supplementary_Table_S14d_DREAM_GSE199324_Task3A_IntraCD4_31Sigs.tsv"
    )
    t3b = pd.read_table(
        T_NM / "Supplementary_Table_S14e_DREAM_GSE199324_Task3B_FineSublineages_277Sigs.tsv"
    )
    s2b = pd.read_table(T_NM / "Supplementary_Table_S2b_Master_Catalog_522_Signatures_Genes.tsv")
    s6e = pd.read_table(T_NM / "Supplementary_Table_S6e_460Strict_GeneOverlap_Clusters.tsv")

    print("\nParent fractions by panel")
    for coh in ["CohortA_48", "CohortB_48", "BM_60_TumorLike", "RM_36_Random", "ALL_96"]:
        sub = t2[t2["cohort"] == coh]
        if len(sub) == 0:
            continue
        dom = sub[sub["is_dom"]]
        print(
            f"  {coh:18s}: Raw={sub['rho_Raw'].median():.3f} | Resid={sub['rho_Resid'].median():.3f} | "
            f"ProbC6={sub['rho_Prob_C6'].median():.3f} | Generic={sub['rho_Generic'].median():.3f} || "
            f"DOM Raw={dom['rho_Raw'].median():.3f} -> ProbC6={dom['rho_Prob_C6'].median():.3f} | "
            f"GrA={sub[sub['grade'] == 'GRADE_A_BULK_READY']['rho_Raw'].median():.3f} vs GrD={sub[sub['grade'] == 'GRADE_D_SCNA_ARTIFACT']['rho_Raw'].median():.3f}"
        )
    # Cross-cohort signature correlation A vs B
    ca = t2[t2["cohort"] == "CohortA_48"].set_index("sig_id")
    cb = t2[t2["cohort"] == "CohortB_48"].set_index("sig_id").reindex(ca.index)
    print(
        f"  Cohort A vs B cross-signature Spearman r: Raw={spearmanr(ca['rho_Raw'], cb['rho_Raw']).statistic:.3f}, "
        f"ProbC6={spearmanr(ca['rho_Prob_C6'], cb['rho_Prob_C6']).statistic:.3f}"
    )

    print("\nSubpopulations of CD4 by panel")
    for coh in ["CohortA_48", "CohortB_48", "BM_60_TumorLike", "RM_36_Random", "ALL_96"]:
        sub = t3a[t3a["cohort"] == coh]
        tr = sub[sub["target"] == "Treg"]
        cln = sub[~sub["is_dom"]]
        nv = sub[sub["target"] == "Naive_CD4"]
        mem = sub[sub["target"] == "Memory_CD4"]
        n_lift = int((tr["part_Prob_F12"] > tr["part_Raw"]).sum())
        print(
            f"  {coh:18s}: Clean(12) Raw={cln['part_Raw'].median():+.3f}/F12={cln['part_Prob_F12'].median():+.3f}/Gen={cln['part_Generic_CD4'].median():+.3f} | "
            f"Treg(14) Raw={tr['part_Raw'].median():+.3f}->F12={tr['part_Prob_F12'].median():+.3f} ({n_lift}/14 up, Gen={tr['part_Generic_CD4'].median():+.3f}) | "
            f"Naive(4) {nv['part_Raw'].median():+.3f}->{nv['part_Prob_F12'].median():+.3f} | Mem(13) {mem['part_Raw'].median():+.3f}->{mem['part_Prob_F12'].median():+.3f}"
        )

    # Check Treg gene-overlap clusters (J >= 0.10) & pairwise Jaccard
    treg_ids = sorted(t3a[t3a["target"] == "Treg"]["sig_id"].unique())
    treg_cl = s6e[s6e["sig_id"].isin(treg_ids)]
    print(f"\n  Treg 14 signatures overlap clustering (S6e):")
    for col in [
        c
        for c in treg_cl.columns
        if "cluster" in c.lower() or "j10" in c.lower() or "j20" in c.lower()
    ]:
        print(
            f"    {col}: {treg_cl[col].nunique()} unique clusters (out of {len(treg_cl)} Treg sigs)"
        )
    # Also compute exact pairwise Jaccard among the 14 Treg sets and check FOXP3/IL2RA/CTLA4 presence
    sig2g = s2b.groupby("sig_id")["gene"].apply(set).to_dict()
    j_vals = []
    for i in range(len(treg_ids)):
        for j in range(i + 1, len(treg_ids)):
            a, b = sig2g.get(treg_ids[i], set()), sig2g.get(treg_ids[j], set())
            j_vals.append(len(a & b) / max(len(a | b), 1))
    has_foxp3 = sum("FOXP3" in sig2g.get(s, set()) for s in treg_ids)
    has_il2ra = sum("IL2RA" in sig2g.get(s, set()) for s in treg_ids)
    has_ctla4 = sum("CTLA4" in sig2g.get(s, set()) for s in treg_ids)
    print(
        f"    Pairwise Jaccard among 14 Treg sigs: median={np.median(j_vals):.3f}, max={np.max(j_vals):.3f}, pct_zero={100 * np.mean(np.array(j_vals) == 0):.1f}%"
    )
    print(
        f"    Core genes present: FOXP3={has_foxp3}/14, IL2RA={has_il2ra}/14, CTLA4={has_ctla4}/14"
    )

    print("\nMatched sublineages by panel")
    for coh in ["CohortA_48", "CohortB_48", "BM_60_TumorLike", "RM_36_Random", "ALL_96"]:
        sub = t3b[(t3b["cohort"] == coh) & (t3b["part_FineGeneric6"].notna())]
        if len(sub) == 0:
            continue
        print(
            f"  {coh:18s}: Raw={sub['part_Raw'].median():+.3f} | ProbC6={sub['part_Prob_C6'].median():+.3f} | "
            f"ProbF12={sub['part_Prob_F12'].median():+.3f} | BroadGen={sub['part_Generic'].median():+.3f} | "
            f"FineGen6={sub['part_FineGeneric6'].median():+.3f}"
        )


def main():
    t0 = time.time()
    props = pd.read_table(DREAM_DIR / "dream_props_S7_S8_13ct.tsv")
    tpm = pd.read_csv(DREAM_DIR / "GSE199324_symbol_tpm.csv.gz").set_index("Gene")
    run_m5_omitted_expression_check(tpm, props)
    run_m5_lod_curves(tpm, props)
    run_m6_independent_donor_cohorts()
    print(f"\nElapsed {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
