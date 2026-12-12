"""Compare program associations by source assignment and quantify Xenium bin scores.

Gating genes are excluded from scored sets. Bin fractions use classified
cells as the denominator."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import mannwhitneyu, rankdata


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

from xenium5k_4cancers_spatial import SLIDES, XEN_DIR, COMP6, load_xenium_slide
from v8_xenium5k_noncircular_audit import (
    GATING_PANELS_ORIG,
    GATING_PANELS_COMPACT,
    classify_cells_from_panel,
    short_grade,
)

T_NM = (
    (ROOT / "manuscript_NM" / "tables")
    if (ROOT / "manuscript_NM" / "tables").exists()
    else (ROOT / "manuscript" / "tables")
)
OUT_DIR = ROOT / "results" / "v11_nm2_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_m8_noncircular_and_roles():
    print("Programs with overlapping genes removed")

    s4h = pd.read_table(
        T_NM / "Supplementary_Table_S4h_Gavish2023_41MPs_460Strict_Decomposition.tsv"
    )
    s6 = pd.read_table(
        T_NM / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv"
    )
    m = s4h[s4h["is_non_epi"] == True].merge(
        s6[
            [
                "sig_id",
                "library",
                "named_parent",
                "med_parent_shap_pct",
                "top_med_lineage",
                "cross_lineage_dominated_in_46t",
            ]
        ],
        on="sig_id",
        how="left",
        suffixes=("", "_s6"),
    )
    # Pure scRNA-only ownership (zero DepMap expression or CN terms!)
    m["scRNA_only_pass"] = ~m["cross_lineage_dominated_in_46t"].astype(bool)
    p_vals = m.loc[m["scRNA_only_pass"], "dm899_r2_cv36"].dropna().to_numpy()
    f_vals = m.loc[~m["scRNA_only_pass"], "dm899_r2_cv36"].dropna().to_numpy()
    stat, p_mwu = mannwhitneyu(f_vals, p_vals, alternative="two-sided")
    print(
        f"  [NON-CIRCULAR scRNA-Only Ownership -> DepMap Gavish 36-MP CV R^2 (n={len(m)} non-epi)]:"
    )
    print(
        f"    scRNA-Only PASS (n={len(p_vals)}): median R^2 = {np.median(p_vals):.3f} (IQR {np.quantile(p_vals, 0.25):.3f}-{np.quantile(p_vals, 0.75):.3f})"
    )
    print(
        f"    scRNA-Only FAIL (n={len(f_vals)}): median R^2 = {np.median(f_vals):.3f} (IQR {np.quantile(f_vals, 0.25):.3f}-{np.quantile(f_vals, 0.75):.3f})"
    )
    print(f"    Mann-Whitney P = {p_mwu:.2e}")

    # Pure scRNA parent-Shapley quartiles (strictly monotonic, zero DepMap input!)
    m["scRNA_Shap_Quartile"] = pd.qcut(
        m["med_parent_shap_pct"],
        q=4,
        labels=["Q1_Lowest (0-25%)", "Q2 (25-50%)", "Q3 (50-75%)", "Q4_Highest (75-100%)"],
    )
    print("  [NON-CIRCULAR scRNA Parent-Shapley Quartiles -> DepMap Gavish 36-MP CV R^2]:")
    q_rows = []
    for q, gdf in m.groupby("scRNA_Shap_Quartile", observed=True):
        r2v = gdf["dm899_r2_cv36"].dropna().to_numpy()
        shv = gdf["med_parent_shap_pct"].dropna().to_numpy()
        print(
            f"    {str(q):24s} (n={len(r2v):3d}, med Shap={np.median(shv):4.1f}%): med MP R^2 = {np.median(r2v):.3f} (IQR {np.quantile(r2v, 0.25):.3f}-{np.quantile(r2v, 0.75):.3f})"
        )
        q_rows.append(
            {
                "Group_Type": "scRNA_Only_Shapley_Quartile",
                "Group": str(q),
                "n": len(r2v),
                "med_scRNA_Shapley_pct": round(float(np.median(shv)), 2),
                "med_DepMap_MP_R2": round(float(np.median(r2v)), 4),
                "q25_R2": round(float(np.quantile(r2v, 0.25)), 4),
                "q75_R2": round(float(np.quantile(r2v, 0.75)), 4),
            }
        )

    # Negative-selected pan-TME libraries vs unscreened libraries (zero DepMap input!)
    neg_libs = {
        "Bagaev_29_Fges",
        "Danaher_2017_14",
        "Rooney_2015",
        "Kotlov_LymphomaMap_27",
        "Salcher_TableS5_Controls",
        "Kieffer_CD2020_CAF7",
    }
    m["is_neg_selected"] = m["library"].isin(neg_libs)
    ns_v = m.loc[m["is_neg_selected"], "dm899_r2_cv36"].dropna().to_numpy()
    un_v = m.loc[~m["is_neg_selected"], "dm899_r2_cv36"].dropna().to_numpy()
    _, p_ns = mannwhitneyu(un_v, ns_v, alternative="two-sided")
    print(
        f"  [NON-CIRCULAR Pan-TME Negative-Selected Libraries (n={len(ns_v)}) vs Unscreened (n={len(un_v)})]:"
    )
    print(
        f"    Negative-selected: med MP R^2 = {np.median(ns_v):.3f} | Unscreened: med MP R^2 = {np.median(un_v):.3f} (MWU P = {p_ns:.2e})"
    )
    q_rows.append(
        {
            "Group_Type": "Library_Design_ZeroDepMap",
            "Group": "PanTME_NegativeSelected",
            "n": len(ns_v),
            "med_scRNA_Shapley_pct": round(
                float(m.loc[m["is_neg_selected"], "med_parent_shap_pct"].median()), 2
            ),
            "med_DepMap_MP_R2": round(float(np.median(ns_v)), 4),
            "q25_R2": round(float(np.quantile(ns_v, 0.25)), 4),
            "q75_R2": round(float(np.quantile(ns_v, 0.75)), 4),
        }
    )
    q_rows.append(
        {
            "Group_Type": "Library_Design_ZeroDepMap",
            "Group": "Unscreened_Bulk_or_scRNA",
            "n": len(un_v),
            "med_scRNA_Shapley_pct": round(
                float(m.loc[~m["is_neg_selected"], "med_parent_shap_pct"].median()), 2
            ),
            "med_DepMap_MP_R2": round(float(np.median(un_v)), 4),
            "q25_R2": round(float(np.quantile(un_v, 0.25)), 4),
            "q75_R2": round(float(np.quantile(un_v, 0.75)), 4),
        }
    )
    pd.DataFrame(q_rows).to_csv(OUT_DIR / "M8_NonCircular_MP_R2_Audit.tsv", sep="\t", index=False)

    # Complete Dataset Role Matrix (M8)
    roles = [
        (
            "Discovery 4-cancer scRNA (Pelka CRC 11, Zilionis NSCLC 5, Pozniak Mel 22, Tran Bladder 8; n=46)",
            "Training / Grading (Coarse-6)",
            "4-fold LOCO outer CV (never in own fold)",
            "Discovery grading, variance decomp., LOCO baselines, LOD spike-in",
            "Bladder (8) also enters Fine-12 LOO CV (held out when testing Bladder)",
        ),
        (
            "Unseen 4-cancer scRNA (Wu Breast 26, Kim LUAD 11, Lu HCC 10, Zhang ccRCC 7; n=54)",
            "Zero-Shot for Coarse-6 Grading & Prob(C6)",
            "Breast (26) + LUAD (11) enter Fine-12 3-organ LOO CV ONLY",
            "Zero-shot Coarse-6 Shapley & Prob(C6); Fine-12 evaluated strictly leave-one-organ-out",
            "NEVER used for Coarse-6 thresholds or Prob(C6) weights; clearly separated from Fine-12",
        ),
        (
            "DepMap 24Q4 Pure Cancer Cell Lines (n=899 carcinoma / 1,301 solid / 108 lymphoma / 131 sarcoma)",
            "S6 uses all 899 carcinoma lines for graded expression. S12b uses 446 train and lists 453 test lines separately.",
            "Malignant envelope and held-out recovery use the 446/453 split",
            "Zero-TME negative controls, CE7 cis-CN, non-circular scRNA-only MP R^2",
            "Never use Grade C/D to validate DepMap MP R^2 (use scRNA-only Pass/Fail instead)",
        ),
        (
            "DREAM GSE199324 Physical RNA Mixtures (96 mixes across 2 donor cohorts A & B + 22 pure pops)",
            "Zero-Shot External Evaluation",
            "None (0% training/tuning)",
            "Task 1 omitted-lineage recovery, Task 1 LOD, Task 2 abundance, Task 3 sublineage",
            "Reported both by independent donor cohorts (A vs B) and tumor-like/random subsets",
        ),
        (
            "CPTAC 7-Cohort Mass-Spec Proteomics (n=770 tumors incl. OOD CNS GBM)",
            "Zero-Shot External Evaluation",
            "None (0% training/tuning)",
            "Orthogonal 0%-gene-overlap protein validation (Catalog + Held-Out + CE7)",
            "TMT protein quantification independent of RNA sequencing",
        ),
        (
            "Wu 2021 Matched Real Bulk Breast RNA-seq (n=24)",
            "Zero-Shot External Evaluation",
            "None (0% training/tuning)",
            "Real clinical Illumina bulk concordance (Catalog + Held-Out)",
            "Separate bulk libraries from Wu scRNA",
        ),
        (
            "In-vivo Breast PDXs (GSE183187, n=93) & Bladder PDOs (GSE103990, n=28)",
            "Zero-Shot External Evaluation",
            "None (0% training/tuning)",
            "Task 1 biological zero-TME negative controls",
            "Pure malignant in-vivo/organoid models",
        ),
        (
            "10x Xenium Prime 5K (4 organs: Lung, Breast, Ovarian, Prostate; 1,250,282 cells)",
            "Zero-Shot External Evaluation",
            "None (0% training/tuning)",
            "0%-overlap single-cell ownership, same-slide coarsening and gated fractions among classified cells",
            "Intact FFPE spatial; zero dissociation",
        ),
        (
            "10x Visium HD FFPE CRC (P1CRC, P2CRC, P5CRC; 8 um & 56 um bins)",
            "Zero-Shot External Evaluation",
            "None (0% training/tuning)",
            "S7b on three sections. S15i depth adjustment on P1 and P2 only.",
            "Intact FFPE spatial",
        ),
        (
            "TCGA Pan-Cancer Atlas (CN: n=9,234 across 28 cancers incl. n=5,804 overlapping EcoTyper discovery tumors across 15/16 cancers [5,840 w/ CHOL]; Cox OS: n=8,086 across 30 cancers)",
            "Zero-Shot External Evaluation",
            "None (0% training/tuning)",
            "Direct within-cancer CE7 vs focal amplicon CN validation (pan-TCGA & EcoTyper discovery overlap) & Cox attenuation",
            "Extended pan-TCGA + verified overlapping EcoTyper discovery barcodes",
        ),
        (
            "IMvigor210 CD8 IHC (n=150/284) & 6-Trial ICB Cohort (n=662)",
            "Zero-Shot External Evaluation (cancer-held-out refs)",
            "Cancer-type holdout (NoBladder/NoMel/NoNSCLC)",
            "Pathologist CD8 IHC AUROC & exploratory clinical survival pooling (null OS)",
            "No target cancer ever in reference",
        ),
        (
            "13 Independent 2020-2026 Held-Out Studies (n=140 signatures screened from 39)",
            "Zero-Shot Signature Generalization",
            "None (frozen v1.3.0 rules)",
            "External replication on CPTAC, Xenium 5K, Wu 24, Unseen 54",
            "Zero retraining or threshold adjustment",
        ),
        (
            "Normal Human Cortex DLPFC (Huuki-Myers 2025; 19 snRNA blocks, 110 real bulk, 9 donors IF)",
            "Leave-One-Donor-Out (LODO) Non-Cancer CV",
            "10-fold LODO & 5-vs-5 donor split (zero cancer term)",
            "Non-neoplastic mass-action boundary & orthogonal RNAScope/IF validation",
            "Zero oncology data or malignant envelope",
        ),
    ]
    df_roles = pd.DataFrame(
        roles,
        columns=[
            "Dataset",
            "Primary_Role",
            "CrossValidation_or_Split",
            "Evaluated_Endpoints",
            "Leakage_Safeguard",
        ],
    )
    df_roles.to_csv(OUT_DIR / "M8_Dataset_Role_Matrix.tsv", sep="\t", index=False)
    print(f"  [OK] Saved M8_Dataset_Role_Matrix.tsv ({len(df_roles)} datasets)")


def fast_spearman_rows_vs_rows(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """A: (M, N), B: (K, N) -> exact Spearman (M, K)."""
    Ar = np.apply_along_axis(rankdata, 1, A)
    Br = np.apply_along_axis(rankdata, 1, B)
    Ar -= Ar.mean(axis=1, keepdims=True)
    Br -= Br.mean(axis=1, keepdims=True)
    An = np.linalg.norm(Ar, axis=1, keepdims=True)
    Bn = np.linalg.norm(Br, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (Ar @ Br.T) / (An @ Bn.T)


def run_m11_xenium_bin_proportions():
    print("\n" + "=" * 95)
    print("Xenium bin scores and estimated cell fractions")

    s6 = pd.read_table(
        T_NM / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv"
    ).set_index("sig_id")
    s2b = pd.read_table(T_NM / "Supplementary_Table_S2b_Master_Catalog_522_Signatures_Genes.tsv")
    sig2g = s2b.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    st_ne = s6[s6["strict_cell_type"].astype(bool) & (s6["named_parent"] != "epithelial")].copy()
    st_ne["grade_s"] = st_ne["EchoAudit_Grade"].map(short_grade)
    sids = list(st_ne.index)
    par_idx = np.array([COMP6.index(p) for p in st_ne["named_parent"]], dtype=int)
    grades = st_ne["grade_s"].to_numpy()

    # Use Compact56_2x (breast-augmented, higher classification coverage) AND Orig103_3x
    configs = [
        ("Compact56_2x_ZeroOverlap", GATING_PANELS_COMPACT, 2.0),
        ("Orig103_3x_ZeroOverlap", GATING_PANELS_ORIG, 3.0),
    ]

    bin_cov_rows = []
    sig_scale_rows = []

    for cfg_name, panel, ratio in configs:
        excl_genes = set(g for gs in panel.values() for g in gs)
        print(
            f"\n--- Config: {cfg_name} (excluded {len(excl_genes)} gating markers) ---", flush=True
        )
        # Accumulate per-signature Spearman across 4 slides for each scale
        per_scale_rhos = {sc: [] for sc in (16, 32, 56)}
        per_scale_ng = None

        for organ, h5_fn, pq_fn, _ in SLIDES:
            genes, mat_csr, cells_df = load_xenium_slide(
                XEN_DIR / h5_fn, XEN_DIR / pq_fn, min_tx=30
            )
            x_um = cells_df["x_centroid"].to_numpy(dtype=np.float64)
            y_um = cells_df["y_centroid"].to_numpy(dtype=np.float64)
            g2i = {g: i for i, g in enumerate(genes)}
            n_cells = mat_csr.shape[1]
            cell_cls = classify_cells_from_panel(
                genes, mat_csr, panel, min_genes=2, dom_ratio=ratio
            )
            sc_class_pct = 100.0 * float(np.mean(cell_cls >= 0))
            bin_cov_rows.append(
                {
                    "Config": cfg_name,
                    "Organ": organ,
                    "Scale": "SingleCell",
                    "n_units": n_cells,
                    "Classified_pct": round(sc_class_pct, 2),
                    "Median_cells_per_bin": 1.0,
                }
            )

            # Build strictly 0%-overlap signature sparse indicator matrix (n_sigs x G)
            r_ix, c_ix, v_ix = [], [], []
            n_ret = np.zeros(len(sids), dtype=np.int32)
            for si, sid in enumerate(sids):
                gs = [g for g in sig2g.get(sid, []) if g in g2i and g not in excl_genes]
                n_ret[si] = len(gs)
                if len(gs) > 0:
                    w = 1.0 / len(gs)
                    for g in gs:
                        r_ix.append(si)
                        c_ix.append(g2i[g])
                        v_ix.append(w)
            S_mat = csr_matrix(
                (v_ix, (r_ix, c_ix)), shape=(len(sids), len(genes)), dtype=np.float64
            )
            if per_scale_ng is None:
                per_scale_ng = n_ret.copy()
            else:
                per_scale_ng = np.minimum(per_scale_ng, n_ret)

            for bin_um in (16, 32, 56):
                bx = np.floor((x_um - x_um.min()) / float(bin_um)).astype(np.int64)
                by = np.floor((y_um - y_um.min()) / float(bin_um)).astype(np.int64)
                bkey = bx * 1000000 + by
                _, inv_b, cnt_b = np.unique(bkey, return_inverse=True, return_counts=True)
                n_bins = len(cnt_b)
                # Map cells -> bins: B_map (n_cells x n_bins)
                B_map = csr_matrix(
                    (np.ones(n_cells, dtype=np.float64), (np.arange(n_cells), inv_b)),
                    shape=(n_cells, n_bins),
                )
                # Aggregate counts per bin: (G x n_bins)
                bin_mat = (mat_csr @ B_map).tocsr()
                bin_lib = np.asarray(bin_mat.sum(axis=0)).ravel()
                # Also compute classified-bin rate (under single-label gate at bin level) AND true cell-count proportions
                bin_cls = classify_cells_from_panel(
                    genes, bin_mat, panel, min_genes=2, dom_ratio=ratio
                )
                bin_class_pct = 100.0 * float(np.mean(bin_cls >= 0))

                # Ground-truth parent cell counts inside each bin (6 x n_bins) from single-cell labels
                true_cnt = np.zeros((6, n_bins), dtype=np.float64)
                for k in range(6):
                    mk = cell_cls == k
                    if mk.any():
                        np.add.at(true_cnt[k], inv_b[mk], 1.0)
                tot_cls_in_bin = true_cnt.sum(axis=0)
                # Require bins with >= 20 UMIs and >= 1 classified cell (or >= 1 total cell) so true fraction is defined
                valid_b = (bin_lib >= 20.0) & (tot_cls_in_bin >= 1.0)
                # Subsample up to 25,000 valid bins deterministically if huge (16 um has ~100k+ bins) for fast exact Spearman
                valid_idx = np.where(valid_b)[0]
                if len(valid_idx) > 25000:
                    rng = np.random.default_rng(42)
                    valid_idx = np.sort(rng.choice(valid_idx, size=25000, replace=False))

                true_prop = true_cnt[:, valid_idx] / tot_cls_in_bin[None, valid_idx]  # (6 x n_eval)
                # Normalize bin_mat[:, valid_idx] to log1p(CP10K) via sparse scaling
                sub_b = bin_mat[:, valid_idx].tocsc()
                inv_l = 10000.0 / np.maximum(bin_lib[valid_idx], 1.0)
                # Multiply columns by inv_l
                sub_cp = sub_b.multiply(inv_l[None, :]).tocsr()
                sub_cp.data = np.log1p(sub_cp.data)
                # Signature bin scores: (n_sigs x n_eval)
                sig_sc = (S_mat @ sub_cp).toarray()
                corr_m = fast_spearman_rows_vs_rows(sig_sc, true_prop)  # (n_sigs x 6)
                par_rhos = corr_m[np.arange(len(sids)), par_idx]
                par_rhos[n_ret == 0] = np.nan
                per_scale_rhos[bin_um].append(par_rhos)

                bin_cov_rows.append(
                    {
                        "Config": cfg_name,
                        "Organ": organ,
                        "Scale": f"{bin_um}um",
                        "n_units": n_bins,
                        "Classified_pct": round(bin_class_pct, 2),
                        "Median_cells_per_bin": round(float(np.median(cnt_b)), 2),
                        "n_eval_bins": len(valid_idx),
                    }
                )

        # Aggregate median Spearman across the 4 organs per signature, then summarize by Grade AND min retained genes
        print(
            "  Retained 0%-overlap gene count quantiles across 442 non-epi signatures:",
            {q: int(np.quantile(per_scale_ng, q)) for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)},
            f"| n>=1: {(per_scale_ng >= 1).sum()}, n>=3: {(per_scale_ng >= 3).sum()}, n>=5: {(per_scale_ng >= 5).sum()}, n>=10: {(per_scale_ng >= 10).sum()}",
        )

        for bin_um in (16, 32, 56):
            med_4org = np.nanmedian(np.vstack(per_scale_rhos[bin_um]), axis=0)
            for min_g in (1, 3, 5, 10):
                for gr in ("Grade_A", "Grade_B", "Grade_C_Cross", "Grade_C_Canc", "Grade_D"):
                    msk = (grades == gr) & (per_scale_ng >= min_g) & np.isfinite(med_4org)
                    if msk.sum() == 0:
                        continue
                    v = med_4org[msk]
                    sig_scale_rows.append(
                        {
                            "Config": cfg_name,
                            "Scale_um": bin_um,
                            "Min_Retained_Genes": min_g,
                            "Grade": gr,
                            "n_sigs": int(msk.sum()),
                            "Median_BinProp_Rho": round(float(np.median(v)), 4),
                            "IQR_25": round(float(np.quantile(v, 0.25)), 4),
                            "IQR_75": round(float(np.quantile(v, 0.75)), 4),
                        }
                    )

    df_cov = pd.DataFrame(bin_cov_rows)
    df_res = pd.DataFrame(sig_scale_rows)
    df_cov.to_csv(OUT_DIR / "M11_Xenium5K_Classified_Bin_Coverage.tsv", sep="\t", index=False)
    df_res.to_csv(
        OUT_DIR / "M11_Xenium5K_BinScore_vs_TrueCellProp_and_GeneThresh.tsv", sep="\t", index=False
    )

    print("\nClassified share by bin size")
    print(
        df_cov.groupby(["Config", "Scale"])[["Classified_pct", "Median_cells_per_bin"]]
        .mean()
        .round(2)
        .to_string()
    )

    print("\nBin score versus classified parent fraction")
    for cfg in ["Compact56_2x_ZeroOverlap", "Orig103_3x_ZeroOverlap"]:
        print(f"\n  [{cfg}] (Min retained genes = 1 vs >= 5):")
        sub1 = df_res[(df_res["Config"] == cfg) & (df_res["Min_Retained_Genes"] == 1)]
        sub5 = df_res[(df_res["Config"] == cfg) & (df_res["Min_Retained_Genes"] == 5)]
        print("   >= 1 retained gene:")
        print(
            sub1.pivot(index="Grade", columns="Scale_um", values="Median_BinProp_Rho").to_string()
        )
        print("   >= 5 retained genes:")
        print(
            sub5.pivot(index="Grade", columns="Scale_um", values="Median_BinProp_Rho").to_string()
        )


def main():
    t0 = time.time()
    run_m8_noncircular_and_roles()
    run_m11_xenium_bin_proportions()
    print(f"\nM8 & M11 finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
