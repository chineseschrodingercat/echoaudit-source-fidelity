"""Evaluate lineage and sublineage scores against the DREAM RNA recipes.

Use the target map created by v10_dream_preregister_map.py. Standardization
is specific to the evaluated subset. Sublineage correlations adjust for
the corresponding parent share."""

from __future__ import annotations

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata, spearmanr


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

for _cand in (
    ROOT / "echoaudit_pkg" / "src",
    Path(__file__).resolve().parents[2] / "echoaudit_pkg" / "src",
):
    if _cand.exists():
        sys.path.insert(0, str(_cand))
        break
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

from echoaudit.probabilistic import (
    compute_hierarchical_fine12_posterior,
    compute_mass_action_posterior,
    load_fine12_sibling_posteriors,
)
from state_titration_and_residual_baseline import GENERIC_PARENT_MARKERS

DATA_DIR = ROOT / "temp" / "data" / "dream_gse199324"
T_IN = (
    (ROOT / "manuscript_NM" / "tables")
    if (ROOT / "manuscript_NM" / "tables").exists()
    else (ROOT / "manuscript" / "tables")
)
OUT_DIR = ROOT / "results" / "v10_dream_gse199324"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 6 or np.std(x[m]) < 1e-12 or np.std(y[m]) < 1e-12:
        return float("nan")
    return float(spearmanr(x[m], y[m]).statistic)


def partial_spearman_batch(X: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Fast vectorized partial Spearman for rows of X (M x N) vs Y (M x N) controlling for Z (M x N)."""
    M, N = X.shape
    out = np.full(M, np.nan, dtype=np.float64)
    for i in range(M):
        x, y, z = X[i], Y[i], Z[i]
        m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        if m.sum() < 8:
            continue
        rx = rankdata(x[m]).astype(np.float64)
        ry = rankdata(y[m]).astype(np.float64)
        rz = rankdata(z[m]).astype(np.float64)
        rx -= rx.mean()
        ry -= ry.mean()
        sx = np.dot(rx, rx)
        sy = np.dot(ry, ry)
        if sx < 1e-12 or sy < 1e-12:
            continue
        rz -= rz.mean()
        sz = np.dot(rz, rz)
        if sz < 1e-12:
            out[i] = float(np.dot(rx, ry) / np.sqrt(sx * sy))
        else:
            ex = rx - (np.dot(rx, rz) / sz) * rz
            ey = ry - (np.dot(ry, rz) / sz) * rz
            den = np.sqrt(np.dot(ex, ex) * np.dot(ey, ey))
            if den >= 1e-12:
                out[i] = float(np.dot(ex, ey) / den)
    return out


def partial_spearman_matrix_fast(
    M_mat: np.ndarray, Y_mat: np.ndarray, Z_mat: np.ndarray
) -> np.ndarray:
    """Ultra-fast fully vectorized partial Spearman when all entries are finite (no NaNs)."""
    # Rank along axis=1 using argsort(argsort) with tie-safe fallback only if needed;
    # Use scipy.stats.rankdata(arr, axis=1) which is C-vectorized
    RX = rankdata(M_mat, axis=1)
    RY = rankdata(Y_mat, axis=1)
    RZ = rankdata(Z_mat, axis=1)
    RX -= RX.mean(axis=1, keepdims=True)
    RY -= RY.mean(axis=1, keepdims=True)
    RZ -= RZ.mean(axis=1, keepdims=True)
    sz = np.sum(RZ * RZ, axis=1, keepdims=True)
    ok_z = sz > 1e-12
    sz_safe = np.where(ok_z, sz, 1.0)
    bx = np.where(ok_z, np.sum(RX * RZ, axis=1, keepdims=True) / sz_safe, 0.0)
    by = np.where(ok_z, np.sum(RY * RZ, axis=1, keepdims=True) / sz_safe, 0.0)
    EX = RX - bx * RZ
    EY = RY - by * RZ
    den = np.sqrt(np.sum(EX * EX, axis=1) * np.sum(EY * EY, axis=1))
    num = np.sum(EX * EY, axis=1)
    return np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), np.nan)


def residualize_ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    X_aug = np.column_stack([np.ones(len(y)), X])
    beta, _, _, _ = np.linalg.lstsq(X_aug, y, rcond=None)
    return y - X_aug @ beta


def cluster_avglink_j10(sig_ids: list[str], sig_genes: dict[str, list[str]]) -> np.ndarray:
    """Average-linkage hierarchical clustering at Jaccard >= 0.10 (distance <= 0.90)."""
    n = len(sig_ids)
    if n <= 1:
        return np.ones(n, dtype=int)
    sets = [set(sig_genes.get(s, [])) for s in sig_ids]
    dist = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        si = sets[i]
        for j in range(i + 1, n):
            sj = sets[j]
            u = len(si | sj)
            d = 1.0 - (len(si & sj) / u) if u > 0 else 1.0
            dist[i, j] = dist[j, i] = d
    Z = linkage(squareform(dist, checks=False), method="average")
    return fcluster(Z, t=0.90, criterion="distance")


def cluster_boot_p(
    vals: np.ndarray, clusters: np.ndarray, B: int = 2000, seed: int = 42
) -> tuple[float, float, float, float]:
    """AvgLink_J10 cluster bootstrap for paired median difference vals."""
    ok = np.isfinite(vals)
    v = vals[ok]
    c = clusters[ok]
    if len(v) < 3:
        return float("nan"), float("nan"), float("nan"), float("nan")
    obs = float(np.median(v))
    uniq_c = np.unique(c)
    c_idx = [np.where(c == u)[0] for u in uniq_c]
    n_c = len(c_idx)
    rng = np.random.default_rng(seed)
    boots = np.empty(B, dtype=np.float64)
    for b in range(B):
        draw = rng.integers(0, n_c, size=n_c)
        samp = np.concatenate([c_idx[d] for d in draw])
        boots[b] = float(np.median(v[samp]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = min(1.0, 2.0 * min((np.sum(boots <= 0) + 1) / (B + 1), (np.sum(boots >= 0) + 1) / (B + 1)))
    return obs, float(lo), float(hi), float(p)


def build_reference_weights():
    """Load frozen oncology training reference table (46 tumors + 446 train DepMap) and
    compute unmodified EchoAudit-Prob Coarse-6 (gamma=2), Hierarchical Fine-12 (gamma=2),
    Hard-purified masks, and top-10 training GenericParentMarkers (ZERO DREAM peeking!)."""
    ref_path = ROOT / "echoaudit_pkg" / "examples" / "echopurge_reference_table_loco.tsv.gz"
    if not ref_path.exists():
        ref_path = (
            Path(__file__).resolve().parents[2]
            / "echoaudit_pkg"
            / "examples"
            / "echopurge_reference_table_loco.tsv.gz"
        )
    ref_df = pd.read_table(ref_path).set_index("gene")
    assert (
        "DepMapTrain_med_log2TPM" in ref_df.columns and "DepMapTrain_q90_log2TPM" in ref_df.columns
    )

    lineages = ["epithelial", "stroma", "myeloid", "T_NK", "B", "Neutrophil"]
    w_coarse = {}
    gen_markers = {}
    for ln in lineages:
        w_coarse[ln] = compute_mass_action_posterior(ref_df, ln)
        cpm_col = f"CPM_{ln}"
        mol_col = f"MolShare_{ln}"
        sub = ref_df[ref_df[cpm_col] >= 2.0].copy()
        if ln != "epithelial":
            sub = sub[sub["DepMapTrain_med_log2TPM"] < 1.0]
        sub = sub.sort_values([mol_col, cpm_col], ascending=[False, False])
        gen_markers[ln] = sub.index[:10].astype(str).tolist()

    # Load bundled Hierarchical Fine-12 sibling posteriors (45 three-organ tumors, keyword-only sibling_df!)
    sib_df = load_fine12_sibling_posteriors()
    fine_types = [
        "CD8_T",
        "CD4_T",
        "NK",
        "Macrophage",
        "DC",
        "Mast",
        "Fibroblast",
        "Endothelial",
        "B_cell",
        "Plasma",
    ]
    w_fine12 = {}
    for ft in fine_types:
        w_fine12[ft] = compute_hierarchical_fine12_posterior(ref_df, ft, sibling_df=sib_df)
    assert len(w_fine12) == 10, "Fine-12 posteriors failed to build!"
    return ref_df, w_coarse, w_fine12, gen_markers


def hard_purify_genes(genes: list[str], parent: str, ref_df: pd.DataFrame) -> list[str]:
    """Exact frozen EchoAudit default discrete purification thresholds (from echoaudit v1.3.0)."""
    cpm_col = f"CPM_{parent}"
    mol_col = f"MolShare_{parent}"
    r_col = f"R_{parent}"
    kept = []
    for g in genes:
        if g not in ref_df.index:
            continue
        row = ref_df.loc[g]
        if parent != "epithelial":
            if float(row["DepMapTrain_med_log2TPM"]) >= 1.5:
                continue
            if float(row[cpm_col]) < 1.0:
                continue
            if float(row[r_col]) < 2.0:
                continue
            mol_thr = 0.25 if parent == "Neutrophil" else 0.40
            if float(row[mol_col]) < mol_thr:
                continue
        kept.append(g)
    return kept


def main():
    t0 = time.time()
    print("DREAM recipe analysis")

    man = pd.read_table(OUT_DIR / "dream_preregistered_signature_map.tsv")
    s2b = pd.read_table(T_IN / "Supplementary_Table_S2b_Master_Catalog_522_Signatures_Genes.tsv")
    sig_genes = (
        s2b.groupby("sig_id")["gene"]
        .apply(lambda s: [str(x) for x in s.dropna().unique()])
        .to_dict()
    )

    tpm = pd.read_csv(DATA_DIR / "GSE199324_symbol_tpm.csv.gz", index_col=0)
    props = pd.read_table(DATA_DIR / "dream_props_S7_S8_13ct.tsv", index_col=0)
    admix = sorted(props.index.tolist())
    assert len(admix) == 96 and all(s in tpm.columns for s in admix)

    props["epithelial"] = props["breast"] + props["CRC"]
    props["Total_CD4"] = props["Naive_CD4_T_cells"] + props["Memory_CD4_T_cells"] + props["Tregs"]
    props["T_NK"] = props["Total_CD4"] + props["Memory_CD8_T_cells"] + props["NK_cells"]
    props["myeloid"] = props["Macrophages"] + props["Monocytes"] + props["Dendritic_cells"]
    props["stroma"] = props["Fibroblasts"] + props["Endothelial_cells"]
    props["B"] = props["Naive_B_cells"]
    props["Neutrophil"] = 0.0

    props["ratio_Treg_in_CD4"] = props["Tregs"] / np.maximum(props["Total_CD4"], 1e-9)
    props["ratio_Mem_in_CD4"] = props["Memory_CD4_T_cells"] / np.maximum(props["Total_CD4"], 1e-9)
    props["ratio_Naive_in_CD4"] = props["Naive_CD4_T_cells"] / np.maximum(props["Total_CD4"], 1e-9)
    props["ratio_CD8_in_TNK"] = props["Memory_CD8_T_cells"] / np.maximum(props["T_NK"], 1e-9)
    props["ratio_CD4_in_TNK"] = props["Total_CD4"] / np.maximum(props["T_NK"], 1e-9)
    props["ratio_NK_in_TNK"] = props["NK_cells"] / np.maximum(props["T_NK"], 1e-9)
    props["ratio_Macro_in_Mye"] = props["Macrophages"] / np.maximum(props["myeloid"], 1e-9)
    props["ratio_Mono_in_Mye"] = props["Monocytes"] / np.maximum(props["myeloid"], 1e-9)
    props["ratio_DC_in_Mye"] = props["Dendritic_cells"] / np.maximum(props["myeloid"], 1e-9)
    props["ratio_Fibro_in_Str"] = props["Fibroblasts"] / np.maximum(props["stroma"], 1e-9)
    props["ratio_Endo_in_Str"] = props["Endothelial_cells"] / np.maximum(props["stroma"], 1e-9)

    expr_all = np.log2(tpm[admix] + 1.0)
    expr_pur = np.log2(tpm[[c for c in tpm.columns if c not in props.index]] + 1.0)

    ref_df, w_coarse, w_fine12, gen_markers = build_reference_weights()
    print(
        "Frozen GenericParentMarkers (oncology training, DepMap<1):",
        {k: v[:5] for k, v in gen_markers.items()},
    )
    print("Verified Fine-12 posteriors loaded:", sorted(w_fine12.keys()))

    # Verify Prob_C6 != Prob_F12
    diff_cd4 = float(np.mean(np.abs(w_coarse["T_NK"] - w_fine12["CD4_T"])))
    diff_cd8 = float(np.mean(np.abs(w_coarse["T_NK"] - w_fine12["CD8_T"])))
    print(
        f"Sanity check |w_coarse - w_fine12| mean abs diff: CD4_T={diff_cd4:.4f}, CD8_T={diff_cd8:.4f}",
        flush=True,
    )

    # PURIFIED 22-POPULATION SANITY CHECK (Treg / Mem CD4 / Naive CD4)

    print("\n" + "=" * 102)
    print("Marker expression in 22 purified inputs")
    cd4_man = man[man["dream_intra_cd4_target"].notna()].copy()
    pur_cd4_cols = {
        "Treg": ["Tregs"],
        "Memory_CD4": ["Memory_CD4_T_cells_1", "Memory_CD4_T_cells_2"],
        "Naive_CD4": ["Naive_CD4_T_cells_1", "Naive_CD4_T_cells_2"],
    }
    pur_rows = []
    for row in cd4_man.itertuples():
        gs = [g for g in sig_genes.get(row.sig_id, []) if g in expr_pur.index]
        tgt = row.dream_intra_cd4_target
        t_cols = pur_cd4_cols[tgt]
        o_cols = [c for k, v in pur_cd4_cols.items() if k != tgt for c in v]
        m_tgt = float(expr_pur.loc[gs, t_cols].mean(axis=1).mean())
        m_oth = float(expr_pur.loc[gs, o_cols].mean(axis=1).mean())
        m_epi = float(expr_pur.loc[gs, ["Breast", "CRC"]].mean(axis=1).mean())
        m_cd8 = float(
            expr_pur.loc[gs, ["Memory_CD8_T_cells_1", "Memory_CD8_T_cells_2"]].mean(axis=1).mean()
        )
        pur_rows.append(
            dict(
                sig_id=row.sig_id,
                target=tgt,
                grade=row.EchoAudit_Grade,
                is_dom=bool(row.is_dominated_frozen),
                lfc_vs_otherCD4=m_tgt - m_oth,
                lfc_vs_epi=m_tgt - m_epi,
                lfc_vs_cd8=m_tgt - m_cd8,
                target_highest_in_CD4=(
                    m_tgt
                    > max(
                        float(expr_pur.loc[gs, pur_cd4_cols[k]].mean(axis=1).mean())
                        for k in pur_cd4_cols
                        if k != tgt
                    )
                ),
            )
        )
    df_pur = pd.DataFrame(pur_rows)
    for tgt, g in df_pur.groupby("target"):
        print(
            f"  Purified [{tgt:10s} n={len(g):2d}]: Target-is-top-CD4={g.target_highest_in_CD4.sum():2d}/{len(g):2d} "
            f"| med dLog2(Tgt-OtherCD4)={g.lfc_vs_otherCD4.median():+.2f} "
            f"| med dLog2(Tgt-Cancer)={g.lfc_vs_epi.median():+.2f} "
            f"| med dLog2(Tgt-CD8)={g.lfc_vs_cd8.median():+.2f}"
        )

    # Bulk purity + proliferation covariates (unsupervised canonical markers)
    epi_genes = [
        g
        for g in ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "CLDN4", "CLDN7", "ESR1", "CDX2"]
        if g in expr_all.index
    ]
    prolif_genes = [
        g
        for g in [
            "MKI67",
            "TOP2A",
            "CDK1",
            "CCNB1",
            "CCNB2",
            "BUB1",
            "BIRC5",
            "UBE2C",
            "PCNA",
            "MCM2",
        ]
        if g in expr_all.index
    ]

    def score_cohort(sample_ids: list[str]):
        ex = expr_all[sample_ids]
        mu = ex.mean(axis=1)
        sd = ex.std(axis=1).replace(0, 1.0)
        z = ex.sub(mu, axis=0).div(sd, axis=0)

        cov_epi = z.loc[epi_genes].mean(axis=0).to_numpy(dtype=float)
        cov_pro = z.loc[prolif_genes].mean(axis=0).to_numpy(dtype=float)
        X_cov = np.column_stack([cov_epi, cov_pro])

        gen_sc = {}
        for ln, gs in gen_markers.items():
            ok = [g for g in gs if g in z.index]
            gen_sc[ln] = z.loc[ok].mean(axis=0).to_numpy(dtype=float)
        cd4_gen_ok = [
            g for g in ["CD4", "CD3D", "CD3E", "CD3G", "IL7R", "TRAC", "LCK", "CD2"] if g in z.index
        ]
        gen_sc["Total_CD4_Generic"] = z.loc[cd4_gen_ok].mean(axis=0).to_numpy(dtype=float)
        treg6_ok = [
            g for g in ["FOXP3", "IL2RA", "CTLA4", "TIGIT", "IKZF2", "TNFRSF4"] if g in z.index
        ]
        gen_sc["Treg_Generic6"] = z.loc[treg6_ok].mean(axis=0).to_numpy(dtype=float)

        # Granularity-matched 6-gene fine-sublineage marker baselines (pre-defined in GENERIC_PARENT_MARKERS)
        fine_gen_sc = {}
        for ft, gs in GENERIC_PARENT_MARKERS.items():
            ok = [g for g in gs if g in z.index]
            if len(ok) >= 2:
                fine_gen_sc[ft] = z.loc[ok].mean(axis=0).to_numpy(dtype=float)

        scores = {}
        for row in man.itertuples():
            sid = row.sig_id
            par = row.named_parent
            f12 = row.fine12_frozen if pd.notna(row.fine12_frozen) else None
            ft_dream = (
                row.dream_fine_sublineage_target
                if pd.notna(row.dream_fine_sublineage_target)
                else None
            )
            gs = [g for g in sig_genes.get(sid, []) if g in z.index]
            if len(gs) < 2:
                scores[sid] = {
                    m: np.full(len(sample_ids), np.nan)
                    for m in (
                        "Raw",
                        "Resid",
                        "Hard",
                        "Prob_C6",
                        "Prob_F12",
                        "Generic",
                        "Generic_CD4",
                        "TregGeneric6",
                        "FineGeneric6",
                    )
                }
                continue
            mat = z.loc[gs].to_numpy(dtype=float)
            s_raw = mat.mean(axis=0)
            s_res = residualize_ols(s_raw, X_cov)

            hk = [g for g in hard_purify_genes(gs, par, ref_df) if g in z.index]
            s_hard = (
                z.loc[hk].mean(axis=0).to_numpy(dtype=float)
                if len(hk) >= 2
                else np.full(len(sample_ids), np.nan)
            )

            wc_ser = w_coarse[par]
            wc = np.clip(np.nan_to_num([float(wc_ser.get(g, 0.0)) for g in gs], nan=0.0), 0.0, 1.0)
            wc2 = wc**2
            wc_n = wc2 / wc2.sum() if wc2.sum() > 1e-12 else np.ones_like(wc2) / len(wc2)
            s_c6 = wc_n @ mat

            if f12 in w_fine12:
                wf_ser = w_fine12[f12]
                wf = np.clip(
                    np.nan_to_num([float(wf_ser.get(g, 0.0)) for g in gs], nan=0.0), 0.0, 1.0
                )
                wf2 = wf**2
                wf_n = wf2 / wf2.sum() if wf2.sum() > 1e-12 else wc_n
                s_f12 = wf_n @ mat
            else:
                s_f12 = s_c6.copy()

            s_fg6 = fine_gen_sc.get(ft_dream, np.full(len(sample_ids), np.nan))
            scores[sid] = {
                "Raw": s_raw,
                "Resid": s_res,
                "Hard": s_hard,
                "Prob_C6": s_c6,
                "Prob_F12": s_f12,
                "Generic": gen_sc[par],
                "Generic_CD4": gen_sc["Total_CD4_Generic"],
                "TregGeneric6": gen_sc["Treg_Generic6"],
                "FineGeneric6": s_fg6,
            }
        return scores

    cohorts = {
        "ALL_96": admix,
        "BM_60_TumorLike": [s for s in admix if s.startswith("BM")],
        "RM_36_Random": [s for s in admix if s.startswith("RM")],
        "CohortA_48": props[props["Cohort"] == "A"].index.tolist(),
        "CohortB_48": props[props["Cohort"] == "B"].index.tolist(),
    }
    scored = {cname: score_cohort(sids) for cname, sids in cohorts.items()}

    # TASK 2: PARENT-LINEAGE ABUNDANCE (n = 390 PRESENT NON-EPITHELIAL)

    print("\n" + "=" * 102)
    print("Parent abundance in physical mixtures")
    t2_rows = []
    present_non_epi = man[
        (man["named_parent"] != "epithelial") & (man["named_parent"] != "Neutrophil")
    ].copy()
    for cname, sids in cohorts.items():
        sc = scored[cname]
        for row in present_non_epi.itertuples():
            sid = row.sig_id
            par = row.named_parent
            y = props.loc[sids, par].to_numpy(dtype=float)
            rec = dict(
                cohort=cname,
                sig_id=sid,
                parent=par,
                grade=row.EchoAudit_Grade,
                is_dom=bool(row.is_dominated_frozen),
            )
            for m in ("Raw", "Resid", "Hard", "Prob_C6", "Prob_F12", "Generic"):
                rec[f"rho_{m}"] = safe_spearman(sc[sid][m], y)
            t2_rows.append(rec)
    df_t2 = pd.DataFrame(t2_rows)

    for cname in ["ALL_96", "BM_60_TumorLike", "RM_36_Random", "CohortA_48", "CohortB_48"]:
        sub = df_t2[df_t2["cohort"] == cname]
        print(f"\n--- {cname} (n={len(sub)}) ---")
        for glbl, pref in [
            ("Grade A", "GRADE_A"),
            ("Grade B", "GRADE_B"),
            ("Grade C", "GRADE_C"),
            ("Grade D", "GRADE_D"),
        ]:
            sg = sub[sub["grade"].str.startswith(pref)]
            print(
                f"  {glbl} (n={len(sg):3d}): Raw={sg.rho_Raw.median():+.3f} | Resid={sg.rho_Resid.median():+.3f} | Hard={sg.rho_Hard.median():+.3f} (n={sg.rho_Hard.notna().sum():3d}) | Prob_C6={sg.rho_Prob_C6.median():+.3f} | Generic={sg.rho_Generic.median():+.3f}"
            )
        dom = sub[sub["is_dom"]]
        cln = sub[~sub["is_dom"]]
        print(
            f"  ALL_390    : Raw={sub.rho_Raw.median():+.3f} | Resid={sub.rho_Resid.median():+.3f} | Hard={sub.rho_Hard.median():+.3f} (n={sub.rho_Hard.notna().sum():3d}) | Prob_C6={sub.rho_Prob_C6.median():+.3f} | Generic={sub.rho_Generic.median():+.3f}"
        )
        print(
            f"  DOM ({len(dom):3d})  : Raw={dom.rho_Raw.median():+.3f} | Resid={dom.rho_Resid.median():+.3f} | Hard={dom.rho_Hard.median():+.3f} (n={dom.rho_Hard.notna().sum():3d}) | Prob_C6={dom.rho_Prob_C6.median():+.3f} | Generic={dom.rho_Generic.median():+.3f}"
        )
        print(
            f"  CLN ({len(cln):3d})  : Raw={cln.rho_Raw.median():+.3f} | Resid={cln.rho_Resid.median():+.3f} | Hard={cln.rho_Hard.median():+.3f} (n={cln.rho_Hard.notna().sum():3d}) | Prob_C6={cln.rho_Prob_C6.median():+.3f} | Generic={cln.rho_Generic.median():+.3f}"
        )

    # TASK 3A: PURE INTRA-CD4 SUBSTATES (n = 31; CTRL exact TOTAL CD4 RNA!)

    print("\n" + "=" * 102)
    print("Subpopulations within CD4")
    cd4_ratio_map = {
        "Treg": "ratio_Treg_in_CD4",
        "Memory_CD4": "ratio_Mem_in_CD4",
        "Naive_CD4": "ratio_Naive_in_CD4",
    }
    t3a_rows = []
    for cname, sids in cohorts.items():
        sc = scored[cname]
        z_tot_cd4 = props.loc[sids, "Total_CD4"].to_numpy(dtype=float)
        for row in cd4_man.itertuples():
            sid = row.sig_id
            tgt = row.dream_intra_cd4_target
            y_rat = props.loc[sids, cd4_ratio_map[tgt]].to_numpy(dtype=float)
            rec = dict(
                cohort=cname,
                sig_id=sid,
                library=row.library,
                target=tgt,
                grade=row.EchoAudit_Grade,
                is_dom=bool(row.is_dominated_frozen),
            )
            for m in ("Raw", "Resid", "Hard", "Prob_C6", "Prob_F12", "Generic", "Generic_CD4"):
                rec[f"part_{m}"] = float(
                    partial_spearman_batch(sc[sid][m][None, :], y_rat[None, :], z_tot_cd4[None, :])[
                        0
                    ]
                )
            rec["part_TregGeneric6"] = (
                float(
                    partial_spearman_batch(
                        sc[sid]["TregGeneric6"][None, :], y_rat[None, :], z_tot_cd4[None, :]
                    )[0]
                )
                if tgt == "Treg"
                else float("nan")
            )
            t3a_rows.append(rec)
    df_t3a = pd.DataFrame(t3a_rows)

    for cname in ["ALL_96", "BM_60_TumorLike", "RM_36_Random", "CohortA_48", "CohortB_48"]:
        sub = df_t3a[df_t3a["cohort"] == cname]
        dom = sub[sub["is_dom"]]
        cln = sub[~sub["is_dom"]]
        print(
            f"\n--- {cname} | Partial Spearman vs Intra-CD4 Ratio | ctrl exact Total_CD4 (n={len(sub)}: dom={len(dom)}, cln={len(cln)}) ---"
        )
        for lbl, grp in [("ALL_31  ", sub), ("DOM_19  ", dom), ("CLEAN_12", cln)]:
            print(
                f"  {lbl}: Raw={grp.part_Raw.median():+.3f} | Resid={grp.part_Resid.median():+.3f} | Hard={grp.part_Hard.median():+.3f} (n={grp.part_Hard.notna().sum():2d})"
                f" | Prob_C6={grp.part_Prob_C6.median():+.3f} | Prob_F12={grp.part_Prob_F12.median():+.3f} | Gen_TNK={grp.part_Generic.median():+.3f} | Gen_CD4={grp.part_Generic_CD4.median():+.3f}"
            )
        if cname in ("ALL_96", "BM_60_TumorLike"):
            for tgt, g_t in sub.groupby("target"):
                print(
                    f"    [{tgt:10s} n={len(g_t):2d}]: Raw={g_t.part_Raw.median():+.3f} | Resid={g_t.part_Resid.median():+.3f} | Prob_C6={g_t.part_Prob_C6.median():+.3f} | Prob_F12={g_t.part_Prob_F12.median():+.3f} | Gen_CD4={g_t.part_Generic_CD4.median():+.3f}"
                )

    # TASK 3B: WITHIN-BROAD FINE SUBLINEAGES (n = 277; CTRL exact BROAD PARENT!)

    print("\n" + "=" * 102)
    print("Sublineage tracking conditional on parent abundance")
    f_ratio_map = {
        "CD8_T": ("T_NK", "ratio_CD8_in_TNK"),
        "CD4_T": ("T_NK", "ratio_CD4_in_TNK"),
        "NK": ("T_NK", "ratio_NK_in_TNK"),
        "Macrophage": ("myeloid", "ratio_Macro_in_Mye"),
        "Monocyte": ("myeloid", "ratio_Mono_in_Mye"),
        "DC": ("myeloid", "ratio_DC_in_Mye"),
        "Fibroblast": ("stroma", "ratio_Fibro_in_Str"),
        "Endothelial": ("stroma", "ratio_Endo_in_Str"),
    }
    fl_man = man[man["dream_fine_sublineage_target"].notna()].copy()
    t3b_rows = []
    for cname, sids in cohorts.items():
        sc = scored[cname]
        for row in fl_man.itertuples():
            sid = row.sig_id
            ft = row.dream_fine_sublineage_target
            bpar, rcol = f_ratio_map[ft]
            z_par = props.loc[sids, bpar].to_numpy(dtype=float)
            y_rat = props.loc[sids, rcol].to_numpy(dtype=float)
            rec = dict(
                cohort=cname,
                sig_id=sid,
                parent=bpar,
                fine_target=ft,
                grade=row.EchoAudit_Grade,
                is_dom=bool(row.is_dominated_frozen),
            )
            for m in ("Raw", "Resid", "Hard", "Prob_C6", "Prob_F12", "Generic", "FineGeneric6"):
                rec[f"part_{m}"] = float(
                    partial_spearman_batch(sc[sid][m][None, :], y_rat[None, :], z_par[None, :])[0]
                )
            t3b_rows.append(rec)
    df_t3b = pd.DataFrame(t3b_rows)

    for cname in ["ALL_96", "BM_60_TumorLike", "RM_36_Random", "CohortA_48", "CohortB_48"]:
        sub = df_t3b[df_t3b["cohort"] == cname]
        dom = sub[sub["is_dom"]]
        cln = sub[~sub["is_dom"]]
        comp = sub[sub["part_FineGeneric6"].notna()]
        print(
            f"\n--- {cname} | Partial Spearman vs Fine Ratio | ctrl exact Broad Parent (n={len(sub)}: dom={len(dom)}, cln={len(cln)}, FineGen6_comp={len(comp)}) ---"
        )
        for lbl, grp in [
            ("ALL_277  ", sub),
            ("COMP_274 ", comp),
            ("DOM_153  ", dom),
            ("CLEAN_124", cln),
        ]:
            print(
                f"  {lbl}: Raw={grp.part_Raw.median():+.3f} | Resid={grp.part_Resid.median():+.3f} | Hard={grp.part_Hard.median():+.3f} (n={grp.part_Hard.notna().sum():3d})"
                f" | Prob_C6={grp.part_Prob_C6.median():+.3f} | Prob_F12={grp.part_Prob_F12.median():+.3f} | Gen_Broad={grp.part_Generic.median():+.3f} | FineGen6={grp.part_FineGeneric6.median():+.3f}"
            )
        if cname in ("ALL_96", "BM_60_TumorLike"):
            for ft, gf in sub.groupby("fine_target"):
                print(
                    f"    [{ft:11s} n={len(gf):2d}]: Raw={gf.part_Raw.median():+.3f} | Prob_C6={gf.part_Prob_C6.median():+.3f} | Prob_F12={gf.part_Prob_F12.median():+.3f} | Gen_Broad={gf.part_Generic.median():+.3f} | FineGen6={gf.part_FineGeneric6.median():+.3f}"
                )

    # TASK 1: PHYSICAL 0.00% NEUTROPHIL LEAKAGE IN ALL 96 MIXTURES

    print("\n" + "=" * 102)
    print("Scores for omitted neutrophils")
    neut_man = man[man["named_parent"] == "Neutrophil"]
    for cname in ["ALL_96", "BM_60_TumorLike", "RM_36_Random"]:
        sc_c = scored[cname]
        sids = cohorts[cname]
        c_mye, c_epi, c_str, c_max = [], [], [], []
        for row in neut_man.itertuples():
            v = sc_c[row.sig_id]["Raw"]
            rm = safe_spearman(v, props.loc[sids, "myeloid"].to_numpy())
            re = safe_spearman(v, props.loc[sids, "epithelial"].to_numpy())
            rs = safe_spearman(v, props.loc[sids, "stroma"].to_numpy())
            c_mye.append(rm)
            c_epi.append(re)
            c_str.append(rs)
            c_max.append(max(rm, re, rs))
        print(
            f"  {cname:16s} (0.00% physical Neutrophils, n=52): med rho vs Myeloid={np.nanmedian(c_mye):+.3f} "
            f"| vs Epithelial={np.nanmedian(c_epi):+.3f} | vs Stroma={np.nanmedian(c_str):+.3f} "
            f"| max-contaminant>0.5: {sum(x > 0.5 for x in c_max)}/52"
        )

    # FAST VECTORIZED SAMPLE-LEVEL (B=1,000) & AVGLINK_J10 CLUSTER (B=2,000) BOOTSTRAPS

    print("\n" + "=" * 102)
    print("Uncertainty across mixtures and signatures")

    # Task 2 AvgLink_J10 cluster bootstrap (BM_60 & ALL_96)
    cl_t2 = cluster_avglink_j10(present_non_epi["sig_id"].tolist(), sig_genes)
    print(f"Task 2 AvgLink_J10 clusters (n=390 -> {len(np.unique(cl_t2))} clusters):")
    for cname in ["ALL_96", "BM_60_TumorLike"]:
        sub = df_t2[df_t2["cohort"] == cname].set_index("sig_id").loc[present_non_epi["sig_id"]]
        dom_m = sub["is_dom"].to_numpy(dtype=bool)
        for lbl, diff, mask in [
            (
                "ALL: Prob_C6 - Raw",
                (sub["rho_Prob_C6"] - sub["rho_Raw"]).to_numpy(),
                np.ones(len(sub), dtype=bool),
            ),
            ("DOM: Prob_C6 - Raw", (sub["rho_Prob_C6"] - sub["rho_Raw"]).to_numpy(), dom_m),
            ("DOM: Generic - Prob_C6", (sub["rho_Generic"] - sub["rho_Prob_C6"]).to_numpy(), dom_m),
            ("CLN: Prob_C6 - Raw", (sub["rho_Prob_C6"] - sub["rho_Raw"]).to_numpy(), ~dom_m),
        ]:
            obs, lo, hi, p = cluster_boot_p(diff[mask], cl_t2[mask], B=2000)
            print(
                f"  T2 {cname:15s} | {lbl:24s}: med_diff={obs:+.3f}, 95%CI [{lo:+.3f},{hi:+.3f}], P_J10={p:.4f}"
            )

    # Task 3A & 3B Sample-level (B=1,000) + AvgLink_J10 Cluster (B=2,000)
    rng = np.random.default_rng(42)

    def dual_boot_task3(cname, df_meta, df_res, ratio_lookup, ctrl_col_fn, label, B_samp=1000):
        sids = cohorts[cname]
        sc = scored[cname]
        sigs = df_meta["sig_id"].tolist()
        dom_m = df_meta["is_dominated_frozen"].to_numpy(dtype=bool)
        cln_m = ~dom_m
        n_s = len(sids)

        M_raw = np.array([sc[s]["Raw"] for s in sigs])
        M_res = np.array([sc[s]["Resid"] for s in sigs])
        M_c6 = np.array([sc[s]["Prob_C6"] for s in sigs])
        M_f12 = np.array([sc[s]["Prob_F12"] for s in sigs])
        M_gen = np.array([sc[s]["Generic_CD4" if "CD4" in label else "Generic"] for s in sigs])
        Y_rat = np.array(
            [props.loc[sids, ratio_lookup(r)].to_numpy(dtype=float) for r in df_meta.itertuples()]
        )
        Z_par = np.array(
            [props.loc[sids, ctrl_col_fn(r)].to_numpy(dtype=float) for r in df_meta.itertuples()]
        )

        def eval_idx(idx):
            pr = partial_spearman_matrix_fast(M_raw[:, idx], Y_rat[:, idx], Z_par[:, idx])
            pre = partial_spearman_matrix_fast(M_res[:, idx], Y_rat[:, idx], Z_par[:, idx])
            pc6 = partial_spearman_matrix_fast(M_c6[:, idx], Y_rat[:, idx], Z_par[:, idx])
            pf12 = partial_spearman_matrix_fast(M_f12[:, idx], Y_rat[:, idx], Z_par[:, idx])
            pg = partial_spearman_matrix_fast(M_gen[:, idx], Y_rat[:, idx], Z_par[:, idx])
            return (
                float(np.nanmedian(pc6[dom_m]) - np.nanmedian(pr[dom_m])),
                float(np.nanmedian(pf12[dom_m]) - np.nanmedian(pr[dom_m])),
                float(np.nanmedian(pf12[dom_m]) - np.nanmedian(pc6[dom_m])),
                float(np.nanmedian(pf12) - np.nanmedian(pc6)),
                float(np.nanmedian(pc6[cln_m]) - np.nanmedian(pr[cln_m])),
                float(np.nanmedian(pf12[cln_m]) - np.nanmedian(pr[cln_m])),
                float(np.nanmedian(pf12[cln_m]) - np.nanmedian(pg[cln_m])),
                float(np.nanmedian(pr[cln_m]) - np.nanmedian(pg[cln_m])),
                float(np.nanmedian(pf12) - np.nanmedian(pg)),
            )

        obs = eval_idx(np.arange(n_s))
        boots = np.empty((B_samp, 9), dtype=np.float64)
        for b in range(B_samp):
            boots[b] = eval_idx(rng.integers(0, n_s, size=n_s))

        # AvgLink_J10 cluster bootstrap on per-signature paired differences
        cl = cluster_avglink_j10(sigs, sig_genes)
        sub_r = df_res[df_res["cohort"] == cname].set_index("sig_id").loc[sigs]
        gen_col = "part_Generic_CD4" if "CD4" in label else "part_Generic"
        j10_specs = [
            ("DOM: Prob_C6 - Raw", (sub_r["part_Prob_C6"] - sub_r["part_Raw"]).to_numpy(), dom_m),
            ("DOM: Prob_F12 - Raw", (sub_r["part_Prob_F12"] - sub_r["part_Raw"]).to_numpy(), dom_m),
            (
                "DOM: Prob_F12 - Prob_C6",
                (sub_r["part_Prob_F12"] - sub_r["part_Prob_C6"]).to_numpy(),
                dom_m,
            ),
            (
                "ALL: Prob_F12 - Prob_C6",
                (sub_r["part_Prob_F12"] - sub_r["part_Prob_C6"]).to_numpy(),
                np.ones(len(sigs), dtype=bool),
            ),
            ("CLN: Prob_C6 - Raw", (sub_r["part_Prob_C6"] - sub_r["part_Raw"]).to_numpy(), cln_m),
            ("CLN: Prob_F12 - Raw", (sub_r["part_Prob_F12"] - sub_r["part_Raw"]).to_numpy(), cln_m),
            (
                "CLN: Prob_F12 - Generic",
                (sub_r["part_Prob_F12"] - sub_r[gen_col]).to_numpy(),
                cln_m,
            ),
            ("CLN: Raw - Generic", (sub_r["part_Raw"] - sub_r[gen_col]).to_numpy(), cln_m),
            (
                "ALL: Prob_F12 - Generic",
                (sub_r["part_Prob_F12"] - sub_r[gen_col]).to_numpy(),
                np.ones(len(sigs), dtype=bool),
            ),
        ]
        print(
            f"\n  [{label}] ({len(sigs)} sigs -> {len(np.unique(cl))} AvgLink_J10 clusters, n_samples={n_s}):"
        )
        for ci, (cn, dvec, msk) in enumerate(j10_specs):
            v = boots[:, ci]
            v = v[np.isfinite(v)]
            lo, hi = np.percentile(v, [2.5, 97.5])
            p_s = min(
                1.0,
                2.0 * min((np.sum(v <= 0) + 1) / (len(v) + 1), (np.sum(v >= 0) + 1) / (len(v) + 1)),
            )
            obs_j, lo_j, hi_j, p_j = cluster_boot_p(dvec[msk], cl[msk], B=2000)
            print(
                f"    {cn:24s} | SampBoot dMed={obs[ci]:+.3f} [{lo:+.3f},{hi:+.3f}] P_samp={p_s:.4f} | J10 dPaired={obs_j:+.3f} P_J10={p_j:.4f}"
            )

    dual_boot_task3(
        "ALL_96",
        cd4_man,
        df_t3a,
        lambda r: cd4_ratio_map[r.dream_intra_cd4_target],
        lambda r: "Total_CD4",
        "T3A_IntraCD4_ALL96",
        B_samp=1000,
    )
    dual_boot_task3(
        "BM_60_TumorLike",
        cd4_man,
        df_t3a,
        lambda r: cd4_ratio_map[r.dream_intra_cd4_target],
        lambda r: "Total_CD4",
        "T3A_IntraCD4_BM60",
        B_samp=1000,
    )
    dual_boot_task3(
        "ALL_96",
        fl_man,
        df_t3b,
        lambda r: f_ratio_map[r.dream_fine_sublineage_target][1],
        lambda r: f_ratio_map[r.dream_fine_sublineage_target][0],
        "T3B_FineSub_ALL96",
        B_samp=1000,
    )
    dual_boot_task3(
        "BM_60_TumorLike",
        fl_man,
        df_t3b,
        lambda r: f_ratio_map[r.dream_fine_sublineage_target][1],
        lambda r: f_ratio_map[r.dream_fine_sublineage_target][0],
        "T3B_FineSub_BM60",
        B_samp=1000,
    )

    df_t2.to_csv(OUT_DIR / "dream_task2_parent_abundance_390sigs.tsv", sep="\t", index=False)
    df_t3a.to_csv(OUT_DIR / "dream_task3a_intra_cd4_substates_31sigs.tsv", sep="\t", index=False)
    df_t3b.to_csv(OUT_DIR / "dream_task3b_fine_sublineages_277sigs.tsv", sep="\t", index=False)
    df_pur.to_csv(OUT_DIR / "dream_purified_intra_cd4_sanity.tsv", sep="\t", index=False)
    print(f"\nCompleted full pre-registered DREAM GSE199324 validation in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
