"""Decompose between-tumor variation and test three reference compositions."""

from __future__ import annotations

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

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

from echoaudit.metrics import exact_shapley_shares
from pan_atlas_46tumors_audit import load_46_tumors

T_NM = (
    (ROOT / "manuscript_NM" / "tables")
    if (ROOT / "manuscript_NM" / "tables").exists()
    else (ROOT / "manuscript" / "tables")
)
OUT_DIR = ROOT / "results" / "v11_nm2_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LIN6 = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
L6_IDX = {k: i for i, k in enumerate(LIN6)}


def zscore_cols(mat: np.ndarray, groups: np.ndarray | None = None) -> np.ndarray:
    """Column-wise z-score across samples (optionally within each cancer group)."""
    out = np.zeros_like(mat, dtype=np.float64)
    if groups is None:
        mu = np.mean(mat, axis=0, keepdims=True)
        sd = np.std(mat, axis=0, ddof=1, keepdims=True)
        out = np.where(sd > 1e-12, (mat - mu) / sd, 0.0)
    else:
        for g in np.unique(groups):
            m = groups == g
            sub = mat[m]
            mu = np.mean(sub, axis=0, keepdims=True)
            sd = np.std(sub, axis=0, ddof=1, keepdims=True)
            out[m] = np.where(sd > 1e-12, (sub - mu) / sd, 0.0)
    return out


def ols_r2(y: np.ndarray, X: np.ndarray) -> float:
    """Exact OLS R^2 of y on columns of X (plus intercept)."""
    y = np.asarray(y, dtype=np.float64)
    yv = np.var(y)
    if yv < 1e-14:
        return 0.0
    if X.ndim == 1:
        X = X[:, None]
    # Drop near-constant columns
    keep = np.std(X, axis=0) > 1e-12
    if not np.any(keep):
        return 0.0
    A = np.column_stack([np.ones(len(y)), X[:, keep]])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return float(np.clip(1.0 - ss_res / max(ss_tot, 1e-14), 0.0, 1.0))


def lmg_2way(
    y: np.ndarray, x1: np.ndarray, x2: np.ndarray
) -> tuple[float, float, float, float, float]:
    """Exact 2-predictor LMG/Shapley R^2 decomposition."""
    r1 = ols_r2(y, x1)
    r2 = ols_r2(y, x2)
    r12 = ols_r2(y, np.column_stack([x1, x2]))
    s1 = 0.5 * (r1 + max(0.0, r12 - r2))
    s2 = 0.5 * (r2 + max(0.0, r12 - r1))
    tot = s1 + s2
    sh1 = s1 / tot if tot > 1e-12 else np.nan
    sh2 = s2 / tot if tot > 1e-12 else np.nan
    return r1, r2, r12, sh1, sh2


def lmg_3way(
    y: np.ndarray, x1: np.ndarray, x2: np.ndarray, x3: np.ndarray
) -> tuple[float, float, float, float]:
    """Exact 3-predictor LMG/Shapley R^2 shares (f_p, mu_p, nonpar)."""
    xs = [x1, x2, x3]
    r2_cache = {0: 0.0}
    for mask in range(1, 8):
        cols = [xs[i] for i in range(3) if (mask >> i) & 1]
        r2_cache[mask] = ols_r2(y, np.column_stack(cols))
    fact = [1, 1, 2, 6]
    sh = np.zeros(3, dtype=np.float64)
    for i in range(3):
        bit = 1 << i
        for mask in range(8):
            if mask & bit:
                continue
            k = mask.bit_count()
            w = (fact[k] * fact[2 - k]) / 6.0
            sh[i] += w * max(0.0, r2_cache[mask | bit] - r2_cache[mask])
    tot = sh.sum()
    if tot <= 1e-12:
        return np.nan, np.nan, np.nan, r2_cache[7]
    return float(sh[0] / tot), float(sh[1] / tot), float(sh[2] / tot), float(r2_cache[7])


def load_100_tumors():
    """Return harmonized (genes, mat6_46, cancers_46, mat6_100, cancers_100) with exact 6-compartment counts/CPMs."""
    samples46 = load_46_tumors()
    keys46 = sorted(samples46.keys())
    common46 = sorted(set.intersection(*(set(v[0]) for v in samples46.values())))

    u54 = np.load(ROOT / "temp" / "data" / "scrna_unseen" / "unseen54_cache.npz", allow_pickle=True)
    u_genes = [str(g) for g in u54["genes"]]
    u_keys = [str(k) for k in u54["keys6"]]
    u_mat6 = u54["mat6"].astype(np.float64)  # (54, 6, G_u)

    common100 = sorted(set(common46) & set(u_genes))
    u_g2i = {g: i for i, g in enumerate(u_genes)}
    u_idx = np.array([u_g2i[g] for g in common100], dtype=int)

    # Extract 46 tumors on common46 (for exact parity with S6/S6h) AND on common100
    m46_full = np.zeros((len(keys46), 6, len(common46)), dtype=np.float64)
    c46 = np.array([k[0] for k in keys46])
    idx46_c = pd.Index(common46)
    for ti, k in enumerate(keys46):
        gi_s, mat, _ = samples46[k]
        m46_full[ti] = mat[:6, gi_s.get_indexer(idx46_c)].astype(np.float64)

    c46_g2i = {g: i for i, g in enumerate(common46)}
    idx46_100 = np.array([c46_g2i[g] for g in common100], dtype=int)
    m46_100 = m46_full[:, :, idx46_100]
    m54_100 = u_mat6[:, :, u_idx]
    c54 = np.array([k.split("|")[0].split("::")[0].split("_")[0] for k in u_keys])

    m100 = np.concatenate([m46_100, m54_100], axis=0)
    c100 = np.concatenate([c46, c54], axis=0)
    return common46, m46_full, c46, common100, m100, c100


def run_variance_decomposition(genes, mat6_counts, cancers, strict, sig2g, label):
    """Exact cross-sample variance attribution across tumors."""
    g2i = {g: i for i, g in enumerate(genes)}
    n_t = mat6_counts.shape[0]
    # Exact bulk CPM = total counts across 6 compartments normalized to 1e6
    bulk_tot = mat6_counts.sum(axis=1)  # (n_t, G)
    lib_tot = np.maximum(bulk_tot.sum(axis=1, keepdims=True), 1.0)
    bulk_cpm = bulk_tot / lib_tot * 1e6  # (n_t, G)
    # Compartment contributions in bulk-CPM units: sum_k contrib_cpm[t, k, g] == bulk_cpm[t, g] EXACTLY
    contrib_cpm = mat6_counts / lib_tot[:, None, :] * 1e6  # (n_t, 6, G)
    # Compartment transcript fraction f[t, k] and within-compartment CPM mu[t, k, g]
    comp_libs = mat6_counts.sum(axis=2)  # (n_t, 6)
    f_tk = comp_libs / np.maximum(comp_libs.sum(axis=1, keepdims=True), 1.0)
    mu_cpm = np.where(
        comp_libs[:, :, None] > 0, mat6_counts / np.maximum(comp_libs[:, :, None], 1.0) * 1e6, 0.0
    )

    # Precompute log2(CPM+1) and pooled/within-cancer z-scores for bulk
    log_bulk = np.log2(bulk_cpm + 1.0)
    z_bulk_pool = zscore_cols(log_bulk, None)
    z_bulk_wc = zscore_cols(log_bulk, cancers)

    # Precompute per-lineage ablated (non-parent only) and parent-only log2(CPM+1) z-scores
    z_par_pool, z_non_pool = {}, {}
    z_par_wc, z_non_wc = {}, {}
    z_mu_pool, z_mu_wc = {}, {}
    for k in range(6):
        par_c = contrib_cpm[:, k, :]
        non_c = bulk_cpm - par_c
        # Also re-normalized non-parent bulk CPM (exact lineage-ablated bulk!)
        non_renorm = non_c / np.maximum(non_c.sum(axis=1, keepdims=True), 1.0) * 1e6
        z_par_pool[k] = zscore_cols(np.log2(par_c + 1.0), None)
        z_non_pool[k] = zscore_cols(np.log2(non_renorm + 1.0), None)
        z_par_wc[k] = zscore_cols(np.log2(par_c + 1.0), cancers)
        z_non_wc[k] = zscore_cols(np.log2(non_renorm + 1.0), cancers)
        z_mu_pool[k] = zscore_cols(np.log2(mu_cpm[:, k, :] + 1.0), None)
        z_mu_wc[k] = zscore_cols(np.log2(mu_cpm[:, k, :] + 1.0), cancers)

    # Within-cancer centered f_tk
    f_wc = zscore_cols(f_tk, cancers)
    f_pool = zscore_cols(f_tk, None)

    rows = []
    for _, r in strict.iterrows():
        sid = r["sig_id"]
        par = str(r["named_parent"])
        if par not in L6_IDX:
            continue
        pk = L6_IDX[par]
        ix = [g2i[g] for g in sig2g.get(sid, []) if g in g2i]
        if len(ix) < 2:
            continue
        ix = np.array(sorted(set(ix)), dtype=int)

        # Pooled standardized bulk score vs parent-only / non-parent-only / within-parent expression
        sb_p = z_bulk_pool[:, ix].mean(axis=1)
        sp_p = z_par_pool[pk][:, ix].mean(axis=1)
        sn_p = z_non_pool[pk][:, ix].mean(axis=1)
        sm_p = z_mu_pool[pk][:, ix].mean(axis=1)
        fp_p = f_pool[:, pk]

        r2_par_p, r2_non_p, r2_tot_p, sh_par_p, sh_non_p = lmg_2way(sb_p, sp_p, sn_p)
        v_fp_p, v_mu_p, v_non_p, r2_3_p = lmg_3way(sb_p, fp_p, sm_p, sn_p)
        rho_par_p = (
            float(spearmanr(sb_p, sp_p).statistic)
            if np.std(sb_p) > 1e-12 and np.std(sp_p) > 1e-12
            else np.nan
        )
        rho_non_p = (
            float(spearmanr(sb_p, sn_p).statistic)
            if np.std(sb_p) > 1e-12 and np.std(sn_p) > 1e-12
            else np.nan
        )
        rho_fp_p = (
            float(spearmanr(sb_p, f_tk[:, pk]).statistic)
            if np.std(sb_p) > 1e-12 and np.std(f_tk[:, pk]) > 1e-12
            else np.nan
        )

        # Within-cancer standardized bulk score (eliminates cross-cancer-type confounding!)
        sb_w = z_bulk_wc[:, ix].mean(axis=1)
        sp_w = z_par_wc[pk][:, ix].mean(axis=1)
        sn_w = z_non_wc[pk][:, ix].mean(axis=1)
        sm_w = z_mu_wc[pk][:, ix].mean(axis=1)
        fp_w = f_wc[:, pk]

        r2_par_w, r2_non_w, r2_tot_w, sh_par_w, sh_non_w = lmg_2way(sb_w, sp_w, sn_w)
        v_fp_w, v_mu_w, v_non_w, r2_3_w = lmg_3way(sb_w, fp_w, sm_w, sn_w)
        rho_par_w = (
            float(spearmanr(sb_w, sp_w).statistic)
            if np.std(sb_w) > 1e-12 and np.std(sp_w) > 1e-12
            else np.nan
        )
        rho_non_w = (
            float(spearmanr(sb_w, sn_w).statistic)
            if np.std(sb_w) > 1e-12 and np.std(sn_w) > 1e-12
            else np.nan
        )
        rho_fp_w = (
            float(spearmanr(sb_w, fp_w).statistic)
            if np.std(sb_w) > 1e-12 and np.std(fp_w) > 1e-12
            else np.nan
        )

        # Exact linear bulk-CPM variance attribution (C_tot = C_par + C_nonpar)
        c_par = contrib_cpm[:, pk, :][:, ix].mean(axis=1)
        c_non = (bulk_cpm[:, ix] - contrib_cpm[:, pk, :][:, ix]).mean(axis=1)
        c_tot = c_par + c_non
        v_tot = float(np.var(c_tot, ddof=1))
        # Exact covariance decomposition: Var(C_tot) = Cov(C_tot, C_par) + Cov(C_tot, C_non)
        lin_sh_par = float(np.cov(c_tot, c_par, ddof=1)[0, 1] / v_tot) if v_tot > 1e-14 else np.nan
        lin_sh_non = float(np.cov(c_tot, c_non, ddof=1)[0, 1] / v_tot) if v_tot > 1e-14 else np.nan

        orig_fail = str(r["EchoAudit_Grade"]).startswith(("GRADE_C", "GRADE_D"))
        rows.append(
            {
                "cohort": label,
                "sig_id": sid,
                "library": r["library"],
                "named_parent": par,
                "EchoAudit_Grade": r["EchoAudit_Grade"],
                "mean_Shapley_fail": orig_fail,
                "n_genes": len(ix),
                "pooled_R2_par": r2_par_p,
                "pooled_R2_nonpar": r2_non_p,
                "pooled_R2_joint": r2_tot_p,
                "pooled_VarShare_par": sh_par_p,
                "pooled_VarShare_nonpar": sh_non_p,
                "pooled_Var_fail": bool(sh_non_p > sh_par_p) if np.isfinite(sh_non_p) else False,
                "pooled_3way_fp": v_fp_p,
                "pooled_3way_mu": v_mu_p,
                "pooled_3way_nonpar": v_non_p,
                "pooled_rho_par": rho_par_p,
                "pooled_rho_nonpar": rho_non_p,
                "pooled_rho_fp": rho_fp_p,
                "withinCancer_R2_par": r2_par_w,
                "withinCancer_R2_nonpar": r2_non_w,
                "withinCancer_R2_joint": r2_tot_w,
                "withinCancer_VarShare_par": sh_par_w,
                "withinCancer_VarShare_nonpar": sh_non_w,
                "withinCancer_Var_fail": bool(sh_non_w > sh_par_w)
                if np.isfinite(sh_non_w)
                else False,
                "withinCancer_3way_fp": v_fp_w,
                "withinCancer_3way_mu": v_mu_w,
                "withinCancer_3way_nonpar": v_non_w,
                "withinCancer_rho_par": rho_par_w,
                "withinCancer_rho_nonpar": rho_non_w,
                "withinCancer_rho_fp": rho_fp_w,
                "linear_CovShare_par": lin_sh_par,
                "linear_CovShare_nonpar": lin_sh_non,
                "linear_Var_fail": bool(lin_sh_non > lin_sh_par)
                if np.isfinite(lin_sh_non)
                else False,
            }
        )
    return pd.DataFrame(rows)


def run_intact_prior_shapley(genes46, m46_full, strict, sig2g):
    """Part B (M3): Exact canonical 64-coalition Shapley under empirical + 3 intact-tissue priors."""
    g2i = {g: i for i, g in enumerate(genes46)}
    n_t = m46_full.shape[0]
    comp_libs = m46_full.sum(axis=2)  # (n_t, 6)
    tot_libs = comp_libs.sum(axis=1)  # (n_t,)
    cpm6 = np.where(
        comp_libs[:, :, None] > 0, m46_full / np.maximum(comp_libs[:, :, None], 1.0) * 1e6, 0.0
    )

    scenarios = {
        "Empirical_scRNA_46t": None,
        "Intact_Moderate_Str15_Neu1": np.array([0.01, 0.12, 0.55, 0.12, 0.05, 0.15]),
        "Intact_StromaRich_Str25_Neu3": np.array([0.03, 0.12, 0.45, 0.10, 0.05, 0.25]),
        "Intact_HighImmune_Str20_Neu5": np.array([0.05, 0.15, 0.40, 0.15, 0.05, 0.20]),
    }

    # Build signature gene index arrays
    sig_ids = list(strict["sig_id"])
    par_idxs = np.array([L6_IDX[p] for p in strict["named_parent"]], dtype=int)
    ix_list = []
    for sid in sig_ids:
        ix = sorted(set(g2i[g] for g in sig2g.get(sid, []) if g in g2i))
        ix_list.append(
            np.array(ix, dtype=np.int64) if len(ix) >= 2 else np.array([], dtype=np.int64)
        )

    res_fail = {}
    res_med_par = {}
    for sc_name, f_vec in scenarios.items():
        sh_arr = np.full((n_t, len(sig_ids), 6), np.nan, dtype=np.float64)
        for ti in range(n_t):
            if f_vec is None:
                mat = m46_full[ti]
            else:
                # Re-weight each compartment's total UMI mass to intact prior while preserving per-compartment CPM
                # Zero out compartments with 0 cells in this tumor to avoid fake zeros? No, if a tumor has 0 cells in k,
                # its cpm6[ti, k] is 0 anyway; scale active compartments cleanly so total UMI = tot_libs[ti]
                mat = (f_vec[:, None] * tot_libs[ti]) * (cpm6[ti] / 1e6)
            for si, ix in enumerate(ix_list):
                if len(ix) >= 2 and mat[:, ix].sum() > 0:
                    sh_arr[ti, si] = exact_shapley_shares(mat, ix)
        med = np.nanmedian(sh_arr, axis=0)  # (n_s, 6)
        top = np.nanargmax(med, axis=1)
        valid = np.array([len(ix) >= 2 for ix in ix_list])
        fail = (top != par_idxs) & valid
        res_fail[sc_name] = fail
        res_med_par[sc_name] = med[np.arange(len(sig_ids)), par_idxs]

    emp_fail = res_fail["Empirical_scRNA_46t"]
    valid = np.array([len(ix) >= 2 for ix in ix_list])
    sum_rows = []
    for sc_name in scenarios:
        fl = res_fail[sc_name]
        agree = float(np.mean(fl[valid] == emp_fail[valid])) * 100.0
        n_changed = int(np.sum(fl[valid] != emp_fail[valid]))
        n_flip_pass = int(np.sum(emp_fail[valid] & (~fl[valid])))
        n_flip_fail = int(np.sum((~emp_fail[valid]) & fl[valid]))
        row = {
            "Scenario": sc_name,
            "N_eval": int(valid.sum()),
            "Shapley_Fail_n": int(fl[valid].sum()),
            "Shapley_Fail_pct": round(100.0 * fl[valid].sum() / valid.sum(), 2),
            "Agreement_vs_Empirical_pct": round(agree, 2),
            "Total_Flipped": n_changed,
            "Fail_to_Pass": n_flip_pass,
            "Pass_to_Fail": n_flip_fail,
        }
        for li, ln in enumerate(LIN6):
            m_l = valid & (par_idxs == li)
            if m_l.any():
                row[f"{ln}_fail_pct"] = round(100.0 * fl[m_l].sum() / m_l.sum(), 1)
        sum_rows.append(row)
    return pd.DataFrame(sum_rows)


def main():
    t0 = time.time()
    s6 = pd.read_table(
        T_NM / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv"
    )
    s2b = pd.read_table(T_NM / "Supplementary_Table_S2b_Master_Catalog_522_Signatures_Genes.tsv")
    strict = s6[s6["strict_cell_type"].astype(bool)].copy().reset_index(drop=True)
    sig2g = s2b.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()

    genes46, m46_full, c46, genes100, m100, c100 = load_100_tumors()
    print(
        f"Loaded 46 tumors (G={len(genes46)}) and 100 tumors (G={len(genes100)}, cancers={dict(zip(*np.unique(c100, return_counts=True)))})"
    )

    print("\nBetween-sample variance decomposition")
    df46 = run_variance_decomposition(
        genes46, m46_full, c46, strict, sig2g, "Discovery_46t_4Cancers"
    )
    df100 = run_variance_decomposition(
        genes100, m100, c100, strict, sig2g, "PanCancer_100t_7Cancers"
    )
    df_all = pd.concat([df46, df100], ignore_index=True)
    df_all.to_csv(OUT_DIR / "M1_cross_sample_variance_decomposition.tsv", sep="\t", index=False)

    for lbl, df in [("46 Discovery (4 cancers)", df46), ("100 Pan-Cancer (7 cancers)", df100)]:
        print(f"\n--- {lbl} (n={len(df)} strict signatures) ---")
        mf = df["mean_Shapley_fail"]
        vp = df["pooled_Var_fail"]
        vw = df["withinCancer_Var_fail"]
        vl = df["linear_Var_fail"]
        print(f"  Mean Shapley fail:         {mf.sum()}/{len(df)} ({100 * mf.mean():.1f}%)")
        print(
            f"  Pooled z-score Var fail:   {vp.sum()}/{len(df)} ({100 * vp.mean():.1f}%) | agreement vs Mean: {100 * (vp == mf).mean():.1f}%"
        )
        print(
            f"  Within-cancer z Var fail:  {vw.sum()}/{len(df)} ({100 * vw.mean():.1f}%) | agreement vs Mean: {100 * (vw == mf).mean():.1f}%"
        )
        print(
            f"  Linear CPM Cov-Var fail:   {vl.sum()}/{len(df)} ({100 * vl.mean():.1f}%) | agreement vs Mean: {100 * (vl == mf).mean():.1f}%"
        )
        print(
            f"  By EchoAudit Grade (Within-cancer VarShare_nonpar | pooled VarShare_nonpar | 3-way fp/mu/nonpar | within-cancer Var fail%):"
        )
        for g in [
            "GRADE_A_BULK_READY",
            "GRADE_B_CAUTION_CONDITIONED",
            "GRADE_C_CROSS_LINEAGE_DOMINATED",
            "GRADE_C_CANCER_AUTONOMOUS_LEAK",
            "GRADE_D_SCNA_DOSAGE_ARTIFACT",
        ]:
            sub = df[df["EchoAudit_Grade"] == g]
            if len(sub) == 0:
                continue
            print(
                f"    {g:34s} (n={len(sub):3d}): wc_VarNon={sub['withinCancer_VarShare_nonpar'].median() * 100:5.1f}% | "
                f"pool_VarNon={sub['pooled_VarShare_nonpar'].median() * 100:5.1f}% | "
                f"3way(fp/mu/non)={sub['withinCancer_3way_fp'].median() * 100:4.1f}/{sub['withinCancer_3way_mu'].median() * 100:4.1f}/{sub['withinCancer_3way_nonpar'].median() * 100:4.1f}% | "
                f"wc_VarFail={100 * sub['withinCancer_Var_fail'].mean():5.1f}% | "
                f"wc_rho(par/non)={sub['withinCancer_rho_par'].median():+.2f}/{sub['withinCancer_rho_nonpar'].median():+.2f}"
            )
        # Negative-selected vs unscreened check
        neg_libs = {
            "Bagaev2021_MFP",
            "Danaher2017_TIL",
            "Rooney2015_Immune",
            "Kotlov2021_LymphomaMap",
            "Salcher2022_NSCLC",
            "Kieffer2020_CAF",
        }
        # Check exact library names
        print("  Library breakdown (Within-cancer VarFail% vs Mean Shapley Fail%):")
        for lib, gdf in df.groupby("library"):
            print(
                f"    {lib:35s} (n={len(gdf):2d}): MeanFail={100 * gdf['mean_Shapley_fail'].mean():5.1f}% | wcVarFail={100 * gdf['withinCancer_Var_fail'].mean():5.1f}% | poolVarFail={100 * gdf['pooled_Var_fail'].mean():5.1f}%"
            )

    print("\nAttribution under alternative tissue compositions")
    df_intact = run_intact_prior_shapley(genes46, m46_full, strict, sig2g)
    df_intact.to_csv(OUT_DIR / "M3_intact_prior_exact_shapley.tsv", sep="\t", index=False)
    print(df_intact.to_string(index=False))
    print(f"\nElapsed {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
