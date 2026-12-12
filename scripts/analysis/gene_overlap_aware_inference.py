"""Resample clusters of signatures defined by gene overlap.

These intervals describe variation across sets of genes. They do not
measure variation across donors."""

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
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from scipy.stats import rankdata, spearmanr


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT, TABLES

OUT_RES = ROOT / "results" / "v6_final"
OUT_RES.mkdir(parents=True, exist_ok=True)

B_BOOT = 2000
SEED = 42

BULK_LIBS = {
    "Bagaev_29_Fges",
    "Bindea_2013_26",
    "Charoentong_2017_28",
    "Clinical_ICB_IOBR",
    "Danaher_2017_14",
    "EcoTyper_69_States",
    "EcoTyper_Lymphoma_44",
    "EcoTyper_Sarcoma_23",
    "Kotlov_LymphomaMap_27",
    "Published_Clinical_Benchmarks",
    "Rooney_2015",
    "xCell_2017_64",
}


def build_overlap_structures(sids, sig2g, meta_df):
    """Build exact pairwise Jaccard matrix, average-linkage J>=0.10 clusters,
    connected components at J>=0.10 and J>=0.20, library_group x named_parent blocks,
    sparse gene incidence / Ochiai matrices, and greedy J<0.05 disjoint subset.
    """
    n = len(sids)
    gsets = [set(sig2g.get(s, [])) for s in sids]
    all_u_genes = sorted(set().union(*gsets))
    g2i = {g: i for i, g in enumerate(all_u_genes)}
    G = len(all_u_genes)

    rows_i, cols_i = [], []
    sizes = np.zeros(n, dtype=np.float64)
    for i, gs in enumerate(gsets):
        sizes[i] = max(len(gs), 1)
        for g in gs:
            rows_i.append(i)
            cols_i.append(g2i[g])
    M = csr_matrix((np.ones(len(rows_i), dtype=np.float64), (rows_i, cols_i)), shape=(n, G))
    inter = (M @ M.T).toarray()
    union = sizes[:, None] + sizes[None, :] - inter
    jac = np.divide(inter, np.maximum(union, 1.0))
    np.fill_diagonal(jac, 1.0)

    # Average-linkage hierarchical clustering at mean Jaccard >= 0.10 (dist <= 0.90)
    dmat = np.clip(1.0 - jac, 0.0, 1.0)
    np.fill_diagonal(dmat, 0.0)
    Z_avg = linkage(squareform(dmat, checks=False), method="average")
    labels_avg10 = fcluster(Z_avg, t=0.90, criterion="distance")
    n_avg10 = int(len(np.unique(labels_avg10)))

    n_c10, labels_j10 = connected_components(csr_matrix(jac >= 0.10), directed=False)
    n_c20, labels_j20 = connected_components(csr_matrix(jac >= 0.20), directed=False)

    lib_par = [f"{meta_df.loc[s, 'library_group']}__{meta_df.loc[s, 'named_parent']}" for s in sids]
    _, labels_lp = np.unique(lib_par, return_inverse=True)

    # Greedy maximum quasi-independent subset (pairwise Jaccard < 0.05)
    deg05 = (jac >= 0.05).sum(axis=1) - 1
    order = np.argsort(deg05)
    indep_idx = []
    for idx in order:
        if all(jac[idx, j] < 0.05 for j in indep_idx):
            indep_idx.append(int(idx))
    indep_sids = {sids[i] for i in indep_idx}

    A = M.multiply(1.0 / np.sqrt(sizes)[:, None]).tocsr()

    return dict(
        sids=sids,
        sid2i={s: i for i, s in enumerate(sids)},
        jac=jac,
        labels_avg10=labels_avg10,
        n_avg10=n_avg10,
        labels_j10=labels_j10,
        n_c10=int(n_c10),
        labels_j20=labels_j20,
        n_c20=int(n_c20),
        labels_lp=labels_lp,
        n_lp=int(labels_lp.max() + 1),
        M_bin=M,
        A_ochiai=A,
        G_univ=G,
        indep_sids=indep_sids,
    )


def weighted_median(vals, weights):
    v = np.asarray(vals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if ok.sum() == 0:
        return np.nan
    v, w = v[ok], w[ok]
    idx = np.argsort(v)
    v, w = v[idx], w[idx]
    cw = np.cumsum(w)
    pos = int(np.searchsorted(cw, 0.5 * cw[-1]))
    return float(v[min(pos, len(v) - 1)])


def boot_ci_and_p(point_est, boot_vals, null_val=0.0):
    bv = np.asarray(boot_vals, dtype=np.float64)
    bv = bv[np.isfinite(bv)]
    if len(bv) < 50:
        return np.nan, np.nan, np.nan, np.nan
    lo, hi = np.percentile(bv, [2.5, 97.5])
    se = float(np.std(bv, ddof=1))
    p_gt = (np.sum(bv <= null_val) + 1.0) / (len(bv) + 1.0)
    p_lt = (np.sum(bv >= null_val) + 1.0) / (len(bv) + 1.0)
    p_emp = min(1.0, 2.0 * min(p_gt, p_lt))
    return float(lo), float(hi), se, float(p_emp)


def eval_scalar_contrast(df_sig, val_col, group_fn, stat_kind, ov, rng_seed=SEED, null_val=None):
    sub = df_sig.dropna(subset=[val_col]).copy()
    sids = sub["sig_id"].tolist()
    vals = sub[val_col].to_numpy(dtype=np.float64)
    grp = np.array([group_fn(r) for _, r in sub.iterrows()])
    idx_global = np.array([ov["sid2i"][s] for s in sids], dtype=np.int64)

    def _compute(v, g, w=None):
        if stat_kind == "diff_median":
            m1, m2 = (g == "G1"), (g == "G2")
            if m1.sum() == 0 or m2.sum() == 0:
                return np.nan
            if w is None:
                return float(np.median(v[m1]) - np.median(v[m2]))
            return weighted_median(v[m1], w[m1]) - weighted_median(v[m2], w[m2])
        elif stat_kind == "diff_mean":
            m1, m2 = (g == "G1"), (g == "G2")
            if m1.sum() == 0 or m2.sum() == 0:
                return np.nan
            if w is None:
                return float(np.mean(v[m1]) - np.mean(v[m2]))
            w1, w2 = w[m1], w[m2]
            if w1.sum() <= 0 or w2.sum() <= 0:
                return np.nan
            return float(np.dot(w1, v[m1]) / w1.sum() - np.dot(w2, v[m2]) / w2.sum())
        elif stat_kind == "single_mean":
            if w is None:
                return float(np.mean(v))
            return float(np.dot(w, v) / w.sum()) if w.sum() > 0 else np.nan
        raise ValueError(f"Unknown stat_kind: {stat_kind}")

    pt = _compute(vals, grp)
    out = dict(point_est=pt, n_sigs=len(sub))
    if stat_kind in ("diff_median", "diff_mean"):
        out["n_G1"] = int((grp == "G1").sum())
        out["n_G2"] = int((grp == "G2").sum())
        out["est_G1"] = float(
            np.median(vals[grp == "G1"])
            if stat_kind == "diff_median"
            else np.mean(vals[grp == "G1"])
        )
        out["est_G2"] = float(
            np.median(vals[grp == "G2"])
            if stat_kind == "diff_median"
            else np.mean(vals[grp == "G2"])
        )
    else:
        out["n_G1"] = len(sub)
        out["n_G2"] = 0
        out["est_G1"] = pt
        out["est_G2"] = np.nan

    ind_m = np.array([s in ov["indep_sids"] for s in sids], dtype=bool)
    out["disjoint_J05_n"] = int(ind_m.sum())
    out["disjoint_J05_est"] = _compute(vals[ind_m], grp[ind_m]) if ind_m.sum() >= 5 else np.nan

    def _run_block_boot(cluster_ids, seed_off):
        rng = np.random.default_rng(rng_seed + seed_off)
        uniq_c = np.unique(cluster_ids)
        c_to_pos = [np.flatnonzero(cluster_ids == c) for c in uniq_c]
        K = len(uniq_c)
        bvals = np.empty(B_BOOT, dtype=np.float64)
        for b in range(B_BOOT):
            draw = rng.integers(0, K, size=K)
            sel = np.concatenate([c_to_pos[d] for d in draw])
            bvals[b] = _compute(vals[sel], grp[sel])
        return bvals, K

    b_iid, _ = _run_block_boot(np.arange(len(sids)), 1)
    b_avg10, k_avg10 = _run_block_boot(ov["labels_avg10"][idx_global], 7)
    b_j20, k_j20 = _run_block_boot(ov["labels_j20"][idx_global], 3)
    b_lp, k_lp = _run_block_boot(ov["labels_lp"][idx_global], 4)

    rng_g = np.random.default_rng(rng_seed + 5)
    M_sub = ov["M_bin"][idx_global]
    sz_sub = np.maximum(np.asarray(M_sub.sum(axis=1)).ravel(), 1.0)
    G_u = ov["G_univ"]
    b_gene = np.empty(B_BOOT, dtype=np.float64)
    for b in range(B_BOOT):
        m_g = rng_g.poisson(1.0, size=G_u).astype(np.float64)
        w_s = np.asarray(M_sub @ m_g).ravel() / sz_sub
        b_gene[b] = _compute(vals, grp, w=w_s)

    rng_w = np.random.default_rng(rng_seed + 6)
    A_sub = ov["A_ochiai"][idx_global]
    b_wild = np.full(B_BOOT, np.nan, dtype=np.float64)
    if stat_kind in ("diff_mean", "single_mean"):
        for b in range(B_BOOT):
            z_g = rng_w.standard_normal(G_u)
            u_s = np.asarray(A_sub @ z_g).ravel()
            if stat_kind == "single_mean":
                b_wild[b] = pt + float(np.mean((vals - pt) * u_s))
            else:
                m1, m2 = (grp == "G1"), (grp == "G2")
                e1 = float(np.mean((vals[m1] - out["est_G1"]) * u_s[m1]))
                e2 = float(np.mean((vals[m2] - out["est_G2"]) * u_s[m2]))
                b_wild[b] = pt + (e1 - e2)

    null_v = (0.0 if stat_kind != "single_mean" else 0.50) if null_val is None else float(null_val)
    for tag, bv in [
        ("Naive_IID", b_iid),
        ("AvgLink_J10", b_avg10),
        ("J20_Block", b_j20),
        ("LibParent_Block", b_lp),
        ("GeneUniv_Boot", b_gene),
        ("Ochiai_Wild", b_wild),
    ]:
        lo, hi, se, pv = boot_ci_and_p(pt, bv, null_val=null_v)
        out[f"{tag}_CI_lo"] = round(lo, 4) if np.isfinite(lo) else np.nan
        out[f"{tag}_CI_hi"] = round(hi, 4) if np.isfinite(hi) else np.nan
        out[f"{tag}_SE"] = round(se, 4) if np.isfinite(se) else np.nan
        out[f"{tag}_P"] = pv
    out["n_clusters_AvgJ10"] = int(k_avg10)
    out["n_clusters_J20"] = int(k_j20)
    out["n_blocks_LibParent"] = int(k_lp)
    return out


def eval_icb_cross_trial_contrast(df_icb, ov, val_col="z_raw", rng_seed=SEED):
    piv = df_icb.pivot(index="sig_id", columns="cohort", values=val_col)
    gmap = df_icb.drop_duplicates("sig_id").set_index("sig_id")["grade"]
    sids = [s for s in piv.index if s in ov["sid2i"]]
    piv = piv.loc[sids]
    grades = gmap.loc[sids].to_numpy()
    mat = piv.to_numpy(dtype=np.float64)
    n_coh = mat.shape[1]
    idx_global = np.array([ov["sid2i"][s] for s in sids], dtype=np.int64)
    pairs = [(i, j) for i in range(n_coh) for j in range(i + 1, n_coh)]
    tri_i, tri_j = np.triu_indices(n_coh, k=1)

    def _grade_med_corr(sub_mat, sub_gr, target_set):
        m = np.isin(sub_gr, target_set)
        if m.sum() < 6:
            return np.nan
        sm = sub_mat[m]
        if np.all(np.isfinite(sm)):
            rk = np.apply_along_axis(rankdata, 0, sm)
            rk -= rk.mean(axis=0, keepdims=True)
            norms = np.linalg.norm(rk, axis=0)
            ok_c = norms > 1e-12
            if ok_c.sum() < 2:
                return np.nan
            rk_n = np.divide(rk, np.where(ok_c, norms, 1.0)[None, :])
            cmat = rk_n.T @ rk_n
            valid_p = ok_c[tri_i] & ok_c[tri_j]
            vals = cmat[tri_i[valid_p], tri_j[valid_p]]
            return float(np.median(vals)) if len(vals) else np.nan
        rs = []
        for i, j in pairs:
            ok = np.isfinite(sm[:, i]) & np.isfinite(sm[:, j])
            if ok.sum() >= 6:
                a, b = rankdata(sm[ok, i]), rankdata(sm[ok, j])
                a -= a.mean()
                b -= b.mean()
                da, db = np.linalg.norm(a), np.linalg.norm(b)
                if da > 1e-12 and db > 1e-12:
                    rs.append(float(np.dot(a, b) / (da * db)))
        return float(np.median(rs)) if rs else np.nan

    contrasts = [
        ("C4_ICB6_GradeA_vs_GradeD", ["Grade_A"], ["Grade_D"]),
        ("C4_ICB6_GradeA_vs_GradeC", ["Grade_A"], ["Grade_C"]),
        ("C4_ICB6_GradeAB_vs_GradeCD", ["Grade_A", "Grade_B"], ["Grade_C", "Grade_D"]),
    ]

    results = []
    for cname, g1_set, g2_set in contrasts:
        est1 = _grade_med_corr(mat, grades, g1_set)
        est2 = _grade_med_corr(mat, grades, g2_set)
        pt = est1 - est2
        ind_m = np.array([s in ov["indep_sids"] for s in sids], dtype=bool)
        disj_est = _grade_med_corr(mat[ind_m], grades[ind_m], g1_set) - _grade_med_corr(
            mat[ind_m], grades[ind_m], g2_set
        )

        def _blk(cluster_ids, soff):
            rng = np.random.default_rng(rng_seed + soff)
            uc = np.unique(cluster_ids)
            cpos = [np.flatnonzero(cluster_ids == c) for c in uc]
            K = len(uc)
            bv = np.empty(B_BOOT, dtype=np.float64)
            for b in range(B_BOOT):
                draw = rng.integers(0, K, size=K)
                sel = np.concatenate([cpos[d] for d in draw])
                bv[b] = _grade_med_corr(mat[sel], grades[sel], g1_set) - _grade_med_corr(
                    mat[sel], grades[sel], g2_set
                )
            return bv, K

        b_iid, _ = _blk(np.arange(len(sids)), 10)
        b_avg10, kavg10 = _blk(ov["labels_avg10"][idx_global], 15)
        b_j20, k20 = _blk(ov["labels_j20"][idx_global], 12)
        b_lp, klp = _blk(ov["labels_lp"][idx_global], 13)

        rng_g = np.random.default_rng(rng_seed + 14)
        M_sub = ov["M_bin"][idx_global]
        sz_sub = np.maximum(np.asarray(M_sub.sum(axis=1)).ravel(), 1.0)
        G_u = ov["G_univ"]
        b_gene = np.empty(B_BOOT, dtype=np.float64)
        for b in range(B_BOOT):
            m_g = rng_g.poisson(1.0, size=G_u).astype(np.float64)
            w_s = np.asarray(M_sub @ m_g).ravel() / sz_sub
            sel = rng_g.choice(
                len(sids), size=len(sids), replace=True, p=w_s / max(w_s.sum(), 1e-12)
            )
            b_gene[b] = _grade_med_corr(mat[sel], grades[sel], g1_set) - _grade_med_corr(
                mat[sel], grades[sel], g2_set
            )

        row = dict(
            Contrast=f"{cname} ({val_col})",
            Metric="Median 15-pair cross-trial Spearman rho diff",
            point_est=round(pt, 4),
            est_G1=round(est1, 4),
            est_G2=round(est2, 4),
            n_sigs=len(sids),
            n_G1=int(np.isin(grades, g1_set).sum()),
            n_G2=int(np.isin(grades, g2_set).sum()),
            disjoint_J05_n=int(ind_m.sum()),
            disjoint_J05_est=round(disj_est, 4) if np.isfinite(disj_est) else np.nan,
            n_clusters_AvgJ10=int(kavg10),
            n_clusters_J20=int(k20),
            n_blocks_LibParent=int(klp),
        )
        for tag, bv in [
            ("Naive_IID", b_iid),
            ("AvgLink_J10", b_avg10),
            ("J20_Block", b_j20),
            ("LibParent_Block", b_lp),
            ("GeneUniv_Boot", b_gene),
        ]:
            lo, hi, se, pv = boot_ci_and_p(pt, bv, null_val=0.0)
            row[f"{tag}_CI_lo"] = round(lo, 4) if np.isfinite(lo) else np.nan
            row[f"{tag}_CI_hi"] = round(hi, 4) if np.isfinite(hi) else np.nan
            row[f"{tag}_SE"] = round(se, 4) if np.isfinite(se) else np.nan
            row[f"{tag}_P"] = pv
        row["Ochiai_Wild_CI_lo"] = np.nan
        row["Ochiai_Wild_CI_hi"] = np.nan
        row["Ochiai_Wild_SE"] = np.nan
        row["Ochiai_Wild_P"] = np.nan
        results.append(row)
    return results


def main():
    t0 = time.time()
    s2b = pd.read_table(TABLES / "Supplementary_Table_S2b_Master_Catalog_522_Signatures_Genes.tsv")
    s6 = pd.read_table(
        TABLES / "Supplementary_Table_S6_PanAtlas_522Sigs_46Tumors_DepMap_and_GradeCard.tsv"
    ).set_index("sig_id")
    st = s6[s6["strict_cell_type"].astype(bool)].copy()
    strict_sids = st.index.tolist()
    sig2g = s2b.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()

    ov = build_overlap_structures(strict_sids, sig2g, st)
    jac_tri = ov["jac"][np.triu_indices(len(strict_sids), k=1)]
    print(
        f"460x460 overlap graph: G={ov['G_univ']} unique genes | pairs J>=0.10={int((jac_tri >= 0.10).sum())}, J>=0.20={int((jac_tri >= 0.20).sum())}"
    )
    print(
        f"AvgLink_J10={ov['n_avg10']} clusters (max={pd.Series(ov['labels_avg10']).value_counts().max()}), J20={ov['n_c20']}, LibParent={ov['n_lp']}, Disjoint_J05={len(ov['indep_sids'])}",
        flush=True,
    )

    cl_df = pd.DataFrame(
        dict(
            sig_id=strict_sids,
            library=st["library"].values,
            library_group=st["library_group"].values,
            named_parent=st["named_parent"].values,
            EchoAudit_Grade=st["EchoAudit_Grade"].values,
            cluster_AvgLink_J10=ov["labels_avg10"],
            cluster_ConnComp_J10=ov["labels_j10"],
            cluster_ConnComp_J20=ov["labels_j20"],
            block_LibParent=ov["labels_lp"],
            in_disjoint_J05=[s in ov["indep_sids"] for s in strict_sids],
        )
    )
    cl_df.to_csv(OUT_RES / "e4_460strict_overlap_clusters.tsv", sep="\t", index=False)

    all_rows = []

    def _add(contrast_name, metric_desc, res_dict):
        row = dict(Contrast=contrast_name, Metric=metric_desc, **res_dict)
        for k in ["point_est", "est_G1", "est_G2", "disjoint_J05_est"]:
            if k in row and pd.notna(row[k]):
                row[k] = round(float(row[k]), 4)
        all_rows.append(row)

    # C1. CPTAC 6 solid carcinomas
    s9i = pd.read_table(
        TABLES / "Supplementary_Table_S9i_CPTAC_7Cohorts_770Tumors_Proteomics_Audit.tsv"
    )
    carc_sig = (
        s9i[~s9i["is_cns"]]
        .groupby(["sig_id", "grade"])
        .agg(
            protPar_Raw=("protPar_Raw", "median"),
            protRk1_Raw=("protRk1_Raw", "mean"),
        )
        .reset_index()
    )
    _add(
        "C1_CPTAC6_ProtRho_GradeA_vs_GradeD",
        "Median named-parent protein Spearman rho",
        eval_scalar_contrast(
            carc_sig,
            "protPar_Raw",
            lambda r: "G1" if r.grade == "Grade_A" else ("G2" if r.grade == "Grade_D" else "OTHER"),
            "diff_median",
            ov,
            SEED + 100,
        ),
    )
    _add(
        "C1_CPTAC6_ProtRho_GradeA_vs_GradeC",
        "Median named-parent protein Spearman rho",
        eval_scalar_contrast(
            carc_sig,
            "protPar_Raw",
            lambda r: "G1" if r.grade == "Grade_A" else ("G2" if r.grade == "Grade_C" else "OTHER"),
            "diff_median",
            ov,
            SEED + 101,
        ),
    )
    _add(
        "C1_CPTAC6_ProtRho_GradeAB_vs_GradeCD",
        "Median named-parent protein Spearman rho",
        eval_scalar_contrast(
            carc_sig,
            "protPar_Raw",
            lambda r: "G1" if r.grade in ("Grade_A", "Grade_B") else "G2",
            "diff_median",
            ov,
            SEED + 102,
        ),
    )
    _add(
        "C1_CPTAC6_ProtRank1_GradeA_vs_GradeD",
        "Mean protein Rank-1 rate",
        eval_scalar_contrast(
            carc_sig,
            "protRk1_Raw",
            lambda r: "G1" if r.grade == "Grade_A" else ("G2" if r.grade == "Grade_D" else "OTHER"),
            "diff_mean",
            ov,
            SEED + 103,
        ),
    )

    # C2. Xenium Prime 5K 4-organ single-cell parent share
    s7d = pd.read_table(TABLES / "Supplementary_Table_S7d_Xenium5K_4Cancers_SingleCell_Audit.tsv")
    xen_sig = (
        s7d.groupby(["sig_id", "grade"])
        .agg(Cond_Raw=("Cond_Raw", "median"), Lo_Raw=("Lo_Raw", "median"))
        .reset_index()
    )
    xen_sig["g4"] = xen_sig["grade"].map(lambda x: "Grade_C" if x.startswith("Grade_C") else x)
    _add(
        "C2_Xenium5K_CondShare_GradeA_vs_GradeD",
        "Median conditional single-cell share (%)",
        eval_scalar_contrast(
            xen_sig,
            "Cond_Raw",
            lambda r: "G1" if r.g4 == "Grade_A" else ("G2" if r.g4 == "Grade_D" else "OTHER"),
            "diff_median",
            ov,
            SEED + 200,
        ),
    )
    _add(
        "C2_Xenium5K_CondShare_GradeA_vs_GradeC",
        "Median conditional single-cell share (%)",
        eval_scalar_contrast(
            xen_sig,
            "Cond_Raw",
            lambda r: "G1" if r.g4 == "Grade_A" else ("G2" if r.g4 == "Grade_C" else "OTHER"),
            "diff_median",
            ov,
            SEED + 201,
        ),
    )
    _add(
        "C2_Xenium5K_CondShare_GradeAB_vs_GradeCD",
        "Median conditional single-cell share (%)",
        eval_scalar_contrast(
            xen_sig,
            "Cond_Raw",
            lambda r: "G1" if r.g4 in ("Grade_A", "Grade_B") else "G2",
            "diff_median",
            ov,
            SEED + 202,
        ),
    )
    _add(
        "C2_Xenium5K_LoBound_GradeA_vs_GradeD",
        "Median unconditional lower bound (%)",
        eval_scalar_contrast(
            xen_sig,
            "Lo_Raw",
            lambda r: "G1" if r.g4 == "Grade_A" else ("G2" if r.g4 == "Grade_D" else "OTHER"),
            "diff_median",
            ov,
            SEED + 203,
        ),
    )

    # C3. Wu 2021 Breast 24 matched real bulk RNA-seq
    s10n = pd.read_table(
        TABLES / "Supplementary_Table_S10n_Wu2021_Breast24_RealMatchedBulk_Audit.tsv"
    )
    _add(
        "C3_WuBreast24_RealBulk_GradeA_vs_GradeD",
        "Median paired real-bulk parent-frac rho",
        eval_scalar_contrast(
            s10n,
            "PF_Raw",
            lambda r: "G1" if r.grade == "Grade_A" else ("G2" if r.grade == "Grade_D" else "OTHER"),
            "diff_median",
            ov,
            SEED + 300,
        ),
    )
    _add(
        "C3_WuBreast24_RealBulk_GradeA_vs_GradeC",
        "Median paired real-bulk parent-frac rho",
        eval_scalar_contrast(
            s10n,
            "PF_Raw",
            lambda r: "G1" if r.grade == "Grade_A" else ("G2" if r.grade == "Grade_C" else "OTHER"),
            "diff_median",
            ov,
            SEED + 301,
        ),
    )
    _add(
        "C3_WuBreast24_RealBulk_GradeAB_vs_GradeCD",
        "Median paired real-bulk parent-frac rho",
        eval_scalar_contrast(
            s10n,
            "PF_Raw",
            lambda r: "G1" if r.grade in ("Grade_A", "Grade_B") else "G2",
            "diff_median",
            ov,
            SEED + 302,
        ),
    )

    # C4. 6-Trial Clinical ICB (15-pair response correlation + T/NK OS/PFS reproducibility gains)
    s9g = pd.read_table(
        TABLES / "Supplementary_Table_S9g_ICB_6Cohorts_CrossTrial_Reproducibility_442Sigs.tsv"
    )
    all_rows.extend(eval_icb_cross_trial_contrast(s9g, ov, val_col="z_raw", rng_seed=SEED + 400))
    all_rows.extend(
        eval_icb_cross_trial_contrast(s9g, ov, val_col="z_prolifAdj", rng_seed=SEED + 450)
    )

    tnk = s9g[s9g["parent"] == "T_NK"]
    meta_rows = []
    for sid, grp in tnk.groupby("sig_id"):
        if sid not in ov["sid2i"]:
            continue
        surv = bool(grp["survived_hard"].iloc[0])

        def _mz(col, omit_jung=False):
            sub_g = grp[grp["cohort"] != "Jung2019_NSCLC"] if omit_jung else grp
            v = sub_g[col].dropna().to_numpy()
            return float(v.sum() / np.sqrt(len(v))) if len(v) >= 4 else np.nan

        p_r = float(_mz("osZ_raw") >= 1.96)
        p_o = float(_mz("osZ_prolifAdj") >= 1.96)
        p_2 = float(_mz("osZ_prob") >= 1.96)
        p_r5 = float(_mz("osZ_raw", omit_jung=True) >= 1.96)
        p_25 = float(_mz("osZ_prob", omit_jung=True) >= 1.96)
        meta_rows.append(
            dict(
                sig_id=sid,
                surv=surv,
                diff_p2_raw=p_2 - p_r,
                diff_p2_res=p_2 - p_o,
                diff_res_raw=p_o - p_r,
                diff_p2_raw_os5=p_25 - p_r5,
            )
        )
    mdf = pd.DataFrame(meta_rows)
    n_surv_tnk = int(mdf["surv"].sum())
    _add(
        "C4b_ICB6_TNK164_OS_Reprod_Prob2_minus_Raw",
        "Paired 6-trial T/NK OS/PFS Meta-Z>=1.96 rate diff (all 164, strict LOCO)",
        eval_scalar_contrast(
            mdf, "diff_p2_raw", lambda r: "ALL", "single_mean", ov, SEED + 480, null_val=0.0
        ),
    )
    _add(
        "C4b_ICB5_OSOnly_TNK164_Prob2_minus_Raw",
        "Paired 5-OS-only T/NK Meta-Z>=1.96 rate diff (all 164, omit Jung PFS)",
        eval_scalar_contrast(
            mdf, "diff_p2_raw_os5", lambda r: "ALL", "single_mean", ov, SEED + 484, null_val=0.0
        ),
    )
    _add(
        "C4b_ICB6_TNK88_OS_Reprod_Prob2_minus_Raw",
        f"Paired 6-trial T/NK OS/PFS Meta-Z>=1.96 rate diff (surv {n_surv_tnk}, strict LOCO)",
        eval_scalar_contrast(
            mdf[mdf["surv"]],
            "diff_p2_raw",
            lambda r: "ALL",
            "single_mean",
            ov,
            SEED + 481,
            null_val=0.0,
        ),
    )
    _add(
        "C4b_ICB6_TNK88_OS_Reprod_Prob2_minus_Resid",
        f"Paired 6-trial T/NK OS/PFS Meta-Z>=1.96 rate diff (surv {n_surv_tnk}, strict LOCO)",
        eval_scalar_contrast(
            mdf[mdf["surv"]],
            "diff_p2_res",
            lambda r: "ALL",
            "single_mean",
            ov,
            SEED + 482,
            null_val=0.0,
        ),
    )
    _add(
        "C4b_ICB6_TNK88_OS_Reprod_Resid_minus_Raw",
        f"Paired 6-trial T/NK OS/PFS Meta-Z>=1.96 rate diff (surv {n_surv_tnk}, strict LOCO)",
        eval_scalar_contrast(
            mdf[mdf["surv"]],
            "diff_res_raw",
            lambda r: "ALL",
            "single_mean",
            ov,
            SEED + 483,
            null_val=0.0,
        ),
    )

    # C5. TCGA Model 1 & Model 2b survival attenuation
    s9a = pd.read_table(
        TABLES / "Supplementary_Table_S9a_TCGA_Unified_CompleteCase_Cox_HR_95CI_527Sigs.tsv"
    )
    tcga_sig0 = s9a[
        s9a["strict_cell_type"].astype(bool)
        & (s9a["named_parent"] != "epithelial")
        & (s9a["M0_OS_P"] < 0.05)
        & s9a["sig_id"].isin(ov["sid2i"])
    ].copy()
    tcga_sig0["lost_M1"] = (
        (tcga_sig0["M1_OS_P"] >= 0.05)
        | (np.sign(tcga_sig0["M1_nonParent_OS_Z"]) != np.sign(tcga_sig0["M0_OS_Z"]))
    ).astype(float)
    tcga_sig0["lost_M2b"] = (
        (tcga_sig0["M2b_OS_P"] >= 0.05)
        | (np.sign(tcga_sig0["M2b_DNA3Prolif_OS_Z"]) != np.sign(tcga_sig0["M0_OS_Z"]))
    ).astype(float)
    _add(
        "C5_TCGA_Model1_Attenuation_Dom_vs_Parent",
        "Survival loss/flip rate diff (Dom - Parent, catalog strict)",
        eval_scalar_contrast(
            tcga_sig0,
            "lost_M1",
            lambda r: "G1" if bool(r.cross_lineage_dominated_in_46t) else "G2",
            "diff_mean",
            ov,
            SEED + 500,
        ),
    )
    _add(
        "C5_TCGA_Model2b_Attenuation_Dom_vs_Parent",
        "Survival loss/flip rate diff (Dom - Parent, catalog strict)",
        eval_scalar_contrast(
            tcga_sig0,
            "lost_M2b",
            lambda r: "G1" if bool(r.cross_lineage_dominated_in_46t) else "G2",
            "diff_mean",
            ov,
            SEED + 501,
        ),
    )

    # C6. Discovery 46 & Unseen 54 failure rate & Grade A->D
    disc_df = st.reset_index().copy()
    disc_df["fail_cd"] = (
        disc_df["EchoAudit_Grade"].str.startswith(("GRADE_C", "GRADE_D")).astype(float)
    )
    disc_df["is_bulk"] = disc_df["library"].isin(BULK_LIBS)
    _add(
        "C6a_Discovery46_Overall_FailRate",
        "Overall Grade C/D failure proportion (H0=0.50)",
        eval_scalar_contrast(
            disc_df, "fail_cd", lambda r: "ALL", "single_mean", ov, SEED + 600, null_val=0.50
        ),
    )
    _add(
        "C6a_Discovery46_scRNA_vs_Bulk_FailDiff",
        "Failure rate diff (scRNA atlas - Bulk-designed)",
        eval_scalar_contrast(
            disc_df,
            "fail_cd",
            lambda r: "G1" if (not bool(r.is_bulk)) else "G2",
            "diff_mean",
            ov,
            SEED + 601,
        ),
    )

    s10m = pd.read_table(TABLES / "Supplementary_Table_S10m_Unseen54_4Cohorts_ZeroShot_Audit.tsv")
    u54_sig = (
        s10m.groupby(["sig_id", "grade"])
        .agg(
            molShare_Raw=("molShare_Raw", "median"),
            rk1_mean=("rk1_Raw", "mean"),
        )
        .reset_index()
    )
    u54_sig["fail_rate"] = 1.0 - u54_sig["rk1_mean"]
    _add(
        "C6b_Unseen54_Overall_NonRank1_Rate",
        "Mean non-Rank-1 failure rate across 4 unseen cohorts (H0=0.50)",
        eval_scalar_contrast(
            u54_sig, "fail_rate", lambda r: "ALL", "single_mean", ov, SEED + 602, null_val=0.50
        ),
    )
    _add(
        "C6b_Unseen54_MolShare_GradeA_vs_GradeD",
        "Median unseen 54-tumor molecular share diff",
        eval_scalar_contrast(
            u54_sig,
            "molShare_Raw",
            lambda r: "G1" if r.grade == "Grade_A" else ("G2" if r.grade == "Grade_D" else "OTHER"),
            "diff_median",
            ov,
            SEED + 603,
        ),
    )
    _add(
        "C6b_Unseen54_MolShare_GradeAB_vs_GradeCD",
        "Median unseen 54-tumor molecular share diff",
        eval_scalar_contrast(
            u54_sig,
            "molShare_Raw",
            lambda r: "G1" if r.grade in ("Grade_A", "Grade_B") else "G2",
            "diff_median",
            ov,
            SEED + 604,
        ),
    )

    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(OUT_RES / "e4_gene_overlap_aware_6contrasts.tsv", sep="\t", index=False)
    print(
        f"Saved {len(res_df)} overlap-aware contrasts -> {OUT_RES / 'e4_gene_overlap_aware_6contrasts.tsv'} ({time.time() - t0:.1f}s)"
    )


if __name__ == "__main__":
    main()
