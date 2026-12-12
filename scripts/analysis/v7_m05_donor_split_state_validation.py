"""Compare bladder titrations across reciprocal four-donor splits.

Cluster ranking uses mean training expression. A cluster must have ten
cells in each half before it can enter the ranking. Record the number of
valid folds and keep signatures distinct from donors."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gzip
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import spearmanr, wilcoxon
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT

sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from echoaudit_benchmark import CAT_DIR, load_46_tumors
from echopurge_loco_ablation import load_depmap_split
from probabilistic_source_weighting import build_training_posterior_table, weighted_zscore_sig
from bayesprism_native_and_controls import V2_DIR
from fixed_truth_baselines_spatial_cox import partial_spearman
from state_titration_and_residual_baseline import (
    BLADDER_DIR,
    FINE12,
    PROLIF_GENES,
    EPI_RNA_GENES,
    GENERIC_PARENT_MARKERS,
    zscore_sig_matrix,
    ols_residual,
)
from noncircular_state_titration_and_controls import FIXED_FRACS

OUT = ROOT / "results" / "v7_audit"
OUT.mkdir(parents=True, exist_ok=True)
T = ROOT / "manuscript" / "tables"


def safe_spearman(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 4 or np.std(x[m]) < 1e-12 or np.std(y[m]) < 1e-12:
        return np.nan
    return float(spearmanr(x[m], y[m]).statistic)


def run_donor_split_titration():
    t0 = time.time()
    print("Paired donor splits with disjoint genes")

    samples_all = load_46_tumors()
    cat_df = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    all_genes = sorted(
        set.intersection(*(set(v[0]) for v in samples_all.values()))
        | set(cat_df["gene"].astype(str).unique())
    )
    expr_dm, dm_train_ids, _, gene_cis_rho_train, _ = load_depmap_split(all_genes, seed=42)
    tr_no_bl = {k: v for k, v in samples_all.items() if k[0] != "Bladder"}
    bl_ref_df, bl_post, _ = build_training_posterior_table(
        tr_no_bl, expr_dm, dm_train_ids, gene_cis_rho_train
    )
    sig_genes_raw = (
        cat_df.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    )

    # Load all 8 bladder tumors with donor index preserved per cell
    pat_raw = []
    gene_sets = []
    for mp in sorted(BLADDER_DIR.glob("GSM*_Patient*Tumor_matrix.mtx.gz")):
        pat = mp.name.split("_")[1]
        ap = str(mp).replace("matrix.mtx.gz", "")
        gs = pd.read_csv(ap + "genes.tsv.gz", sep="\t", header=None)
        with gzip.open(mp, "rb") as fh:
            counts = mmread(fh).tocsr()
        if gs.shape[1] > 2:
            good = gs.iloc[:, 2].eq("Gene Expression").to_numpy()
            counts = counts[good]
            gs = gs[good]
        genes = gs.iloc[:, 1].astype(str).to_numpy()
        _, fi = np.unique(genes, return_index=True)
        fi = np.sort(fi)
        counts = counts[fi]
        genes = genes[fi]
        gi = pd.Index(genes)
        nc = counts.shape[1]

        def ec(gl):
            h = [gi.get_loc(g) for g in gl if g in gi]
            return np.asarray((counts[h, :] > 0).sum(axis=0)).ravel() if h else np.zeros(nc, int)

        g_epi = ec(["EPCAM", "KRT8", "KRT18", "KRT19"]) >= 2
        g_fib = ec(["COL1A1", "COL1A2", "DCN", "LUM"]) >= 2
        g_end = ec(["PECAM1", "VWF", "CLDN5", "CDH5"]) >= 2
        g_mac = ec(["CD68", "C1QA", "C1QB", "CD14", "CD163", "CSF1R"]) >= 2
        g_dc = (
            (ec(["CD1C", "FCER1A", "CLEC9A", "LAMP3"]) >= 1)
            & (ec(["HLA-DRA", "HLA-DPB1", "CD74"]) >= 2)
            & (~g_mac)
        )
        g_mast = ec(["TPSAB1", "TPSB2", "CPA3", "KIT"]) >= 2
        g_neut = ec(["FCGR3B", "CSF3R", "CXCR2", "CEACAM8"]) >= 2
        g_tc = ec(["CD3D", "CD3E"]) >= 1
        g_cd8 = g_tc & (ec(["CD8A", "CD8B"]) >= 1) & (ec(["CD4"]) == 0)
        g_cd4 = g_tc & (ec(["CD4", "IL7R", "FOXP3"]) >= 1) & (ec(["CD8A", "CD8B"]) == 0)
        g_nk = (~g_tc) & (ec(["NKG7", "GNLY", "KLRD1", "KLRF1"]) >= 2)
        g_b = (ec(["MS4A1", "CD79A", "CD79B"]) >= 2) & (ec(["MZB1", "SDC1"]) == 0)
        g_pc = ec(["MZB1", "JCHAIN", "SDC1", "IGHG1", "IGKC"]) >= 2
        comp = np.column_stack(
            [
                g_epi,
                g_fib,
                g_end,
                (g_mac | g_dc | g_mast | g_neut),
                (g_cd8 | g_cd4 | g_nk),
                (g_b | g_pc),
            ]
        )
        pure = comp.sum(axis=1) == 1
        fm = {
            "Epithelial": pure & g_epi,
            "Fibroblast": pure & g_fib,
            "Endothelial": pure & g_end,
            "Macrophage": pure & g_mac & (~g_mast) & (~g_neut),
            "DC": pure & g_dc & (~g_mast) & (~g_neut),
            "Mast": pure & g_mast & (~g_mac),
            "Neutrophil": pure & g_neut & (~g_mac),
            "CD8_T": pure & g_cd8,
            "CD4_T": pure & g_cd4,
            "NK": pure & g_nk,
            "B_cell": pure & g_b,
            "Plasma": pure & g_pc & (~g_b),
        }
        pat_raw.append((pat, gi, counts, fm))
        gene_sets.append(set(genes))

    cat_genes = set(cat_df["gene"].astype(str).unique())
    ref_genes = set(bl_ref_df.index.astype(str))
    extra_genes = set(PROLIF_GENES + EPI_RNA_GENES)
    for gl in GENERIC_PARENT_MARKERS.values():
        extra_genes.update(gl)
    univ_genes = sorted(set.intersection(*gene_sets) & (cat_genes | ref_genes | extra_genes))
    gi_u = pd.Index(univ_genes)
    g2i = {g: i for i, g in enumerate(univ_genes)}
    G = len(univ_genes)
    prolif_idx = [g2i[g] for g in PROLIF_GENES if g in g2i]
    epi_rna_idx = [g2i[g] for g in EPI_RNA_GENES if g in g2i]

    # Collect per-donor matrices per fine cell type and epithelial backgrounds
    n_donors = len(pat_raw)
    fine_by_donor = {fn: [] for fn in FINE12}
    epi_profs, epi_prolif_d, epi_quiesc_d = [], [], []
    for di, (pat, gi, counts, fm) in enumerate(pat_raw):
        pos = gi.get_indexer(gi_u)
        sub_c = counts[pos, :].tocsc()
        cell_libs = np.asarray(counts.sum(axis=0)).ravel().astype(np.float64)
        for fn in FINE12:
            idx_c = np.flatnonzero(fm[fn])
            mat_f = (
                sub_c[:, idx_c].toarray().astype(np.float64) if len(idx_c) > 0 else np.zeros((G, 0))
            )
            if fn == "Epithelial":
                ep_s = mat_f.sum(axis=1)
                epi_profs.append(ep_s / max(ep_s.sum(), 1.0))
                libs_f = np.maximum(cell_libs[idx_c], 1.0)
                mf = mat_f / libs_f[None, :]
                ps = np.log2(mf[prolif_idx, :] * 1e4 + 1.0).mean(axis=0)
                q75, q25 = np.quantile(ps, [0.75, 0.25])
                epi_prolif_d.append(mat_f[:, ps >= q75].sum(axis=1))
                epi_quiesc_d.append(mat_f[:, ps <= q25].sum(axis=1))
            else:
                fine_by_donor[fn].append(mat_f)

    # Balanced 2-fold donor split (alternating donors [0,2,4,6] vs [1,3,5,7] so both halves span patients evenly)
    splits = [([0, 2, 4, 6], [1, 3, 5, 7]), ([1, 3, 5, 7], [0, 2, 4, 6])]

    # Eligible parent-specific pool for SizeMatched_RandomParent
    parent_pool = {}
    for par in ["T_NK", "myeloid", "B", "stroma", "Neutrophil"]:
        mol_thr = 0.15 if par == "Neutrophil" else 0.25
        ok_g = bl_ref_df[
            (bl_ref_df["DepMapTrain_med_log2TPM"] < 1.0)
            & (bl_ref_df["DepMapTrain_q90_log2TPM"] < 3.0)
            & (bl_ref_df[f"R_{par}"] >= 2.0)
            & (bl_ref_df[f"CPM_{par}"] >= 2.0)
            & (bl_ref_df[f"MolShare_{par}"] >= mol_thr)
        ].index.tolist()
        parent_pool[par] = [g for g in ok_g if g in g2i]

    # Exact same 157 signatures from S10h
    s10h = pd.read_table(T / "Supplementary_Table_S10h_FixedProportion_State_Titration_157Sigs.tsv")
    s10l = pd.read_table(
        T / "Supplementary_Table_S10l_ZeroThreshold_PosteriorWeighting_NonCircular_Titration.tsv"
    )
    orig_m = s10h.merge(s10l, on="sig_id", validate="1:1")

    # Precompute fold-specific HVG matrices & epithelial backgrounds
    fold_cache = []
    for f_idx, (tr_d, te_d) in enumerate(splits):
        ep_p = np.sum([epi_prolif_d[d] for d in te_d], axis=0)
        ep_p /= max(ep_p.sum(), 1.0)
        ep_q = np.sum([epi_quiesc_d[d] for d in te_d], axis=0)
        ep_q /= max(ep_q.sum(), 1.0)
        p_grid = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        n_te = len(te_d)
        n_s = len(p_grid) * n_te
        sp_state = np.repeat(p_grid, n_te)
        cyc_w = np.linspace(0.0, 0.70, n_te)
        epi_te = np.zeros((G, n_s), dtype=np.float64)
        for si in range(n_s):
            pi = si % n_te
            prof = 0.50 * epi_profs[te_d[pi]] + 0.50 * (cyc_w[pi] * ep_p + (1.0 - cyc_w[pi]) * ep_q)
            epi_te[:, si] = prof / max(prof.sum(), 1.0)

        # Other-cell mean profiles from test donors only
        te_mean = {}
        for fn in FINE12:
            if fn == "Epithelial":
                continue
            mt = np.hstack([fine_by_donor[fn][d] for d in te_d])
            s = mt.sum(axis=1)
            if s.sum() > 0:
                te_mean[fn] = s / s.sum()
            else:
                ma = np.hstack(fine_by_donor[fn])
                te_mean[fn] = ma.sum(axis=1) / max(ma.sum(), 1.0)
        other_bg = {}
        for ft in FIXED_FRACS:
            if ft == "Epithelial":
                continue
            bg = np.zeros(G, dtype=np.float64)
            for ft2, fr in FIXED_FRACS.items():
                if ft2 not in ("Epithelial", ft):
                    bg += fr * te_mean[ft2]
            other_bg[ft] = bg

        ft_prep = {}
        for ft in FINE12:
            if ft == "Epithelial":
                continue
            m_tr = np.hstack([fine_by_donor[ft][d] for d in tr_d])
            m_te = np.hstack([fine_by_donor[ft][d] for d in te_d])
            if m_tr.shape[1] < 40 or m_te.shape[1] < 40:
                continue
            l_tr = np.maximum(m_tr.sum(axis=0), 1.0)
            l_te = np.maximum(m_te.sum(axis=0), 1.0)
            ln_tr = np.log2(m_tr / l_tr[None, :] * 1e4 + 1.0)
            ln_te = np.log2(m_te / l_te[None, :] * 1e4 + 1.0)
            gen_set = set(GENERIC_PARENT_MARKERS.get(ft, []))
            var_tr = ln_tr.var(axis=1)
            rate_tr = (m_tr > 0).mean(axis=1)
            cand = np.where((rate_tr >= 0.03) & (rate_tr <= 0.95))[0]
            cand = np.array([ix for ix in cand if univ_genes[ix] not in gen_set])
            hvgs = cand[np.argsort(var_tr[cand])[::-1][:1500]]
            gen_i = [g2i[g] for g in GENERIC_PARENT_MARKERS[ft] if g in g2i]
            # Fit covariate regression & standardization strictly on train donors, transform test donors
            cov_tr = np.column_stack(
                [np.ones(m_tr.shape[1]), np.log1p(l_tr), ln_tr[gen_i, :].mean(axis=0)]
            )
            X_tr = ln_tr[hvgs, :].T
            coef, _, _, _ = np.linalg.lstsq(cov_tr, X_tr, rcond=None)
            Xr_tr = X_tr - cov_tr @ coef
            mu_x = Xr_tr.mean(axis=0, keepdims=True)
            sd_x = Xr_tr.std(axis=0, keepdims=True)
            sd_x[sd_x < 1e-8] = 1.0
            Xr_tr = (Xr_tr - mu_x) / sd_x

            cov_te = np.column_stack(
                [np.ones(m_te.shape[1]), np.log1p(l_te), ln_te[gen_i, :].mean(axis=0)]
            )
            Xr_te = (ln_te[hvgs, :].T - cov_te @ coef - mu_x) / sd_x

            ft_prep[ft] = dict(
                m_tr=m_tr, m_te=m_te, ln_tr=ln_tr, ln_te=ln_te, hvgs=hvgs, Xr_tr=Xr_tr, Xr_te=Xr_te
            )

        fold_cache.append(
            dict(
                sp_state=sp_state,
                epi_te=epi_te,
                other_bg=other_bg,
                ft_prep=ft_prep,
                n_te=n_te,
                p_grid=p_grid,
            )
        )

    rng = np.random.default_rng(2026)
    rows = []
    for _, prow in orig_m.iterrows():
        sid = prow["sig_id"]
        ft = prow["Fine_CellType"]
        par = prow["Broad_Parent"]
        was_dom = bool(prow["was_dom"])
        raw_g = sig_genes_raw.get(
            sid, sig_genes_raw.get(sid.replace("PublishedBench::", "Paper1Ref::"), [])
        )
        raw_av = [g for g in raw_g if g in g2i]
        raw_ix = [g2i[g] for g in raw_av]
        mol_thr = 0.15 if par == "Neutrophil" else 0.25
        pur_g = [
            g
            for g in raw_av
            if g in bl_ref_df.index
            and bl_ref_df.loc[g, "DepMapTrain_med_log2TPM"] < 1.0
            and bl_ref_df.loc[g, "DepMapTrain_q90_log2TPM"] < 3.0
            and bl_ref_df.loc[g, f"R_{par}"] >= 2.0
            and bl_ref_df.loc[g, f"CPM_{par}"] >= 2.0
            and bl_ref_df.loc[g, f"MolShare_{par}"] >= mol_thr
        ]
        p_ix = [g2i[g] for g in pur_g]
        ws = bl_post["q90Env"][par]
        w_vec = np.power(
            np.nan_to_num(np.array([float(ws.get(g, 0.0)) for g in raw_av]), nan=0.0), 2.0
        )
        gen_ix = [g2i[g] for g in GENERIC_PARENT_MARKERS[ft] if g in g2i]
        raw_set = set(raw_ix)
        pool_rand = [g2i[g] for g in parent_pool[par] if g2i[g] not in raw_set]

        fold_res = {k: [] for k in ["raw", "res", "hard", "prob2", "rand", "gen", "te_pure_sep"]}
        for fc in fold_cache:
            if ft not in fc["ft_prep"]:
                continue
            fp = fc["ft_prep"][ft]
            keep_m = np.array([ix not in raw_set for ix in fp["hvgs"]])
            svd = TruncatedSVD(n_components=12, random_state=42)
            Z_tr = svd.fit_transform(fp["Xr_tr"][:, keep_m])
            Z_te = svd.transform(fp["Xr_te"][:, keep_m])
            km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(Z_tr)
            lab_tr = km.labels_
            lab_te = km.predict(Z_te)

            # Rank clusters on training expression after requiring support in both folds.
            valid_c = [
                c for c in range(4) if (lab_tr == c).sum() >= 10 and (lab_te == c).sum() >= 10
            ]
            if len(valid_c) < 2:
                continue
            sc_tr = fp["ln_tr"][raw_ix, :].mean(axis=0)
            tr_means = {c: float(sc_tr[lab_tr == c].mean()) for c in valid_c}
            cid_hi = max(tr_means, key=tr_means.get)
            cid_lo = min(tr_means, key=tr_means.get)
            if cid_hi == cid_lo:
                continue

            # Build test-donor profiles strictly from HELD-OUT test DONOR CELLS
            def _prof(mat_sub):
                p = (mat_sub / np.maximum(mat_sub.sum(axis=0, keepdims=True), 1.0)).mean(axis=1)
                return p / max(p.sum(), 1.0)

            hi_p = _prof(fp["m_te"][:, lab_te == cid_hi])
            lo_p = _prof(fp["m_te"][:, lab_te == cid_lo])
            sc_te = fp["ln_te"][raw_ix, :].mean(axis=0)
            te_sep = float(sc_te[lab_te == cid_hi].mean() - sc_te[lab_te == cid_lo].mean())

            sp_s = fc["sp_state"]
            ft_f = FIXED_FRACS[ft]
            ft_mix = hi_p[:, None] * sp_s[None, :] + lo_p[:, None] * (1.0 - sp_s[None, :])
            blk = (
                FIXED_FRACS["Epithelial"] * fc["epi_te"]
                + ft_f * ft_mix
                + fc["other_bg"][ft][:, None]
            )
            blk /= np.maximum(blk.sum(axis=0, keepdims=True), 1e-12)
            blk_log = np.log2(blk * 1e6 + 1.0)
            X_cov = np.column_stack(
                [zscore_sig_matrix(blk_log, epi_rna_idx), zscore_sig_matrix(blk_log, prolif_idx)]
            )

            s_raw = zscore_sig_matrix(blk_log, raw_ix)
            s_res = ols_residual(s_raw, X_cov)
            s_hd = zscore_sig_matrix(blk_log, p_ix)
            s_p2 = weighted_zscore_sig(blk_log, raw_ix, w_vec)
            s_gn = zscore_sig_matrix(blk_log, gen_ix)
            r_list = []
            for _ in range(10):
                rix = rng.choice(pool_rand, size=min(len(p_ix), len(pool_rand)), replace=False)
                r_list.append(safe_spearman(zscore_sig_matrix(blk_log, rix), sp_s))

            fold_res["raw"].append(safe_spearman(s_raw, sp_s))
            fold_res["res"].append(safe_spearman(s_res, sp_s))
            fold_res["hard"].append(safe_spearman(s_hd, sp_s))
            fold_res["prob2"].append(safe_spearman(s_p2, sp_s))
            fold_res["rand"].append(float(np.nanmedian(r_list)))
            fold_res["gen"].append(safe_spearman(s_gn, sp_s))
            fold_res["te_pure_sep"].append(te_sep)

        if fold_res["raw"]:
            rows.append(
                dict(
                    sig_id=sid,
                    Fine_CellType=ft,
                    Broad_Parent=par,
                    was_dom=was_dom,
                    n_folds_valid=len(fold_res["raw"]),
                    heldout_pure_sep=round(float(np.mean(fold_res["te_pure_sep"])), 4),
                    ds_Raw=round(float(np.nanmean(fold_res["raw"])), 4),
                    ds_Resid=round(float(np.nanmean(fold_res["res"])), 4),
                    ds_Hard=round(float(np.nanmean(fold_res["hard"])), 4),
                    ds_Prob2=round(float(np.nanmean(fold_res["prob2"])), 4),
                    ds_RandParent=round(float(np.nanmean(fold_res["rand"])), 4),
                    ds_GenericParent=round(float(np.nanmean(fold_res["gen"])), 4),
                    orig_Raw=prow["rho_state_Raw"],
                    orig_Resid=prow["rho_state_PurityProlifResid"],
                    orig_Hard=prow["rho_state_EchoAuditPurify"],
                    orig_Prob2=prow["Prob_g2_fix"],
                    orig_RandParent=prow["rho_state_SizeMatchedRandParent"],
                    orig_GenericParent=prow["rho_state_GenericParentMarker"],
                )
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "v7_m05_donor_split_titration_per_sig.tsv", sep="\t", index=False)
    print(
        f"\nCompleted strict 2-fold donor-split titration on n={len(df)} signatures ({time.time() - t0:.1f}s):"
    )
    for prefix, title in [
        ("orig_", "Original Fixed-Proportion (Like-for-Like)"),
        ("ds_", "Strict 2-Fold Donor-Split (Held-Out Donors)"),
    ]:
        print(f"\n--- {title} ---")
        for lbl, sub in [("All 157", df), ("Prev Dom 58", df[df["was_dom"]])]:
            ms = [
                f"{m}={sub[prefix + m].median():.3f}"
                for m in ["Raw", "Resid", "Hard", "Prob2", "RandParent", "GenericParent"]
            ]
            d_pg = sub[prefix + "Prob2"] - sub[prefix + "GenericParent"]
            d_hg = sub[prefix + "Hard"] - sub[prefix + "GenericParent"]
            wp = wilcoxon(d_pg.dropna()).pvalue if d_pg.dropna().abs().sum() > 0 else 1.0
            wh = wilcoxon(d_hg.dropna()).pvalue if d_hg.dropna().abs().sum() > 0 else 1.0
            print(f"  {lbl:12s} (n={len(sub):3d}): " + " | ".join(ms))
            print(
                f"    Paired Prob2 - Generic: med={d_pg.median():+.4f} (up={(d_pg > 0).sum()}/{len(d_pg)}, Wilcoxon P={wp:.2e})"
            )
            print(
                f"    Paired Hard  - Generic: med={d_hg.median():+.4f} (up={(d_hg > 0).sum()}/{len(d_hg)}, Wilcoxon P={wh:.2e})"
            )
    return df


def analyze_abundance_vs_state_tradeoff():
    """Stratify PF vs Part changes in S10m & S10n by Gavish solid-MP overlap (low-MP vs high-MP states)."""
    print("\n" + "=" * 95)
    print("Abundance and conditional state tracking")
    mp = pd.read_table(T / "Supplementary_Table_S4h_Gavish2023_41MPs_460Strict_Decomposition.tsv")
    mp_r2_col = [c for c in mp.columns if "r2" in c.lower()][0]
    mp_pct_cols = [c for c in mp.columns if "pct" in c.lower() and "mp" in c.lower()]
    mp_cols = [mp_r2_col] + (
        [mp_pct_cols[0]] if mp_pct_cols and mp_pct_cols[0] != mp_r2_col else []
    )
    mp_map = mp.set_index("sig_id")[mp_cols]

    s10m = pd.read_table(T / "Supplementary_Table_S10m_Unseen54_4Cohorts_ZeroShot_Audit.tsv")
    s10n = pd.read_table(T / "Supplementary_Table_S10n_Wu2021_Breast24_RealMatchedBulk_Audit.tsv")
    s10n["cohort"] = "Breast24_RealBulk"
    comb = pd.concat(
        [
            s10m[["cohort", "sig_id", "was_dom", "PF_Raw", "PF_Prob2", "Part_Raw", "Part_Prob2"]],
            s10n[["cohort", "sig_id", "was_dom", "PF_Raw", "PF_Prob2", "Part_Raw", "Part_Prob2"]],
        ],
        ignore_index=True,
    )
    comb = comb[comb["was_dom"]].merge(mp_map, left_on="sig_id", right_index=True, how="left")
    comb["dPF"] = comb["PF_Prob2"] - comb["PF_Raw"]
    comb["dPart"] = comb["Part_Prob2"] - comb["Part_Raw"]
    comb["MP_tier"] = np.where(
        comb[mp_r2_col] >= 0.70, "High_MalignantMP (R2>=0.70)", "LowMod_MalignantMP (R2<0.70)"
    )

    rows = []
    for (coh, tier), g in comb.groupby(["cohort", "MP_tier"]):
        bp = g.dropna(subset=["Part_Raw", "Part_Prob2"])
        bf = g.dropna(subset=["PF_Raw", "PF_Prob2"])
        rows.append(
            dict(
                cohort=coh,
                MP_tier=tier,
                n_sigs=len(bp),
                PF_Raw=round(bf["PF_Raw"].median(), 3),
                PF_Prob2=round(bf["PF_Prob2"].median(), 3),
                dPF_med=round(bf["dPF"].median(), 3),
                PF_up=int((bf["dPF"] > 0).sum()),
                Part_Raw=round(bp["Part_Raw"].median(), 3),
                Part_Prob2=round(bp["Part_Prob2"].median(), 3),
                dPart_med=round(bp["dPart"].median(), 3),
                Part_up=int((bp["dPart"] > 0).sum()),
            )
        )
    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT / "v7_m05_abundance_vs_state_by_mp.tsv", sep="\t", index=False)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    run_donor_split_titration()
    analyze_abundance_vs_state_tradeoff()
