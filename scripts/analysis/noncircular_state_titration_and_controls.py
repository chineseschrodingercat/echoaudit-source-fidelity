"""Titrate subclusters in bladder profiles at fixed parent composition.

Genes used to score each signature are excluded from the clustering features.
For the donor-split analysis see v7_m05_donor_split_state_validation."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gzip, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD

sys.path.insert(0, str(Path(__file__).resolve().parent))
from echoaudit_benchmark import DATA, CAT_DIR, load_46_tumors
from echopurge_loco_ablation import load_depmap_split, build_training_reference
from bayesprism_native_and_controls import LIN6, V2_DIR
from fixed_truth_baselines_spatial_cox import IMV_PATH, partial_spearman
from state_titration_and_residual_baseline import (
    BLADDER_DIR,
    FINE12,
    PROLIF_GENES,
    EPI_RNA_GENES,
    GENERIC_PARENT_MARKERS,
    zscore_vec,
    zscore_sig_matrix,
    ols_residual,
)

FIXED_FRACS = {
    "Epithelial": 0.60,
    "Fibroblast": 0.10,
    "Endothelial": 0.05,
    "Macrophage": 0.08,
    "DC": 0.015,
    "Mast": 0.005,
    "Neutrophil": 0.01,
    "CD8_T": 0.05,
    "CD4_T": 0.035,
    "NK": 0.015,
    "B_cell": 0.02,
    "Plasma": 0.02,
}


def main():
    t0 = time.time()
    samples_all = load_46_tumors()
    cat_df = pd.read_table(CAT_DIR / "master_catalog_expanded.tsv")
    all_genes = sorted(
        set.intersection(*(set(v[0]) for v in samples_all.values()))
        | set(cat_df["gene"].astype(str).unique())
    )
    expr_dm, dm_train_ids, dm_test_ids, gene_cis_rho_train, _ = load_depmap_split(
        all_genes, seed=42
    )
    meta_df = pd.read_table(CAT_DIR / "master_catalog_summary.tsv").set_index("sig_id")
    d46 = pd.read_table(CAT_DIR / "v7_46tumors_522sigs_summary.tsv").set_index("sig_id")
    sig_genes_raw = (
        cat_df.groupby("sig_id")["gene"].apply(lambda s: sorted(set(s.astype(str)))).to_dict()
    )

    # Zero-Gene-Overlap Unsupervised Subcluster State Titration

    print("State titration using disjoint marker and clustering genes")

    tr_no_bl = {k: v for k, v in samples_all.items() if k[0] != "Bladder"}
    bl_ref_df, _ = build_training_reference(tr_no_bl, expr_dm, dm_train_ids, gene_cis_rho_train)

    # Load all 8 bladder tumors (GSE267718) with identical mutual-exclusion singlet gating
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

    # Include ALL catalog genes + reference-eligible genes + generic markers in universe
    cat_genes = set(cat_df["gene"].astype(str).unique())
    ref_genes = set(bl_ref_df.index.astype(str))
    extra_genes = set(PROLIF_GENES + EPI_RNA_GENES)
    for gl in GENERIC_PARENT_MARKERS.values():
        extra_genes.update(gl)
    univ_genes = sorted(set.intersection(*gene_sets) & (cat_genes | ref_genes | extra_genes))
    gi_u = pd.Index(univ_genes)
    g2i = {g: i for i, g in enumerate(univ_genes)}
    G = len(univ_genes)
    print(f"Bladder non-circular universe: G={G} genes across {len(pat_raw)} tumors", flush=True)

    fine_cells_norm = {fn: [] for fn in FINE12}
    epi_patient_profs, epi_prolif_cells, epi_quiesc_cells = [], [], []
    prolif_idx = [g2i[g] for g in PROLIF_GENES if g in g2i]
    epi_rna_idx = [g2i[g] for g in EPI_RNA_GENES if g in g2i]

    for pat, gi, counts, fm in pat_raw:
        pos = gi.get_indexer(gi_u)
        sub_c = counts[pos, :].tocsc()
        cell_libs = np.asarray(counts.sum(axis=0)).ravel().astype(np.float64)
        for fn in FINE12:
            idx_cells = np.flatnonzero(fm[fn])
            if len(idx_cells) == 0:
                continue
            mat_f = sub_c[:, idx_cells].toarray().astype(np.float64)
            libs_f = np.maximum(cell_libs[idx_cells], 1.0)
            if fn == "Epithelial":
                ep_sum = mat_f.sum(axis=1)
                epi_patient_profs.append(ep_sum / max(ep_sum.sum(), 1.0))
                mat_frac = mat_f / libs_f[None, :]
                p_score = np.log2(mat_frac[prolif_idx, :] * 1e4 + 1.0).mean(axis=0)
                q75, q25 = np.quantile(p_score, [0.75, 0.25])
                if (p_score >= q75).any():
                    epi_prolif_cells.append(mat_f[:, p_score >= q75].sum(axis=1))
                if (p_score <= q25).any():
                    epi_quiesc_cells.append(mat_f[:, p_score <= q25].sum(axis=1))
            else:
                fine_cells_norm[fn].append(mat_f)

    fine_pool = {}
    fine_mean_prof = {}
    for fn in FINE12:
        if fn == "Epithelial":
            continue
        if fine_cells_norm[fn]:
            mat_all = np.hstack(fine_cells_norm[fn])
            fine_pool[fn] = mat_all
            s = mat_all.sum(axis=1)
            fine_mean_prof[fn] = s / max(s.sum(), 1.0)

    epi_prolif_prof = np.sum(epi_prolif_cells, axis=0)
    epi_prolif_prof /= max(epi_prolif_prof.sum(), 1.0)
    epi_quiesc_prof = np.sum(epi_quiesc_cells, axis=0)
    epi_quiesc_prof /= max(epi_quiesc_prof.sum(), 1.0)

    n_pats = len(epi_patient_profs)
    p_grid = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    N_SAMP = len(p_grid) * n_pats
    sample_p_state = np.repeat(p_grid, n_pats)
    pat_cyc_w = np.linspace(0.0, 0.70, n_pats)
    sample_epi_profs = np.zeros((G, N_SAMP), dtype=np.float64)
    for si in range(N_SAMP):
        pi = si % n_pats
        w = pat_cyc_w[pi]
        prof = 0.50 * epi_patient_profs[pi] + 0.50 * (
            w * epi_prolif_prof + (1.0 - w) * epi_quiesc_prof
        )
        sample_epi_profs[:, si] = prof / max(prof.sum(), 1.0)
    mal_prolif_true = np.array(
        [np.log2(sample_epi_profs[prolif_idx, si] * 1e6 + 1.0).mean() for si in range(N_SAMP)]
    )

    other_bg_prof = {}
    for ft in FIXED_FRACS:
        if ft == "Epithelial":
            continue
        bg = np.zeros(G, dtype=np.float64)
        for ft2, fr in FIXED_FRACS.items():
            if ft2 in ("Epithelial", ft):
                continue
            bg += fr * fine_mean_prof[ft2]
        other_bg_prof[ft] = bg

    # Eligible parent-specific gene pool per broad lineage (strictly bladder-held-out) for SizeMatched_RandomParent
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
        print(f"  Eligible parent-specific pool ({par}): {len(parent_pool[par])} genes")

    # Pre-compute per-cell lognorm + residualized top-1,500 HVGs per fine cell type
    # Unsupervised k=4 subclustering strictly EXCLUDING every gene of tested signature S
    fine_log_cells = {}
    fine_hvg_idx = {}
    fine_X_res = {}
    unsup_shared = {}
    for ft, mat in fine_pool.items():
        if mat.shape[1] < 250:
            continue
        libs = np.maximum(mat.sum(axis=0), 1.0)
        ln = np.log2(mat / libs[None, :] * 1e4 + 1.0)
        fine_log_cells[ft] = ln
        gen_set = set(GENERIC_PARENT_MARKERS.get(ft, []))
        var = ln.var(axis=1)
        expr_rate = (mat > 0).mean(axis=1)
        cand = np.where((expr_rate >= 0.03) & (expr_rate <= 0.95))[0]
        cand = np.array([ix for ix in cand if univ_genes[ix] not in gen_set])
        top_hvgs = cand[np.argsort(var[cand])[::-1][:1500]]
        fine_hvg_idx[ft] = top_hvgs

        X = ln[top_hvgs, :].T
        gen_i = [g2i[g] for g in GENERIC_PARENT_MARKERS[ft] if g in g2i]
        cov_c = np.column_stack([np.ones(mat.shape[1]), np.log1p(libs), ln[gen_i, :].mean(axis=0)])
        coef, _, _, _ = np.linalg.lstsq(cov_c, X, rcond=None)
        X_res = X - cov_c @ coef
        X_res -= X_res.mean(axis=0, keepdims=True)
        sd = X_res.std(axis=0, keepdims=True)
        sd[sd < 1e-8] = 1.0
        X_res /= sd
        fine_X_res[ft] = X_res

        Z = TruncatedSVD(n_components=12, random_state=42).fit_transform(X_res)
        labs = KMeans(n_clusters=4, n_init=20, random_state=42).fit_predict(Z)
        c_profs = {}
        for cid in range(4):
            cm = labs == cid
            if cm.sum() >= 20:
                subm = mat[:, cm]
                p = (subm / np.maximum(subm.sum(axis=0, keepdims=True), 1.0)).mean(axis=1)
                c_profs[cid] = p / max(p.sum(), 1.0)
        unsup_shared[ft] = (labs, c_profs)
        print(
            f"  Unsupervised k=4 clusters for {ft:12s} (n={mat.shape[1]:5d}): {[int((labs == c).sum()) for c in range(4)]}",
            flush=True,
        )

    prev_tit = pd.read_table(V2_DIR / "v16_fixed_proportion_state_titration_per_sig.tsv")
    rng = np.random.default_rng(2026)

    tit_rows = []
    for _, prow in prev_tit.iterrows():
        sid = prow["sig_id"]
        ft = prow["Fine_CellType"]
        par = prow["Broad_Parent"]
        was_dom = bool(prow["was_dominated"])
        if ft not in unsup_shared:
            continue
        raw_g = sig_genes_raw.get(
            sid, sig_genes_raw.get(sid.replace("PublishedBench::", "Paper1Ref::"), [])
        )
        raw_idxs = [g2i[g] for g in raw_g if g in g2i]
        mol_thr = 0.15 if par == "Neutrophil" else 0.25
        p_genes = [
            g
            for g in raw_g
            if g in bl_ref_df.index
            and g in g2i
            and bl_ref_df.loc[g, "DepMapTrain_med_log2TPM"] < 1.0
            and bl_ref_df.loc[g, "DepMapTrain_q90_log2TPM"] < 3.0
            and bl_ref_df.loc[g, f"R_{par}"] >= 2.0
            and bl_ref_df.loc[g, f"CPM_{par}"] >= 2.0
            and bl_ref_df.loc[g, f"MolShare_{par}"] >= mol_thr
        ]
        p_idxs = [g2i[g] for g in p_genes]
        if len(p_idxs) < 2 or len(raw_idxs) < 2:
            continue

        # strict zero-GENE-OVERLAP unsupervised clustering (exclude ALL genes of signature S from HVG matrix)
        hvg_list = fine_hvg_idx[ft]
        raw_set = set(raw_idxs)
        keep_mask = np.array([ix not in raw_set for ix in hvg_list])
        if keep_mask.all():
            labs, c_profs = unsup_shared[ft]
        else:
            Z_d = TruncatedSVD(n_components=12, random_state=42).fit_transform(
                fine_X_res[ft][:, keep_mask]
            )
            labs = KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(Z_d)
            c_profs = {}
            mat_ft = fine_pool[ft]
            for cid in range(4):
                cm = labs == cid
                if cm.sum() >= 20:
                    subm = mat_ft[:, cm]
                    p = (subm / np.maximum(subm.sum(axis=0, keepdims=True), 1.0)).mean(axis=1)
                    c_profs[cid] = p / max(p.sum(), 1.0)
        if len(c_profs) < 2:
            continue

        # Identify highest vs lowest expressing unsupervised cluster in pure single cells
        ln_ft = fine_log_cells[ft]
        c_score_raw = ln_ft[raw_idxs, :].mean(axis=0)
        cl_means = {cid: float(c_score_raw[labs == cid].mean()) for cid in c_profs}
        cid_hi = max(cl_means, key=cl_means.get)
        cid_lo = min(cl_means, key=cl_means.get)
        if cid_hi == cid_lo:
            continue
        hi_prof, lo_prof = c_profs[cid_hi], c_profs[cid_lo]
        pure_sep = cl_means[cid_hi] - cl_means[cid_lo]

        # Condition A: Fixed lineage proportions
        ft_frac = FIXED_FRACS[ft]
        ft_mix = hi_prof[:, None] * sample_p_state[None, :] + lo_prof[:, None] * (
            1.0 - sample_p_state[None, :]
        )
        bulk_frac = (
            FIXED_FRACS["Epithelial"] * sample_epi_profs
            + ft_frac * ft_mix
            + other_bg_prof[ft][:, None]
        )
        bulk_frac /= np.maximum(bulk_frac.sum(axis=0, keepdims=True), 1e-12)
        bulk_log = np.log2(bulk_frac * 1e6 + 1.0)
        X_cov = np.column_stack(
            [zscore_sig_matrix(bulk_log, epi_rna_idx), zscore_sig_matrix(bulk_log, prolif_idx)]
        )

        # Condition B: 5-fold orthogonal varying parent proportion
        f_mult_vec = np.tile(np.linspace(0.4, 2.0, n_pats), len(p_grid))
        ft_frac_var = ft_frac * f_mult_vec
        epi_frac_var = FIXED_FRACS["Epithelial"] - (ft_frac_var - ft_frac)
        bulk_var = (
            epi_frac_var[None, :] * sample_epi_profs
            + ft_frac_var[None, :] * ft_mix
            + other_bg_prof[ft][:, None]
        )
        bulk_var /= np.maximum(bulk_var.sum(axis=0, keepdims=True), 1e-12)
        bulk_var_log = np.log2(bulk_var * 1e6 + 1.0)
        X_cov_var = np.column_stack(
            [
                zscore_sig_matrix(bulk_var_log, epi_rna_idx),
                zscore_sig_matrix(bulk_var_log, prolif_idx),
            ]
        )

        gen_idxs = [g2i[g] for g in GENERIC_PARENT_MARKERS[ft] if g in g2i]
        s_raw = zscore_sig_matrix(bulk_log, raw_idxs)
        s_res = ols_residual(s_raw, X_cov)
        s_pur = zscore_sig_matrix(bulk_log, p_idxs)
        s_gen = zscore_sig_matrix(bulk_log, gen_idxs)

        sv_raw = zscore_sig_matrix(bulk_var_log, raw_idxs)
        sv_res = ols_residual(sv_raw, X_cov_var)
        sv_pur = zscore_sig_matrix(bulk_var_log, p_idxs)
        sv_gen = zscore_sig_matrix(bulk_var_log, gen_idxs)

        # Size-Matched Random Parent-Specific Gene Subset Control (median over 10 draws)
        cand_pool = [g2i[g] for g in parent_pool[par] if g not in set(raw_g)]
        m_len = min(len(p_idxs), len(cand_pool))
        rf, rp, rm = [], [], []
        for _ in range(10):
            ri = list(rng.choice(cand_pool, size=m_len, replace=False))
            sr = zscore_sig_matrix(bulk_log, ri)
            svr = zscore_sig_matrix(bulk_var_log, ri)
            rf.append(float(spearmanr(sr, sample_p_state).statistic))
            rp.append(float(partial_spearman(svr, sample_p_state, ft_frac_var)))
            rm.append(abs(float(spearmanr(sr, mal_prolif_true).statistic)))

        tit_rows.append(
            dict(
                sig_id=sid,
                Fine_CellType=ft,
                Broad_Parent=par,
                was_dominated=was_dom,
                n_raw_genes=len(raw_idxs),
                n_purified_genes=len(p_idxs),
                pure_cluster_sep=round(pure_sep, 4),
                rho_state_Raw=round(float(spearmanr(s_raw, sample_p_state).statistic), 4),
                rho_state_PurityProlifResid=round(
                    float(spearmanr(s_res, sample_p_state).statistic), 4
                ),
                rho_state_EchoAuditPurify=round(
                    float(spearmanr(s_pur, sample_p_state).statistic), 4
                ),
                rho_state_SizeMatchedRandParent=round(float(np.nanmedian(rf)), 4),
                rho_state_GenericParentMarker=round(
                    float(spearmanr(s_gen, sample_p_state).statistic), 4
                ),
                abs_rho_MalProlif_Raw=round(
                    abs(float(spearmanr(s_raw, mal_prolif_true).statistic)), 4
                ),
                abs_rho_MalProlif_Resid=round(
                    abs(float(spearmanr(s_res, mal_prolif_true).statistic)), 4
                ),
                abs_rho_MalProlif_Purify=round(
                    abs(float(spearmanr(s_pur, mal_prolif_true).statistic)), 4
                ),
                abs_rho_MalProlif_RandParent=round(float(np.nanmedian(rm)), 4),
                varF_partial_rho_Raw=round(
                    float(partial_spearman(sv_raw, sample_p_state, ft_frac_var)), 4
                ),
                varF_partial_rho_Resid=round(
                    float(partial_spearman(sv_res, sample_p_state, ft_frac_var)), 4
                ),
                varF_partial_rho_Purify=round(
                    float(partial_spearman(sv_pur, sample_p_state, ft_frac_var)), 4
                ),
                varF_partial_rho_RandParent=round(float(np.nanmedian(rp)), 4),
                varF_partial_rho_Generic=round(
                    float(partial_spearman(sv_gen, sample_p_state, ft_frac_var)), 4
                ),
            )
        )

    df_tit = pd.DataFrame(tit_rows)
    df_tit.to_csv(
        V2_DIR / "v17_noncircular_unsup_state_titration_per_sig.tsv", sep="\t", index=False
    )

    sum_rows = []
    for lbl, sub in [
        ("All_surviving", df_tit),
        ("Previously_dominated", df_tit[df_tit["was_dominated"]]),
        ("Parent_dominated_GradeAB", df_tit[~df_tit["was_dominated"]]),
    ]:
        sum_rows.append(
            dict(
                Subset=lbl,
                n=len(sub),
                Med_rho_State_Raw=round(float(sub["rho_state_Raw"].median()), 3),
                Med_rho_State_PurityProlifResid=round(
                    float(sub["rho_state_PurityProlifResid"].median()), 3
                ),
                Med_rho_State_EchoAuditPurify=round(
                    float(sub["rho_state_EchoAuditPurify"].median()), 3
                ),
                Med_rho_State_SizeMatchedRandParent=round(
                    float(sub["rho_state_SizeMatchedRandParent"].median()), 3
                ),
                Med_rho_State_GenericParent=round(
                    float(sub["rho_state_GenericParentMarker"].median()), 3
                ),
                Pct_rho_ge_05_Raw=round(100.0 * float((sub["rho_state_Raw"] >= 0.5).mean()), 1),
                Pct_rho_ge_05_Purify=round(
                    100.0 * float((sub["rho_state_EchoAuditPurify"] >= 0.5).mean()), 1
                ),
                Pct_rho_ge_05_RandParent=round(
                    100.0 * float((sub["rho_state_SizeMatchedRandParent"] >= 0.5).mean()), 1
                ),
                Med_absRho_MalProlif_Raw=round(float(sub["abs_rho_MalProlif_Raw"].median()), 3),
                Med_absRho_MalProlif_Resid=round(float(sub["abs_rho_MalProlif_Resid"].median()), 3),
                Med_absRho_MalProlif_Purify=round(
                    float(sub["abs_rho_MalProlif_Purify"].median()), 3
                ),
                VarF_Med_Partial_Raw=round(float(sub["varF_partial_rho_Raw"].median()), 3),
                VarF_Med_Partial_Resid=round(float(sub["varF_partial_rho_Resid"].median()), 3),
                VarF_Med_Partial_Purify=round(float(sub["varF_partial_rho_Purify"].median()), 3),
                VarF_Med_Partial_RandParent=round(
                    float(sub["varF_partial_rho_RandParent"].median()), 3
                ),
                VarF_Med_Partial_Generic=round(float(sub["varF_partial_rho_Generic"].median()), 3),
            )
        )
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(
        V2_DIR / "v17_noncircular_unsup_state_titration_summary.tsv", sep="\t", index=False
    )
    print(f"\nNON-CIRCULAR UNSUPERVISED-SUBCLUSTER TITRATION SUMMARY ({time.time() - t0:.1f}s)")
    print(df_sum.to_string(index=False))
    print("\nResults by fine cell type")
    print(
        df_tit.groupby("Fine_CellType")
        .agg(
            n=("sig_id", "count"),
            Raw=("rho_state_Raw", "median"),
            Resid=("rho_state_PurityProlifResid", "median"),
            Purify=("rho_state_EchoAuditPurify", "median"),
            RandPar=("rho_state_SizeMatchedRandParent", "median"),
            Generic=("rho_state_GenericParentMarker", "median"),
            Mal_Raw=("abs_rho_MalProlif_Raw", "median"),
            Mal_Pur=("abs_rho_MalProlif_Purify", "median"),
        )
        .round(3)
        .to_string(),
        flush=True,
    )

    # Size-Matched Random Parent Control in Strict 4-Fold LOCO (n=192)

    print("\n" + "=" * 95)
    print("Random parent panels matched for size")

    all_keys = sorted(samples_all.keys())
    cohorts = sorted(set(k[0] for k in all_keys))
    common_g = sorted(set.intersection(*(set(v[0]) for v in samples_all.values())))
    gidx = pd.Index(common_g)
    g2i_l = {g: i for i, g in enumerate(common_g)}
    n_t = len(all_keys)
    tum_co = np.array([k[0] for k in all_keys])
    bulk_log_l = np.zeros((len(common_g), n_t), dtype=np.float64)
    pure_log_l = {ln: np.zeros((len(common_g), n_t), dtype=np.float64) for ln in LIN6}
    lin_frac_l = {ln: np.zeros(n_t, dtype=np.float64) for ln in LIN6}
    lin_pres_l = {ln: np.zeros(n_t, dtype=bool) for ln in LIN6}
    for ti, k in enumerate(all_keys):
        gi_s, mat, _ = samples_all[k]
        m6 = mat[:6, gi_s.get_indexer(gidx)]
        tb = m6.sum(axis=0)
        bulk_log_l[:, ti] = np.log2(tb / max(tb.sum(), 1.0) * 1e6 + 1.0)
        libs = m6.sum(axis=1)
        tot_l = max(libs.sum(), 1.0)
        for li, ln in enumerate(LIN6):
            lin_frac_l[ln][ti] = libs[li] / tot_l
            lin_pres_l[ln][ti] = bool(libs[li] >= 500.0)
            if libs[li] > 0:
                pure_log_l[ln][:, ti] = np.log2(m6[li] / libs[li] * 1e6 + 1.0)

    base_per = pd.read_table(V2_DIR / "echopurge_outerfold_per_signature.tsv")
    matched_sids = sorted(base_per[base_per["surv_all_folds"]]["sig_id"].unique())

    fold_refs, fold_pools = {}, {}
    for co in cohorts:
        tr_s = {k: v for k, v in samples_all.items() if k[0] != co}
        ref_f, _ = build_training_reference(tr_s, expr_dm, dm_train_ids, gene_cis_rho_train)
        fold_refs[co] = ref_f
        fold_pools[co] = {}
        for par in ["T_NK", "myeloid", "B", "stroma", "Neutrophil"]:
            mol_thr = 0.15 if par == "Neutrophil" else 0.25
            ok_g = ref_f[
                (ref_f["DepMapTrain_med_log2TPM"] < 1.0)
                & (ref_f["DepMapTrain_q90_log2TPM"] < 3.0)
                & (ref_f[f"R_{par}"] >= 2.0)
                & (ref_f[f"CPM_{par}"] >= 2.0)
                & (ref_f[f"MolShare_{par}"] >= mol_thr)
            ].index.tolist()
            fold_pools[co][par] = [g for g in ok_g if g in g2i_l]

    loco_rows = []
    for sid in matched_sids:
        par = str(meta_df.loc[sid, "named_parent"])
        raw_g = sig_genes_raw.get(sid, [])
        raw_i = [g2i_l[g] for g in raw_g if g in g2i_l]
        raw_s = set(raw_g)
        was_hij = bool(d46.loc[sid, "hijacked_in_46t"]) if sid in d46.index else False
        mask_all = lin_pres_l[par]

        w_fix, w_part, w_fpar, w_fepi = [], [], [], []
        for co in cohorts:
            cm = mask_all & (tum_co == co)
            if cm.sum() < 4:
                continue
            ref_f = fold_refs[co]
            mol_thr = 0.15 if par == "Neutrophil" else 0.25
            n_p = sum(
                1
                for g in raw_g
                if g in ref_f.index
                and g in g2i_l
                and ref_f.loc[g, "DepMapTrain_med_log2TPM"] < 1.0
                and ref_f.loc[g, "DepMapTrain_q90_log2TPM"] < 3.0
                and ref_f.loc[g, f"R_{par}"] >= 2.0
                and ref_f.loc[g, f"CPM_{par}"] >= 2.0
                and ref_f.loc[g, f"MolShare_{par}"] >= mol_thr
            )
            cand = [g2i_l[g] for g in fold_pools[co][par] if g not in raw_s]
            m_len = min(max(n_p, 2), len(cand))
            tf = zscore_sig_matrix(pure_log_l[par], raw_i, cm)
            ff, fp, fpar, fepi = [], [], [], []
            for _ in range(10):
                ri = list(rng.choice(cand, size=m_len, replace=False))
                sb = zscore_sig_matrix(bulk_log_l, ri, cm)
                ff.append(float(spearmanr(sb, tf).statistic))
                fp.append(float(partial_spearman(sb, tf, lin_frac_l[par][cm])))
                fpar.append(float(spearmanr(sb, lin_frac_l[par][cm]).statistic))
                fepi.append(abs(float(spearmanr(sb, lin_frac_l["epithelial"][cm]).statistic)))
            w_fix.append(np.nanmedian(ff))
            w_part.append(np.nanmedian(fp))
            w_fpar.append(np.nanmedian(fpar))
            w_fepi.append(np.nanmedian(fepi))
        loco_rows.append(
            dict(
                sig_id=sid,
                was_hij=was_hij,
                withinCancer_FixedOrig_rho=round(float(np.nanmedian(w_fix)), 4),
                withinCancer_Partial_rho=round(float(np.nanmedian(w_part)), 4),
                withinCancer_ParentFrac_rho=round(float(np.nanmedian(w_fpar)), 4),
                withinCancer_Abs_EpiFrac_rho=round(float(np.nanmedian(w_fepi)), 4),
            )
        )
    df_lr = pd.DataFrame(loco_rows)
    df_lr.to_csv(V2_DIR / "v17_loco_sizematched_random_parent_control.tsv", sep="\t", index=False)

    # Append SizeMatched_RandomParent row to v16_unified_loco_baselines_with_residual.tsv -> v17
    v16_uni = pd.read_table(V2_DIR / "v16_unified_loco_baselines_with_residual.tsv")
    add_r = []
    for scope, sub in [
        ("Matched_EchoPurge_Surviving", df_lr),
        ("Matched_PrevDominated_Surviving", df_lr[df_lr["was_hij"]]),
    ]:
        ep_row = (
            v16_uni[(v16_uni["Scope"] == scope) & (v16_uni["Method"] == "EchoPurge")]
            .iloc[0]
            .to_dict()
        )
        nr = {k: np.nan for k in ep_row}
        nr["Scope"] = scope
        nr["Method"] = "SizeMatched_RandomParent"
        nr["N_Sigs"] = len(sub)
        nr["WithinCancer_ParentFrac_rho"] = round(
            float(sub["withinCancer_ParentFrac_rho"].median()), 3
        )
        nr["WithinCancer_FixedOrig_rho"] = round(
            float(sub["withinCancer_FixedOrig_rho"].median()), 3
        )
        nr["WithinCancer_Partial_rho"] = round(float(sub["withinCancer_Partial_rho"].median()), 3)
        nr["WithinCancer_Abs_EpiFrac_rho"] = round(
            float(sub["withinCancer_Abs_EpiFrac_rho"].median()), 3
        )
        add_r.append(nr)
    v17_uni = pd.concat([v16_uni, pd.DataFrame(add_r)], ignore_index=True)
    v17_uni.to_csv(
        V2_DIR / "v17_unified_loco_baselines_with_random_parent.tsv", sep="\t", index=False
    )
    for lbl, sub in [("All n=192", df_lr), ("Prev dominated", df_lr[df_lr["was_hij"]])]:
        print(
            f"  SizeMatched_RandomParent {lbl} (n={len(sub)}): ParentFrac={sub.withinCancer_ParentFrac_rho.median():.3f} | "
            f"FixedOrig={sub.withinCancer_FixedOrig_rho.median():.3f} | Partial={sub.withinCancer_Partial_rho.median():.3f} | "
            f"AbsEpi={sub.withinCancer_Abs_EpiFrac_rho.median():.3f}",
            flush=True,
        )

    print(f"\nNon-circular validation completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
